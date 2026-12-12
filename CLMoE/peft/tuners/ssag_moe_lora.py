# -*- coding: utf-8 -*-
"""
Shared-specific MoE LoRA with ID-key routing and Anchor Guard.
Specific gates are normalized over the full pool before Top-K masking.
"""

import math
import os
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from ..utils import (
    TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING,
    PeftType,
    _freeze_adapter,
    _get_submodules,
    transpose,
)
from .lora import (
    LoraConfig,
    LoraLayer,
    LoraModel,
    mark_only_lora_as_trainable,
    Linear8bitLt,
    Linear4bit,
    Embedding,
    Conv2d,
)
from ..import_utils import is_bnb_4bit_available, is_bnb_available

if is_bnb_available():
    import bitsandbytes as bnb


@dataclass
class CLMoEMOELoraConfig(LoraConfig):
    task_embedding_dim: int = field(default=64)
    expert_num: int = field(default=4)
    shared_expert_num: Optional[int] = field(default=None)
    specific_expert_pool_size: int = field(default=8)
    specific_expert_k: int = field(default=2)
    shared_group_weight: float = field(default=0.5)
    specific_group_weight: float = field(default=0.5)
    shared_anchor_alpha: float = field(default=1.0)
    specific_anchor_alpha: float = field(default=0.1)
    anchor_beta: float = field(default=2.0)
    anchor_min_scale: float = field(default=0.05)
    id_vector_dim: int = field(default=32)
    id_bank_path: str = field(default="./task_id_bank.pt")
    id_sep_margin: float = field(default=0.0)
    id_intra_weight: float = field(default=0.1)
    id_sep_weight: float = field(default=0.5)
    id_ema_beta: float = field(default=0.99)
    # Legacy args for backward compatibility with old scripts/configs.
    text_expert_num: Optional[int] = field(default=None)
    image_expert_num: Optional[int] = field(default=None)
    fusion_expert_num: Optional[int] = field(default=None)

    def __post_init__(self):
        self.peft_type = PeftType.MOE_LORA_CLMoE

        legacy_values = [
            self.text_expert_num,
            self.image_expert_num,
            self.fusion_expert_num,
        ]
        if any(v is not None for v in legacy_values):
            legacy_sum = sum(int(v) for v in legacy_values if v is not None)
            warnings.warn(
                "text/image/fusion expert args are deprecated. "
                "Using single-branch MoE with expert_num.",
            )
            if self.expert_num is None or self.expert_num <= 0:
                self.expert_num = legacy_sum

        if self.expert_num is None or self.expert_num <= 0:
            raise ValueError("expert_num must be > 0")
        if self.shared_expert_num is None:
            self.shared_expert_num = self.expert_num
        if self.shared_expert_num is None or self.shared_expert_num <= 0:
            raise ValueError("shared_expert_num must be > 0")
        if self.specific_expert_pool_size <= 0:
            raise ValueError("specific_expert_pool_size must be > 0")
        if self.specific_expert_k <= 0:
            raise ValueError("specific_expert_k must be > 0")
        if self.specific_expert_k > self.specific_expert_pool_size:
            raise ValueError("specific_expert_k must be <= specific_expert_pool_size")
        if self.shared_group_weight < 0 or self.specific_group_weight < 0:
            raise ValueError("group weights must be >= 0")
        if (self.shared_group_weight + self.specific_group_weight) <= 0:
            raise ValueError("shared_group_weight + specific_group_weight must be > 0")
        if self.shared_anchor_alpha < 0 or self.specific_anchor_alpha < 0:
            raise ValueError("anchor alpha values must be >= 0")
        if self.anchor_beta < 0:
            raise ValueError("anchor_beta must be >= 0")
        if self.anchor_min_scale < 0:
            raise ValueError("anchor_min_scale must be >= 0")
        # Keep legacy field in sync for compatibility with existing save/load code.
        self.expert_num = self.shared_expert_num


class CLMoEMOELoraModel(LoraModel):
    def __init__(self, model, config, adapter_name):
        nn.Module.__init__(self)
        self.model = model
        self.forward = self.model.forward
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])

    def add_adapter(self, adapter_name, config=None):
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_clitmoelora_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)

        if len(self.peft_config) > 1 and self.peft_config[adapter_name].bias != "none":
            raise ValueError("Only one adapter with bias is supported.")

        mark_only_lora_as_trainable(self.model, self.peft_config[adapter_name].bias)
        if self.peft_config[adapter_name].inference_mode:
            _freeze_adapter(self.model, adapter_name)

    def _find_and_replace(self, adapter_name):
        lora_config = self.peft_config[adapter_name]
        self._check_quantization_dependency()
        is_target_modules_in_base_model = False
        key_list = [key for key, _ in self.model.named_modules()]

        for key in key_list:
            if not self._check_target_module_exists(lora_config, key):
                continue

            is_target_modules_in_base_model = True
            parent, target, target_name = _get_submodules(self.model, key)

            if isinstance(target, LoraLayer) and isinstance(target, torch.nn.Conv2d):
                target.update_layer_conv2d(
                    adapter_name,
                    lora_config.r,
                    lora_config.lora_alpha,
                    lora_config.lora_dropout,
                    lora_config.init_lora_weights,
                )
            elif isinstance(target, LoraLayer) and isinstance(target, torch.nn.Embedding):
                target.update_layer_embedding(
                    adapter_name,
                    lora_config.r,
                    lora_config.lora_alpha,
                    lora_config.lora_dropout,
                    lora_config.init_lora_weights,
                )
            elif isinstance(target, LoraLayer):
                target.update_layer(
                    adapter_name,
                    lora_config.r,
                    lora_config.lora_alpha,
                    lora_config.lora_dropout,
                    lora_config.init_lora_weights,
                )
            else:
                new_module = self._create_new_module(lora_config, adapter_name, target, module_key=key)
                self._replace_module(parent, target_name, new_module, target)

        if not is_target_modules_in_base_model:
            raise ValueError(f"Target modules {lora_config.target_modules} not found in the base model.")

    def _create_new_module(self, lora_config, adapter_name, target, module_key=None):
        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout,
            "fan_in_fan_out": lora_config.fan_in_fan_out,
            "init_lora_weights": lora_config.init_lora_weights,
            "task_embedding_dim": lora_config.task_embedding_dim,
            "expert_num": lora_config.expert_num,
            "shared_expert_num": lora_config.shared_expert_num,
            "specific_expert_pool_size": lora_config.specific_expert_pool_size,
            "specific_expert_k": lora_config.specific_expert_k,
            "shared_group_weight": lora_config.shared_group_weight,
            "specific_group_weight": lora_config.specific_group_weight,
            "shared_anchor_alpha": lora_config.shared_anchor_alpha,
            "specific_anchor_alpha": lora_config.specific_anchor_alpha,
            "anchor_beta": lora_config.anchor_beta,
            "anchor_min_scale": lora_config.anchor_min_scale,
            "id_vector_dim": lora_config.id_vector_dim,
            "id_sep_margin": lora_config.id_sep_margin,
            "id_intra_weight": lora_config.id_intra_weight,
            "id_sep_weight": lora_config.id_sep_weight,
            "id_ema_beta": lora_config.id_ema_beta,
            "id_bank_path": lora_config.id_bank_path,
            "module_key": module_key,
        }
        loaded_in_4bit = getattr(self.model, "is_loaded_in_4bit", False)
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)

        if loaded_in_8bit and isinstance(target, bnb.nn.Linear8bitLt):
            eightbit_kwargs = kwargs.copy()
            eightbit_kwargs.update(
                {
                    "has_fp16_weights": target.state.has_fp16_weights,
                    "memory_efficient_backward": target.state.memory_efficient_backward,
                    "threshold": target.state.threshold,
                    "index": target.index,
                }
            )
            new_module = Linear8bitLt(adapter_name, target.in_features, target.out_features, bias=bias, **eightbit_kwargs)
        elif loaded_in_4bit and is_bnb_4bit_available() and isinstance(target, bnb.nn.Linear4bit):
            fourbit_kwargs = kwargs.copy()
            fourbit_kwargs.update(
                {
                    "compute_dtype": target.compute_dtype,
                    "compress_statistics": target.weight.compress_statistics,
                    "quant_type": target.weight.quant_type,
                }
            )
            new_module = Linear4bit(adapter_name, target.in_features, target.out_features, bias=bias, **fourbit_kwargs)
        elif isinstance(target, torch.nn.Embedding):
            embedding_kwargs = kwargs.copy()
            embedding_kwargs.pop("fan_in_fan_out", None)
            embedding_kwargs.pop("task_embedding_dim", None)
            embedding_kwargs.pop("expert_num", None)
            embedding_kwargs.pop("shared_expert_num", None)
            embedding_kwargs.pop("specific_expert_pool_size", None)
            embedding_kwargs.pop("specific_expert_k", None)
            embedding_kwargs.pop("shared_group_weight", None)
            embedding_kwargs.pop("specific_group_weight", None)
            embedding_kwargs.pop("id_vector_dim", None)
            embedding_kwargs.pop("id_sep_margin", None)
            embedding_kwargs.pop("id_intra_weight", None)
            embedding_kwargs.pop("id_sep_weight", None)
            embedding_kwargs.pop("id_ema_beta", None)
            embedding_kwargs.pop("id_bank_path", None)
            embedding_kwargs.pop("shared_anchor_alpha", None)
            embedding_kwargs.pop("specific_anchor_alpha", None)
            embedding_kwargs.pop("anchor_beta", None)
            embedding_kwargs.pop("anchor_min_scale", None)
            embedding_kwargs.pop("module_key", None)
            in_features, out_features = target.num_embeddings, target.embedding_dim
            new_module = Embedding(adapter_name, in_features, out_features, **embedding_kwargs)
        elif isinstance(target, torch.nn.Conv2d):
            conv_kwargs = kwargs.copy()
            conv_kwargs.pop("task_embedding_dim", None)
            conv_kwargs.pop("expert_num", None)
            conv_kwargs.pop("shared_expert_num", None)
            conv_kwargs.pop("specific_expert_pool_size", None)
            conv_kwargs.pop("specific_expert_k", None)
            conv_kwargs.pop("shared_group_weight", None)
            conv_kwargs.pop("specific_group_weight", None)
            conv_kwargs.pop("id_vector_dim", None)
            conv_kwargs.pop("id_sep_margin", None)
            conv_kwargs.pop("id_intra_weight", None)
            conv_kwargs.pop("id_sep_weight", None)
            conv_kwargs.pop("id_ema_beta", None)
            conv_kwargs.pop("id_bank_path", None)
            conv_kwargs.pop("shared_anchor_alpha", None)
            conv_kwargs.pop("specific_anchor_alpha", None)
            conv_kwargs.pop("anchor_beta", None)
            conv_kwargs.pop("anchor_min_scale", None)
            conv_kwargs.pop("module_key", None)
            out_channels, in_channels = target.weight.size()[:2]
            kernel_size = target.weight.size()[2:]
            stride = target.stride
            padding = target.padding
            new_module = Conv2d(adapter_name, in_channels, out_channels, kernel_size, stride, padding, **conv_kwargs)
        else:
            if isinstance(target, torch.nn.Linear):
                in_features, out_features = target.in_features, target.out_features
                if kwargs["fan_in_fan_out"]:
                    warnings.warn("fan_in_fan_out=True with torch.nn.Linear; forcing False.")
                    kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = False
            elif isinstance(target, Conv1D):
                in_features, out_features = (
                    target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
                )
                kwargs["is_target_conv_1d_layer"] = True
                if not kwargs["fan_in_fan_out"]:
                    warnings.warn("fan_in_fan_out=False with Conv1D; forcing True.")
                    kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = True
            else:
                raise ValueError(f"Unsupported target module: {target}")

            new_module = CLMoEMOELoraLinear(
                adapter_name,
                in_features,
                out_features,
                bias=bias,
                **kwargs,
            )

        return new_module

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    @staticmethod
    def _prepare_clitmoelora_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify target_modules in peft_config")
            peft_config.target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[
                model_config["model_type"]
            ]
        if peft_config.inference_mode:
            peft_config.merge_weights = False
        return peft_config

    def _unload_and_optionally_merge(self, merge=True):
        if merge:
            warnings.warn("Dynamic routed CL-MoE LoRA should not be merged into a static weight. Returning base model.")
        return self.model


class CLMoEMOELoraLayer(LoraLayer):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features)

    def reset_lora_parameters(self, adapter_name):
        key = f"{adapter_name}_moe"
        if key in self.lora_A:
            expert_num = len(self.lora_A[key].experts)
            for i in range(expert_num):
                nn.init.normal_(self.lora_A[key].experts[i].mlp.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.lora_B[key].experts[i].mlp.weight)


class CLMoEMOELoraLinear(nn.Linear, CLMoEMOELoraLayer):
    _GLOBAL_MODALITY_MASK: Optional[torch.Tensor] = None
    _CAPTURE_FEATURES: bool = False
    _RUNTIME_TASK_NAME: Optional[str] = None
    _TASK_ID_BANK_PATH: str = "./task_id_bank.pt"
    _TASK_ID_BANK = {}
    _CURRENT_TASK_PROTO: Optional[torch.Tensor] = None
    _ID_SEP_MARGIN: float = 0.0
    _ID_INTRA_WEIGHT: float = 0.1
    _ID_SEP_WEIGHT: float = 0.5
    _ID_EMA_BETA: float = 0.99
    _AUX_LOSS_SUM: Optional[torch.Tensor] = None
    _AUX_LOSS_COUNT: int = 0
    _LAST_AUX_LOSS: Optional[torch.Tensor] = None
    _AUX_COMPONENT_SUMS: Dict[str, float] = {}
    _AUX_COMPONENT_COUNTS: Dict[str, int] = {}
    _AUX_COMPONENT_TENSORS: Dict[str, torch.Tensor] = {}
    _AUX_LOSS_SOURCES: set = set()
    _USAGE_RECORDED: set = set()
    _ID_CENTER_FOR_LOSS: Optional[torch.Tensor] = None
    _DEFER_AUX_LOSS_CONSUMPTION: bool = False
    _LAST_AUX_COMPONENTS: str = "none"
    _LAST_AUX_ACCUMULATE_STATUS: str = "not_attempted"
    _LAST_AUX_ACCUMULATE_COUNT: int = 0
    _LAST_CONSUMED_AUX_COUNT: int = 0
    _LAST_CONSUME_STATUS: str = "not_attempted"
    _FORWARD_ID_VECTOR: Optional[torch.Tensor] = None
    _FORWARD_ID_VECTOR_DETACHED: Optional[torch.Tensor] = None
    _ID_HEAD_FORWARD_COUNT: int = 0
    _ID_AUX_ATTEMPT_COUNT: int = 0
    _LAST_ID_AUX_STATUS: str = "not_attempted"
    _LAST_SHARED_ANCHOR_STATUS: str = "not_attempted"
    _LAST_SPECIFIC_ANCHOR_STATUS: str = "not_attempted"
    _LAST_ANCHOR_AUX_STATUS: str = "not_attempted"
    _ID_HEAD_ASSIGNED: bool = False
    _TASK_ROUTER_BANK_PATH: Optional[str] = None
    _TASK_SPECIFIC_ROUTER_BANK: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    _EXPERT_ANCHOR_BANK_PATH: Optional[str] = None
    _EXPERT_ANCHOR_BANK: Dict[str, Dict[int, Dict[str, object]]] = {}
    _TASK_EXPERT_USAGE: Dict[str, Dict[str, torch.Tensor]] = {}
    _MODULE_REGISTRY = weakref.WeakValueDictionary()
    _USE_STORED_ROUTER_IN_EVAL: bool = False
    _MOE_EVAL_SCALE: float = 1.0
    _BYPASS_CROSS_MODAL: bool = False
    _EVAL_ID_SIM_ROUTER: bool = False
    _EVAL_AUTO_TASK_ROUTER: bool = False
    _EVAL_SELECTED_TASK_NAME: Optional[str] = None
    _EVAL_SHARED_GROUP_WEIGHT: Optional[float] = None
    _EVAL_SPECIFIC_GROUP_WEIGHT: Optional[float] = None
    _NONFINITE_DEBUG_COUNT: int = 0
    _PRE_MOE_DEBUG_COUNT: int = 0
    _ID_DEBUG_COUNT: int = 0
    _DIAGNOSIS_COUNT: int = 0

    @classmethod
    def set_global_modality_mask(cls, modality_mask: Optional[torch.Tensor]):
        cls._GLOBAL_MODALITY_MASK = modality_mask

    @classmethod
    def clear_global_modality_mask(cls):
        cls._GLOBAL_MODALITY_MASK = None

    @classmethod
    def enable_feature_capture(cls, enabled: bool = True):
        cls._CAPTURE_FEATURES = enabled

    @classmethod
    def configure_task_context(
        cls,
        task_name: Optional[str],
        bank_path: str,
        sep_margin: float,
        intra_weight: float,
        sep_weight: float,
        ema_beta: float,
    ):
        cls._RUNTIME_TASK_NAME = task_name
        cls._TASK_ID_BANK_PATH = bank_path
        cls._ID_SEP_MARGIN = sep_margin
        cls._ID_INTRA_WEIGHT = intra_weight
        cls._ID_SEP_WEIGHT = sep_weight
        cls._ID_EMA_BETA = ema_beta
        cls._AUX_LOSS_SUM = None
        cls._AUX_LOSS_COUNT = 0
        cls._AUX_COMPONENT_SUMS = {}
        cls._AUX_COMPONENT_COUNTS = {}
        cls._LAST_AUX_COMPONENTS = "none"
        cls._LAST_AUX_ACCUMULATE_STATUS = "not_attempted"
        cls._LAST_AUX_ACCUMULATE_COUNT = 0
        cls._LAST_CONSUMED_AUX_COUNT = 0
        cls._LAST_CONSUME_STATUS = "not_attempted"

        cls.reset_aux_loss()
        cls._TASK_ID_BANK = {}
        cls._CURRENT_TASK_PROTO = None
        cls._TASK_EXPERT_USAGE = {}

        cls._TASK_ROUTER_BANK_PATH = cls._default_router_bank_path(bank_path)
        cls._EXPERT_ANCHOR_BANK_PATH = cls._default_anchor_bank_path(bank_path)
        cls._TASK_SPECIFIC_ROUTER_BANK = {}
        cls._EXPERT_ANCHOR_BANK = {}

        if bank_path and os.path.exists(bank_path):
            try:
                loaded = torch.load(bank_path, map_location="cpu")
                if isinstance(loaded, dict):
                    for name, vec in loaded.items():
                        if isinstance(vec, torch.Tensor):
                            cls._TASK_ID_BANK[name] = F.normalize(vec.float(), dim=0)
                        else:
                            cls._TASK_ID_BANK[name] = F.normalize(torch.tensor(vec, dtype=torch.float32), dim=0)
            except Exception as exc:
                warnings.warn(f"Failed to load task id bank from {bank_path}: {exc}")

        if task_name in cls._TASK_ID_BANK:
            cls._CURRENT_TASK_PROTO = cls._TASK_ID_BANK[task_name].clone()

        if cls._TASK_ROUTER_BANK_PATH and os.path.exists(cls._TASK_ROUTER_BANK_PATH):
            try:
                loaded_router = torch.load(cls._TASK_ROUTER_BANK_PATH, map_location="cpu")
                if isinstance(loaded_router, dict):
                    cls._TASK_SPECIFIC_ROUTER_BANK = loaded_router
            except Exception as exc:
                warnings.warn(f"Failed to load task router bank from {cls._TASK_ROUTER_BANK_PATH}: {exc}")

        if cls._EXPERT_ANCHOR_BANK_PATH and os.path.exists(cls._EXPERT_ANCHOR_BANK_PATH):
            try:
                loaded_anchor = torch.load(cls._EXPERT_ANCHOR_BANK_PATH, map_location="cpu")
                if isinstance(loaded_anchor, dict):
                    cls._EXPERT_ANCHOR_BANK = loaded_anchor
            except Exception as exc:
                warnings.warn(f"Failed to load expert anchor bank from {cls._EXPERT_ANCHOR_BANK_PATH}: {exc}")

    @classmethod
    def reset_aux_loss(cls):
        cls._AUX_LOSS_SUM = None
        cls._AUX_LOSS_COUNT = 0
        cls._AUX_COMPONENT_SUMS = {}
        cls._AUX_COMPONENT_COUNTS = {}
        cls._AUX_COMPONENT_TENSORS = {}
        cls._AUX_LOSS_SOURCES = set()
        cls._USAGE_RECORDED = set()
        cls._ID_CENTER_FOR_LOSS = None
        cls._LAST_AUX_COMPONENTS = "none"
        cls._LAST_AUX_ACCUMULATE_STATUS = "not_attempted"
        cls._LAST_AUX_ACCUMULATE_COUNT = 0
        cls._LAST_CONSUMED_AUX_COUNT = 0
        cls._LAST_CONSUME_STATUS = "not_attempted"
        cls._FORWARD_ID_VECTOR = None
        cls._FORWARD_ID_VECTOR_DETACHED = None
        cls._ID_HEAD_FORWARD_COUNT = 0
        cls._ID_AUX_ATTEMPT_COUNT = 0
        cls._LAST_ID_AUX_STATUS = "not_attempted"
        cls._LAST_SHARED_ANCHOR_STATUS = "not_attempted"
        cls._LAST_SPECIFIC_ANCHOR_STATUS = "not_attempted"
        cls._LAST_ANCHOR_AUX_STATUS = "not_attempted"

    @classmethod
    def consume_aux_loss(cls):
        if cls._DEFER_AUX_LOSS_CONSUMPTION:
            return None
        if cls._AUX_LOSS_SUM is None or cls._AUX_LOSS_COUNT <= 0:
            cls._LAST_AUX_LOSS = None
            cls._LAST_CONSUMED_AUX_COUNT = 0
            cls._LAST_CONSUME_STATUS = (
                f"none sum_is_none={cls._AUX_LOSS_SUM is None} "
                f"count={cls._AUX_LOSS_COUNT} "
                f"last_accumulate_count={cls._LAST_AUX_ACCUMULATE_COUNT} "
                f"last_accumulate={cls._LAST_AUX_ACCUMULATE_STATUS}"
            )
            return None
        cls._LAST_CONSUMED_AUX_COUNT = cls._AUX_LOSS_COUNT
        component_parts = []
        for name in sorted(cls._AUX_COMPONENT_SUMS):
            count = max(1, cls._AUX_COMPONENT_COUNTS.get(name, 0))
            component_parts.append(f"{name}={cls._AUX_COMPONENT_SUMS[name] / float(count):.6f}x{count}")
        cls._LAST_AUX_COMPONENTS = ",".join(component_parts) if component_parts else "none"
        # Keep L_id + L_anchor; do not divide the single ID term by all layers.
        loss = sum(
            value / float(cls._AUX_COMPONENT_COUNTS[name])
            for name, value in cls._AUX_COMPONENT_TENSORS.items()
        )
        cls._LAST_AUX_LOSS = loss.detach().clone() if isinstance(loss, torch.Tensor) else loss
        cls._LAST_CONSUME_STATUS = (
            f"ok count={cls._AUX_LOSS_COUNT} "
            f"components={cls._LAST_AUX_COMPONENTS} "
            f"value={float(loss.detach().float().cpu()):.6f}"
        )
        cls._AUX_LOSS_SUM = None
        cls._AUX_LOSS_COUNT = 0
        cls._AUX_COMPONENT_SUMS = {}
        cls._AUX_COMPONENT_COUNTS = {}
        cls._AUX_COMPONENT_TENSORS = {}
        return loss

    @classmethod
    def save_current_task_prototype(cls):
        if cls._RUNTIME_TASK_NAME is None or cls._CURRENT_TASK_PROTO is None:
            return
        cls._TASK_ID_BANK[cls._RUNTIME_TASK_NAME] = F.normalize(cls._CURRENT_TASK_PROTO.float().cpu(), dim=0)
        if cls._TASK_ID_BANK_PATH:
            try:
                folder = os.path.dirname(cls._TASK_ID_BANK_PATH)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                serializable = {k: v.detach().cpu() for k, v in cls._TASK_ID_BANK.items()}
                torch.save(serializable, cls._TASK_ID_BANK_PATH)
            except Exception as exc:
                warnings.warn(f"Failed to save task id bank to {cls._TASK_ID_BANK_PATH}: {exc}")

        if cls._RUNTIME_TASK_NAME is None:
            return

        for _, module in list(cls._MODULE_REGISTRY.items()):
            if module is None:
                continue
            try:
                module._commit_task_metadata(cls._RUNTIME_TASK_NAME)
            except Exception as exc:
                warnings.warn(f"Failed to commit task metadata for {getattr(module, 'module_key', 'unknown')}: {exc}")

        if cls._TASK_ROUTER_BANK_PATH:
            try:
                folder = os.path.dirname(cls._TASK_ROUTER_BANK_PATH)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                torch.save(cls._TASK_SPECIFIC_ROUTER_BANK, cls._TASK_ROUTER_BANK_PATH)
            except Exception as exc:
                warnings.warn(f"Failed to save task router bank to {cls._TASK_ROUTER_BANK_PATH}: {exc}")

        if cls._EXPERT_ANCHOR_BANK_PATH:
            try:
                folder = os.path.dirname(cls._EXPERT_ANCHOR_BANK_PATH)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                torch.save(cls._EXPERT_ANCHOR_BANK, cls._EXPERT_ANCHOR_BANK_PATH)
            except Exception as exc:
                warnings.warn(f"Failed to save expert anchor bank to {cls._EXPERT_ANCHOR_BANK_PATH}: {exc}")

    @staticmethod
    def _default_router_bank_path(bank_path: Optional[str]) -> Optional[str]:
        if not bank_path:
            return None
        root, ext = os.path.splitext(bank_path)
        if ext:
            return root + ".task_router.pt"
        return bank_path + ".task_router.pt"

    @staticmethod
    def _default_anchor_bank_path(bank_path: Optional[str]) -> Optional[str]:
        if not bank_path:
            return None
        root, ext = os.path.splitext(bank_path)
        if ext:
            return root + ".expert_anchor.pt"
        return bank_path + ".expert_anchor.pt"

    @classmethod
    def _accumulate_aux_loss(cls, loss_value: torch.Tensor, component: str = "unknown", source=None):
        # Checkpoint recomputation must not append a second copy of this loss.
        source_key = (component, source)
        if source is not None and source_key in cls._AUX_LOSS_SOURCES:
            return
        if not torch.isfinite(loss_value.detach()).all():
            cls._LAST_AUX_ACCUMULATE_STATUS = f"skip_non_finite component={component}"
            warnings.warn("Ignore non-finite CLMoE auxiliary loss value.")
            return
        if cls._AUX_LOSS_SUM is None:
            cls._AUX_LOSS_SUM = loss_value
        else:
            cls._AUX_LOSS_SUM = cls._AUX_LOSS_SUM + loss_value
        cls._AUX_LOSS_COUNT += 1
        if source is not None:
            cls._AUX_LOSS_SOURCES.add(source_key)
        previous = cls._AUX_COMPONENT_TENSORS.get(component)
        cls._AUX_COMPONENT_TENSORS[component] = loss_value if previous is None else previous + loss_value
        cls._LAST_AUX_ACCUMULATE_COUNT = cls._AUX_LOSS_COUNT
        value = float(loss_value.detach().float().mean().cpu())
        cls._AUX_COMPONENT_SUMS[component] = cls._AUX_COMPONENT_SUMS.get(component, 0.0) + value
        cls._AUX_COMPONENT_COUNTS[component] = cls._AUX_COMPONENT_COUNTS.get(component, 0) + 1
        cls._LAST_AUX_ACCUMULATE_STATUS = f"ok component={component} value={value:.6f} count={cls._AUX_LOSS_COUNT}"

    @staticmethod
    def _tensor_debug_stats(name: str, tensor: Optional[torch.Tensor]) -> str:
        if tensor is None:
            return f"{name}=None"
        with torch.no_grad():
            data = tensor.detach()
            finite = torch.isfinite(data)
            finite_count = int(finite.sum().item())
            total_count = data.numel()
            nan_count = int(torch.isnan(data).sum().item())
            posinf_count = int(torch.isposinf(data).sum().item())
            neginf_count = int(torch.isneginf(data).sum().item())
            if finite_count > 0:
                finite_data = data[finite].float()
                min_val = float(finite_data.min().cpu())
                max_val = float(finite_data.max().cpu())
                absmax_val = float(finite_data.abs().max().cpu())
                mean_val = float(finite_data.mean().cpu())
            else:
                min_val = float("nan")
                max_val = float("nan")
                absmax_val = float("nan")
                mean_val = float("nan")
        return (
            f"{name}: shape={tuple(data.shape)} dtype={data.dtype} "
            f"finite={finite_count}/{total_count} nan={nan_count} +inf={posinf_count} -inf={neginf_count} "
            f"min={min_val:.6e} max={max_val:.6e} absmax={absmax_val:.6e} mean={mean_val:.6e}"
        )

    def _debug_pre_moe_inputs(
        self,
        x_processed: Optional[torch.Tensor],
        z_id: Optional[torch.Tensor],
        z_for_layer: Optional[torch.Tensor],
        x_conditioned: Optional[torch.Tensor],
    ):
        if os.environ.get("CLMOE_DEBUG_PRE_MOE", "0") != "1":
            return
        max_reports = int(os.environ.get("CLMOE_DEBUG_PRE_MOE_MAX_REPORTS", "200"))
        if self.__class__._PRE_MOE_DEBUG_COUNT >= max_reports:
            return
        tensors = {
            "x_processed": x_processed,
            "z_id": z_id,
            "z_for_layer": z_for_layer,
            "x_conditioned": x_conditioned,
        }
        has_nonfinite = any(
            tensor is not None and not torch.isfinite(tensor.detach()).all()
            for tensor in tensors.values()
        )
        mode = os.environ.get("CLMOE_DEBUG_PRE_MOE_MODE", "nonfinite").strip().lower()
        if mode != "all" and not has_nonfinite:
            return
        self.__class__._PRE_MOE_DEBUG_COUNT += 1
        print(
            "[CLMOE_PRE_MOE] "
            f"report={self.__class__._PRE_MOE_DEBUG_COUNT}/{max_reports} "
            f"module={self.module_key} "
            f"is_id_head={self.is_id_head} "
            f"training={self.training} "
            f"{self._tensor_debug_stats('x_processed', x_processed)} "
            f"{self._tensor_debug_stats('z_id', z_id)} "
            f"{self._tensor_debug_stats('z_for_layer', z_for_layer)} "
            f"{self._tensor_debug_stats('x_conditioned', x_conditioned)}",
            flush=True,
        )

    def _diagnose_nonfinite_delta(
        self,
        x_batch: torch.Tensor,
        dropped: torch.Tensor,
        router: torch.Tensor,
        delta: torch.Tensor,
        debug_expert_stats,
        active_expert_indices,
        z_used: Optional[torch.Tensor],
    ):
        if os.environ.get("CLMOE_DIAGNOSE_NONFINITE", "0") != "1":
            return
        max_reports = int(os.environ.get("CLMOE_DIAGNOSE_NONFINITE_MAX_REPORTS", "20"))
        if self.__class__._DIAGNOSIS_COUNT >= max_reports:
            return
        self.__class__._DIAGNOSIS_COUNT += 1

        x_ok = torch.isfinite(x_batch.detach()).all().item()
        dropped_ok = torch.isfinite(dropped.detach()).all().item()
        router_ok = torch.isfinite(router.detach()).all().item()
        z_ok = True if z_used is None else torch.isfinite(z_used.detach()).all().item()
        delta_ok = torch.isfinite(delta.detach()).all().item()

        bad_expert_outputs = []
        bad_expert_weights = []
        for item in debug_expert_stats:
            if isinstance(item, dict):
                if not item.get("b_out_ok", True):
                    bad_expert_outputs.append(str(item.get("expert", "unknown")))
                if not item.get("a_weight_ok", True) or not item.get("b_weight_ok", True):
                    bad_expert_weights.append(str(item.get("expert", "unknown")))

        if not x_ok or not dropped_ok:
            conclusion = "BAD_X_INPUT"
        elif not z_ok:
            conclusion = "BAD_ID_VECTOR"
        elif bad_expert_weights:
            conclusion = "BAD_EXPERT_WEIGHTS"
        elif not router_ok:
            conclusion = "BAD_ROUTER"
        elif bad_expert_outputs:
            conclusion = "BAD_EXPERT_FORWARD_FROM_FINITE_INPUT"
        elif not delta_ok:
            conclusion = "BAD_DELTA_COMBINATION"
        else:
            conclusion = "NO_NONFINITE_AT_DIAGNOSIS_TIME"

        print(
            "[CLMOE_DIAGNOSIS] "
            f"report={self.__class__._DIAGNOSIS_COUNT}/{max_reports} "
            f"module={self.module_key} "
            f"conclusion={conclusion} "
            f"x_ok={bool(x_ok)} "
            f"dropped_ok={bool(dropped_ok)} "
            f"z_ok={bool(z_ok)} "
            f"router_ok={bool(router_ok)} "
            f"delta_ok={bool(delta_ok)} "
            f"active_experts={active_expert_indices} "
            f"bad_expert_outputs={','.join(bad_expert_outputs) if bad_expert_outputs else 'none'} "
            f"bad_expert_weights={','.join(bad_expert_weights) if bad_expert_weights else 'none'}",
            flush=True,
        )

    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        **kwargs,
    ):
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        self.shared_expert_num = kwargs.pop("shared_expert_num", kwargs.pop("expert_num", 4))
        self.specific_expert_pool_size = kwargs.pop("specific_expert_pool_size", 8)
        self.specific_expert_k = kwargs.pop("specific_expert_k", 2)
        self.shared_group_weight = float(kwargs.pop("shared_group_weight", 0.5))
        self.specific_group_weight = float(kwargs.pop("specific_group_weight", 0.5))
        self.shared_anchor_alpha = kwargs.pop("shared_anchor_alpha", 1.0)
        self.specific_anchor_alpha = kwargs.pop("specific_anchor_alpha", 0.1)
        self.anchor_beta = kwargs.pop("anchor_beta", 2.0)
        self.anchor_min_scale = kwargs.pop("anchor_min_scale", 0.05)
        self.module_key = kwargs.pop("module_key", f"module_{id(self)}")
        if self.shared_expert_num <= 0:
            raise ValueError("shared_expert_num must be > 0")
        if self.specific_expert_pool_size <= 0:
            raise ValueError("specific_expert_pool_size must be > 0")
        if self.specific_expert_k <= 0:
            raise ValueError("specific_expert_k must be > 0")
        if self.specific_expert_k > self.specific_expert_pool_size:
            raise ValueError("specific_expert_k must be <= specific_expert_pool_size")
        if self.shared_group_weight < 0 or self.specific_group_weight < 0:
            raise ValueError("group weights must be >= 0")
        if (self.shared_group_weight + self.specific_group_weight) <= 0:
            raise ValueError("shared_group_weight + specific_group_weight must be > 0")
        self.total_expert_num = self.shared_expert_num + self.specific_expert_pool_size
        self.te_dim = kwargs.pop("task_embedding_dim", 64)
        self.id_vector_dim = kwargs.pop("id_vector_dim", 32)
        self.id_sep_margin = kwargs.pop("id_sep_margin", 0.0)
        self.id_intra_weight = kwargs.pop("id_intra_weight", 0.1)
        self.id_sep_weight = kwargs.pop("id_sep_weight", 0.5)
        self.id_ema_beta = kwargs.pop("id_ema_beta", 0.99)
        kwargs.pop("id_bank_path", None)

        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        CLMoEMOELoraLayer.__init__(self, in_features=in_features, out_features=out_features)

        self.lora_router = nn.ModuleDict({
            f"{adapter_name}_moe": nn.Linear(self.in_features, self.shared_expert_num, bias=False),
        })
        self.lora_specific_router = nn.ModuleDict({
            f"{adapter_name}_specific": nn.Linear(self.in_features, self.specific_expert_pool_size, bias=False),
        })
        self.lora_group_router = nn.ModuleDict({
            f"{adapter_name}_group": nn.Linear(self.in_features, 2, bias=False),
        })
        self.is_id_head = False
        if not self.__class__._ID_HEAD_ASSIGNED:
            self.__class__._ID_HEAD_ASSIGNED = True
            self.is_id_head = True
            hidden_dim = min(64, self.in_features)
            self.lora_id_mlp = nn.Sequential(
                nn.Linear(self.in_features, hidden_dim, bias=True),
                nn.GELU(),
                nn.Linear(hidden_dim, self.id_vector_dim, bias=True),
            )
            self.lora_id_norm = nn.LayerNorm(self.id_vector_dim)
        self.id_mod_scale = nn.Parameter(torch.tensor(0.1))
        self.lora_id_to_router = nn.Linear(self.id_vector_dim, self.shared_expert_num, bias=False)
        self.lora_id_to_specific_router = nn.Linear(self.id_vector_dim, self.specific_expert_pool_size, bias=False)
        self.lora_id_to_group_router = nn.Linear(self.id_vector_dim, 2, bias=False)
        self.lora_specific_expert_keys = nn.Parameter(
            torch.randn(self.specific_expert_pool_size, self.id_vector_dim) * 0.02
        )
        self.specific_expert_keys = nn.Parameter(torch.randn(self.specific_expert_pool_size, self.id_vector_dim) * 0.02)
        self._last_route_stats = {}

        self.weight.requires_grad = False
        self.fan_in_fan_out = fan_in_fan_out
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

        self.last_features = {}
        self.last_input_type = None

        nn.Linear.reset_parameters(self)
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.active_adapter = adapter_name
        self.__class__._MODULE_REGISTRY[self.module_key] = self

    def _adapter_key(self, adapter_name: Optional[str] = None):
        adapter_name = adapter_name or self.active_adapter
        return f"{adapter_name}_moe"

    def _specific_router_key(self, adapter_name: Optional[str] = None):
        adapter_name = adapter_name or self.active_adapter
        return f"{adapter_name}_specific"

    def _group_router_key(self, adapter_name: Optional[str] = None):
        adapter_name = adapter_name or self.active_adapter
        return f"{adapter_name}_group"

    def _has_active_adapter(self):
        key = self._adapter_key(self.active_adapter)
        return key in self.lora_A

    @staticmethod
    def _build_rank_splits(total_rank: int, num_experts: int):
        if num_experts <= 0:
            raise ValueError("num_experts must be > 0")
        if total_rank < num_experts:
            raise ValueError(
                f"LoRA rank r={total_rank} must be >= total number of experts={num_experts} "
                "so every expert gets at least rank 1."
            )
        base = total_rank // num_experts
        rem = total_rank % num_experts
        return [base + (1 if i < rem else 0) for i in range(num_experts)]

    def _get_anchor_entry(self, expert_idx: int):
        module_bank = self.__class__._EXPERT_ANCHOR_BANK.get(self.module_key, {})
        return module_bank.get(int(expert_idx))

    def _capture_expert_anchor(self, expert_idx: int):
        key = self._adapter_key(self.active_adapter)
        a_weight = self.lora_A[key].experts[expert_idx].weight.detach().cpu().clone()
        b_weight = self.lora_B[key].experts[expert_idx].weight.detach().cpu().clone()
        return {"a": a_weight, "b": b_weight, "task": self.__class__._RUNTIME_TASK_NAME}

    def _update_expert_anchor(self, expert_idx: int, task_name: str):
        module_bank = self.__class__._EXPERT_ANCHOR_BANK.setdefault(self.module_key, {})
        snapshot = self._capture_expert_anchor(expert_idx)
        snapshot["task"] = task_name
        module_bank[int(expert_idx)] = snapshot

    def _anchor_scale(self, lam: torch.Tensor):
        return torch.exp(-self.anchor_beta * lam)

    def _compute_anchor_penalty(self, expert_indices, lambdas, alpha, normalizer=None):
        if alpha <= 0:
            return None
        key = self._adapter_key(self.active_adapter)
        total = None
        count = 0
        for idx, lam in zip(expert_indices, lambdas):
            anchor = self._get_anchor_entry(int(idx))
            if not isinstance(anchor, dict):
                continue
            if "a" not in anchor or "b" not in anchor:
                continue
            a_cur = self.lora_A[key].experts[int(idx)].weight
            b_cur = self.lora_B[key].experts[int(idx)].weight
            a_ref = anchor["a"].to(device=a_cur.device, dtype=a_cur.dtype)
            b_ref = anchor["b"].to(device=b_cur.device, dtype=b_cur.dtype)
            dist = (a_cur - a_ref).pow(2).sum() + (b_cur - b_ref).pow(2).sum()
            scale = self._anchor_scale(lam.to(device=dist.device, dtype=dist.dtype))
            item = alpha * scale * dist
            total = item if total is None else total + item
            count += 1
        if total is None or count == 0:
            return None
        return total / float(count if normalizer is None else normalizer)

    def _record_task_usage(self, shared_lambda: torch.Tensor, specific_lambda: torch.Tensor):
        if not self.training:
            return
        if self.__class__._RUNTIME_TASK_NAME is None:
            return
        if self.module_key in self.__class__._USAGE_RECORDED:
            return
        usage = self.__class__._TASK_EXPERT_USAGE.setdefault(
            self.module_key,
            {
                "shared": torch.zeros(self.shared_expert_num, dtype=torch.float32),
                "specific": torch.zeros(self.specific_expert_pool_size, dtype=torch.float32),
                "specific_selected_count": torch.zeros(self.specific_expert_pool_size, dtype=torch.float32),
                "steps": torch.tensor(0.0, dtype=torch.float32),
            },
        )
        usage["shared"] += shared_lambda.detach().float().cpu()
        usage["specific"] += specific_lambda.detach().float().cpu()
        stats = self._last_route_stats if isinstance(self._last_route_stats, dict) else {}
        selected_specific = stats.get("selected_specific", None)
        if isinstance(selected_specific, torch.Tensor) and selected_specific.numel() > 0:
            selected_flat = selected_specific.detach().reshape(-1).long().cpu()
            selected_flat = selected_flat[(selected_flat >= 0) & (selected_flat < self.specific_expert_pool_size)]
            if selected_flat.numel() > 0:
                usage["specific_selected_count"] += torch.bincount(
                    selected_flat,
                    minlength=self.specific_expert_pool_size,
                ).float()
        usage["steps"] += 1.0
        self.__class__._USAGE_RECORDED.add(self.module_key)

    def _get_task_saved_specific_router(self):
        task_name = self.__class__._EVAL_SELECTED_TASK_NAME or self.__class__._RUNTIME_TASK_NAME
        if task_name is None:
            return None
        task_bank = self.__class__._TASK_SPECIFIC_ROUTER_BANK.get(task_name, {})
        module_entry = task_bank.get(self.module_key, None)
        if not isinstance(module_entry, dict):
            return None
        return module_entry

    @classmethod
    def _select_eval_task_from_id(cls, z_id: Optional[torch.Tensor]) -> Optional[str]:
        if z_id is None or not cls._TASK_ID_BANK:
            cls._EVAL_SELECTED_TASK_NAME = None
            return None
        if z_id.dim() > 1:
            query = z_id.detach().float().mean(dim=0)
        else:
            query = z_id.detach().float()
        query = F.normalize(query, dim=0).cpu()
        best_name = None
        best_score = None
        for name, vec in cls._TASK_ID_BANK.items():
            if not isinstance(vec, torch.Tensor):
                continue
            score = torch.dot(query, F.normalize(vec.float().cpu(), dim=0))
            if best_score is None or float(score) > best_score:
                best_name = name
                best_score = float(score)
        cls._EVAL_SELECTED_TASK_NAME = best_name
        return best_name

    def _commit_task_metadata(self, task_name: str):
        usage = self.__class__._TASK_EXPERT_USAGE.get(self.module_key)
        if usage is None:
            return
        shared_scores = usage["shared"]
        specific_scores = usage["specific"]
        if shared_scores.numel() == 0 or specific_scores.numel() == 0:
            return
        shared_anchor_topk = int(os.environ.get("CLMOE_SHARED_ANCHOR_TOPK", str(self.specific_expert_k)))
        shared_anchor_topk = max(1, min(shared_anchor_topk, int(shared_scores.numel())))
        _, shared_topk_idx = torch.topk(shared_scores, k=shared_anchor_topk)
        topk = min(self.specific_expert_k, int(specific_scores.numel()))
        topk_vals, topk_idx = torch.topk(specific_scores, k=topk)
        prob_mode = os.environ.get("CLMOE_ROUTER_PROB_MODE", "normalize").strip().lower()
        if prob_mode == "softmax":
            router_temp = float(os.environ.get("CLMOE_ROUTER_TEMP", "1.0"))
            router_temp = max(router_temp, 1.0e-6)
            probs = torch.softmax(topk_vals / router_temp, dim=0)
        else:
            topk_sum = topk_vals.float().sum()
            if torch.isfinite(topk_sum) and float(topk_sum.item()) > 0.0:
                probs = topk_vals.float() / topk_sum
            else:
                probs = torch.full_like(topk_vals.float(), 1.0 / float(topk))

        task_entry = self.__class__._TASK_SPECIFIC_ROUTER_BANK.setdefault(task_name, {})
        task_entry[self.module_key] = {
            "indices": topk_idx.detach().cpu(),
            "probs": probs.detach().cpu(),
            "prob_mode": prob_mode,
            "specific_scores": specific_scores.detach().cpu(),
            "specific_selected_count": usage.get(
                "specific_selected_count",
                torch.zeros_like(specific_scores),
            ).detach().cpu(),
            "steps": usage.get("steps", torch.tensor(0.0, dtype=torch.float32)).detach().cpu(),
        }

        for shared_idx in shared_topk_idx.detach().cpu().tolist():
            self._update_expert_anchor(int(shared_idx), task_name)
        for specific_idx in range(self.specific_expert_pool_size):
            self._update_expert_anchor(int(self.shared_expert_num + specific_idx), task_name)

    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        shared_key = self._adapter_key(adapter_name)
        specific_key = self._specific_router_key(adapter_name)
        group_key = self._group_router_key(adapter_name)
        if shared_key not in self.lora_router:
            self.lora_router.update(
                nn.ModuleDict({shared_key: nn.Linear(self.in_features, self.shared_expert_num, bias=False)})
            )
        if specific_key not in self.lora_specific_router:
            self.lora_specific_router.update(
                nn.ModuleDict({specific_key: nn.Linear(self.in_features, self.specific_expert_pool_size, bias=False)})
            )
        if group_key not in self.lora_group_router:
            self.lora_group_router.update(
                nn.ModuleDict({group_key: nn.Linear(self.in_features, 2, bias=False)})
            )

        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()
        self.lora_dropout.update(nn.ModuleDict({adapter_name: lora_dropout_layer}))

        if r > 0:
            rank_splits = self._build_rank_splits(r, self.total_expert_num)
            self.lora_A.update(nn.ModuleDict({
                shared_key: CLMoEMOELinearA(self.in_features, r, self.total_expert_num, rank_splits=rank_splits),
            }))
            self.lora_B.update(nn.ModuleDict({
                shared_key: CLMoEMOELinearB(r, self.out_features, self.total_expert_num, rank_splits=rank_splits),
            }))
            self.scaling[adapter_name] = lora_alpha / r

        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
        self.to(device=self.weight.device, dtype=self.weight.dtype)

    def merge(self):
        warnings.warn("Dynamic routed CL-MoE LoRA should not be merged. Skipping merge().")

    def unmerge(self):
        warnings.warn("Dynamic routed CL-MoE LoRA was not merged. Skipping unmerge().")

    def _compute_cross_modal_features(self, x: torch.Tensor, modality_mask: Optional[torch.Tensor]):
        return x

    def _masked_mean_pool(self, x: torch.Tensor, modality_mask: Optional[torch.Tensor]):
        if x.dim() == 2:
            return x.mean(dim=0, keepdim=True)

        if modality_mask is None:
            return x.mean(dim=1)

        valid = (modality_mask >= 0).to(dtype=x.dtype, device=x.device)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (x * valid.unsqueeze(-1)).sum(dim=1) / denom
        return pooled

    def _compute_id_vector(self, x_processed: torch.Tensor, modality_mask: Optional[torch.Tensor]):
        if not self.is_id_head:
            return None
        pooled = self._masked_mean_pool(x_processed, modality_mask)
        mlp_dtype = self.lora_id_mlp[0].weight.dtype
        pooled_for_mlp = pooled.to(dtype=mlp_dtype)
        z_mlp = self.lora_id_mlp(pooled_for_mlp)
        norm_dtype = self.lora_id_norm.weight.dtype
        z_norm_in = z_mlp.to(dtype=norm_dtype)
        z_norm = self.lora_id_norm(z_norm_in)
        z = F.normalize(z_norm.float(), dim=-1, eps=1e-6).to(dtype=pooled.dtype)

        debug_id = os.environ.get("CLMOE_DEBUG_ID_VECTOR", "0") == "1"
        has_nonfinite = (
            not torch.isfinite(pooled).all()
            or not torch.isfinite(z_mlp).all()
            or not torch.isfinite(z_norm).all()
            or not torch.isfinite(z).all()
        )
        if debug_id or has_nonfinite:
            max_reports = int(os.environ.get("CLMOE_DEBUG_ID_VECTOR_MAX_REPORTS", "50"))
            if self.__class__._ID_DEBUG_COUNT < max_reports:
                self.__class__._ID_DEBUG_COUNT += 1
                print(
                    "[CLMOE_ID_VECTOR] "
                    f"report={self.__class__._ID_DEBUG_COUNT}/{max_reports} "
                    f"module={self.module_key} "
                    f"{self._tensor_debug_stats('pooled', pooled)} "
                    f"{self._tensor_debug_stats('pooled_for_mlp', pooled_for_mlp)} "
                    f"{self._tensor_debug_stats('z_mlp', z_mlp)} "
                    f"{self._tensor_debug_stats('z_norm_in', z_norm_in)} "
                    f"{self._tensor_debug_stats('z_norm', z_norm)} "
                    f"{self._tensor_debug_stats('z_after_normalize', z)}",
                    flush=True,
                )

        if not torch.isfinite(z).all():
            if not self.training:
                warnings.warn(
                    f"Non-finite CLMoE id vector generated in {self.module_key}; "
                    "using pooled-feature fallback id."
                )
            pooled_float = torch.nan_to_num(pooled.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if pooled_float.shape[-1] >= self.id_vector_dim:
                z_fallback = pooled_float[:, : self.id_vector_dim]
            else:
                pad = pooled_float.new_zeros((pooled_float.shape[0], self.id_vector_dim - pooled_float.shape[-1]))
                z_fallback = torch.cat([pooled_float, pad], dim=-1)
            z = F.normalize(z_fallback, dim=-1, eps=1e-6).to(dtype=pooled.dtype)
            if not torch.isfinite(z).all():
                z = torch.zeros((pooled.shape[0], self.id_vector_dim), device=pooled.device, dtype=pooled.dtype)
                z[:, 0] = 1.0
        return z

    def _expand_id(self, z_id: torch.Tensor, target_dim: int):
        if z_id.dim() == 1:
            z = z_id.unsqueeze(0)
        else:
            z = z_id
        repeat = (target_dim + z.shape[-1] - 1) // z.shape[-1]
        expanded = z.repeat(1, repeat)[:, :target_dim]
        return expanded

    def _apply_id_conditioning(self, x_processed: torch.Tensor, z_id: Optional[torch.Tensor]):
        if z_id is None:
            return x_processed
        if not torch.isfinite(z_id).all():
            if not self.training:
                warnings.warn(
                    f"Non-finite CLMoE id vector in {self.module_key}; "
                    "skipping id conditioning for this forward."
                )
            return x_processed
        expanded = self._expand_id(z_id, x_processed.shape[-1]).to(dtype=x_processed.dtype, device=x_processed.device)
        if x_processed.dim() == 2:
            return x_processed + self.id_mod_scale * expanded.squeeze(0)
        return x_processed + self.id_mod_scale * expanded.unsqueeze(1)

    def _update_task_prototype(self, z_id: torch.Tensor):
        if self.__class__._RUNTIME_TASK_NAME is None:
            return
        batch_center = F.normalize(z_id.detach().mean(dim=0).float().cpu(), dim=0)
        if self.__class__._CURRENT_TASK_PROTO is None:
            self.__class__._CURRENT_TASK_PROTO = batch_center
            return
        beta = self.id_ema_beta
        updated = beta * self.__class__._CURRENT_TASK_PROTO + (1.0 - beta) * batch_center
        self.__class__._CURRENT_TASK_PROTO = F.normalize(updated, dim=0)

    def _compute_id_aux_loss(self, z_id: torch.Tensor):
        if self.__class__._RUNTIME_TASK_NAME is None:
            self.__class__._LAST_ID_AUX_STATUS = "task_name_none"
            return None

        # Freeze the reference for this logical forward and its recomputation.
        if self.__class__._ID_CENTER_FOR_LOSS is None:
            self._update_task_prototype(z_id)
            if self.__class__._CURRENT_TASK_PROTO is not None:
                self.__class__._ID_CENTER_FOR_LOSS = self.__class__._CURRENT_TASK_PROTO.detach().clone()
        if self.__class__._CURRENT_TASK_PROTO is None:
            self.__class__._LAST_ID_AUX_STATUS = "prototype_none_after_update"
            return None

        proto = self.__class__._ID_CENTER_FOR_LOSS.to(device=z_id.device, dtype=z_id.dtype)
        intra = 1.0 - F.cosine_similarity(z_id, proto.unsqueeze(0), dim=-1).mean()

        hist = []
        for name, vec in self.__class__._TASK_ID_BANK.items():
            if name == self.__class__._RUNTIME_TASK_NAME:
                continue
            hist.append(vec.to(device=z_id.device, dtype=z_id.dtype))

        if len(hist) > 0:
            hist_bank = torch.stack(hist, dim=0)
            sims = torch.matmul(z_id, hist_bank.transpose(0, 1))
            # Eq. (10): mean hinge penalty over all historical task centers.
            sep = F.relu(sims).mean()
        else:
            sep = z_id.new_zeros(())

        loss = self.id_intra_weight * intra + self.id_sep_weight * sep
        if not torch.isfinite(loss):
            self.__class__._LAST_ID_AUX_STATUS = (
                f"non_finite_loss intra={float(intra.detach().float().cpu())} "
                f"sep={float(sep.detach().float().cpu())}"
            )
            return None
        self.__class__._LAST_ID_AUX_STATUS = (
            f"ok intra={float(intra.detach().float().cpu()):.6f} "
            f"sep={float(sep.detach().float().cpu()):.6f} "
            f"loss={float(loss.detach().float().cpu()):.6f}"
        )
        return loss

    def _compute_moe(self, x: torch.Tensor, z_id: Optional[torch.Tensor] = None):
        squeeze_batch = False
        if x.dim() == 2:
            x_batch = x.unsqueeze(0)
            squeeze_batch = True
        else:
            x_batch = x

        # ---- When z_id is None (bypass mode): skip all id-based routing biases ----
        z_batch = None
        if z_id is not None:
            if z_id.dim() == 1:
                z_batch = z_id.unsqueeze(0)
            else:
                z_batch = z_id
            if z_batch.shape[0] == 1 and x_batch.shape[0] > 1:
                z_batch = z_batch.expand(x_batch.shape[0], -1)
            if z_batch.shape[0] != x_batch.shape[0]:
                raise ValueError(
                    f"z_id batch {z_batch.shape[0]} must match input batch {x_batch.shape[0]}"
                )
        # ----------------------------------------------------------------

        shared_key = self._adapter_key(self.active_adapter)
        specific_key = self._specific_router_key(self.active_adapter)

        compute_fp32 = (not self.training) and os.environ.get("CLMOE_DELTA_FP32", "0") == "1"
        shared_in_dtype = torch.float32 if compute_fp32 else self.lora_router[shared_key].weight.dtype
        shared_weight = self.lora_router[shared_key].weight.to(dtype=shared_in_dtype)
        shared_logits = F.linear(x_batch.to(dtype=shared_in_dtype), shared_weight)
        shared_logits = torch.nan_to_num(shared_logits.float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        shared_router = torch.softmax(shared_logits, dim=-1)

        specific_in_dtype = torch.float32 if compute_fp32 else self.lora_specific_router[specific_key].weight.dtype
        specific_weight = self.lora_specific_router[specific_key].weight.to(dtype=specific_in_dtype)
        specific_logits = F.linear(x_batch.to(dtype=specific_in_dtype), specific_weight)
        specific_logits = torch.nan_to_num(specific_logits.float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)

        dropped = self.lora_dropout[self.active_adapter](x_batch)
        if compute_fp32:
            dropped = dropped.float()
        delta = torch.zeros(
            (*dropped.shape[:-1], self.out_features),
            dtype=torch.float32 if compute_fp32 else dropped.dtype,
            device=dropped.device,
        )

        expert_outputs = []

        def _expert_forward(expert_idx: int, expert_input: torch.Tensor):
            if compute_fp32:
                a_out = F.linear(
                    expert_input,
                    self.lora_A[shared_key].experts[expert_idx].weight.to(
                        device=expert_input.device, dtype=torch.float32
                    ),
                    None,
                )
                return F.linear(
                    a_out,
                    self.lora_B[shared_key].experts[expert_idx].weight.to(
                        device=expert_input.device, dtype=torch.float32
                    ),
                    None,
                )
            a_out = self.lora_A[shared_key].experts[expert_idx](expert_input)
            return self.lora_B[shared_key].experts[expert_idx](a_out)

        def _expert_forward_with_debug(expert_idx: int, expert_input: torch.Tensor):
            a_weight = self.lora_A[shared_key].experts[expert_idx].weight
            b_weight = self.lora_B[shared_key].experts[expert_idx].weight
            if compute_fp32:
                a_out = F.linear(
                    expert_input,
                    a_weight.to(device=expert_input.device, dtype=torch.float32),
                    None,
                )
                b_out = F.linear(
                    a_out,
                    b_weight.to(device=expert_input.device, dtype=torch.float32),
                    None,
                )
            else:
                a_out = self.lora_A[shared_key].experts[expert_idx](expert_input)
                b_out = self.lora_B[shared_key].experts[expert_idx](a_out)
            return a_out, b_out, a_weight, b_weight

        if z_batch is not None:
            z_norm = F.normalize(z_batch.float(), dim=-1)
            key_dtype = torch.float32 if compute_fp32 else self.lora_specific_expert_keys.dtype
            pool_keys = F.normalize(
                self.lora_specific_expert_keys.to(device=z_norm.device, dtype=key_dtype),
                dim=-1,
            )
            sim = torch.matmul(z_norm.to(dtype=key_dtype), pool_keys.transpose(0, 1))
            sim = torch.nan_to_num(sim.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            topk = min(self.specific_expert_k, self.specific_expert_pool_size)
            affinity_prior = torch.softmax(sim, dim=-1)
            _, topk_idx = torch.topk(sim, k=topk, dim=-1)
        else:
            # Bypass mode: use all specific experts with equal probability
            topk = self.specific_expert_pool_size

        # The same input-to-key routing is used for training and inference.
        num_pool = self.specific_expert_pool_size
        batch_dim = specific_logits.shape[0]

        if z_batch is not None:
            # Normalize over the full pool, then retain Top-K weights unchanged.
            selected_mask = torch.zeros_like(sim, dtype=torch.bool)
            selected_mask.scatter_(1, topk_idx, True)
            full_specific_router = torch.softmax(
                specific_logits + affinity_prior.unsqueeze(1), dim=-1
            )
            specific_router = full_specific_router * selected_mask.unsqueeze(1).to(
                dtype=full_specific_router.dtype
            )
            self._last_route_stats = {
                "shared_lambda": None,  # filled below
                "specific_lambda": None,
                "selected_specific": topk_idx.detach(),
            }
        else:
            # ---- Bypass path: uniform specific router, no scatter ----
            specific_router = torch.full(
                (batch_dim, x_batch.shape[1], num_pool),
                1.0 / float(num_pool),
                dtype=torch.float32,
                device=specific_logits.device,
            )
            self._last_route_stats = {
                "shared_lambda": None,
                "specific_lambda": None,
                "selected_specific": torch.arange(num_pool, device=x_batch.device, dtype=torch.long),
            }

        shared_group_weight = self.shared_group_weight
        specific_group_weight = self.specific_group_weight
        if not self.training and self.__class__._EVAL_SHARED_GROUP_WEIGHT is not None:
            shared_group_weight = float(self.__class__._EVAL_SHARED_GROUP_WEIGHT)
        if not self.training and self.__class__._EVAL_SPECIFIC_GROUP_WEIGHT is not None:
            specific_group_weight = float(self.__class__._EVAL_SPECIFIC_GROUP_WEIGHT)
        group_sum = shared_group_weight + specific_group_weight
        shared_ratio = shared_group_weight / group_sum
        specific_ratio = specific_group_weight / group_sum
        group_prob = torch.empty(
            (*shared_router.shape[:-1], 2),
            dtype=shared_router.dtype,
            device=shared_router.device,
        )
        group_prob[..., 0] = shared_ratio
        group_prob[..., 1] = specific_ratio

        router_shared = shared_router * group_prob[..., 0:1]
        router_specific = specific_router * group_prob[..., 1:2]
        router = torch.cat([router_shared, router_specific], dim=-1)

        shared_lambda = router_shared.mean(dim=(0, 1))
        specific_lambda = router_specific.mean(dim=(0, 1))
        self._record_task_usage(shared_lambda, specific_lambda)
        self._last_route_stats["shared_lambda"] = shared_lambda.detach()
        self._last_route_stats["specific_lambda"] = specific_lambda.detach()

        if z_batch is not None:
            selected_specific = torch.unique(topk_idx.detach().reshape(-1)).to(dtype=torch.long)
        else:
            selected_specific = torch.arange(num_pool, device=x_batch.device, dtype=torch.long)

        active_expert_indices = list(range(self.shared_expert_num))
        active_expert_indices.extend(
            int(self.shared_expert_num + idx) for idx in selected_specific.detach().cpu().tolist()
        )

        debug_expert_stats = []
        debug_nonfinite = (
            os.environ.get("CLMOE_DEBUG_NONFINITE_DELTA", "0") == "1"
            or os.environ.get("CLMOE_DIAGNOSE_NONFINITE", "0") == "1"
        )
        for i in active_expert_indices:
            if i < 0 or i >= self.total_expert_num:
                continue
            if debug_nonfinite:
                a_out, raw_b_out, a_weight, b_weight = _expert_forward_with_debug(i, dropped)
                b_out = raw_b_out.to(dtype=delta.dtype)
                with torch.no_grad():
                    finite = torch.isfinite(b_out.detach())
                    finite_count = int(finite.sum().item())
                    total_count = b_out.numel()
                    if finite_count > 0:
                        finite_data = b_out.detach()[finite].float()
                        absmax_val = float(finite_data.abs().max().cpu())
                        max_val = float(finite_data.max().cpu())
                        min_val = float(finite_data.min().cpu())
                    else:
                        absmax_val = float("nan")
                        max_val = float("nan")
                        min_val = float("nan")
                    debug_expert_stats.append({
                        "expert": i,
                        "text": (
                            f"expert={i} finite={finite_count}/{total_count} "
                            f"min={min_val:.6e} max={max_val:.6e} absmax={absmax_val:.6e} "
                            f"{self._tensor_debug_stats('a_weight', a_weight)} "
                            f"{self._tensor_debug_stats('b_weight', b_weight)} "
                            f"{self._tensor_debug_stats('a_out', a_out)} "
                            f"{self._tensor_debug_stats('b_out', raw_b_out)}"
                        ),
                        "a_weight_ok": bool(torch.isfinite(a_weight.detach()).all().item()),
                        "b_weight_ok": bool(torch.isfinite(b_weight.detach()).all().item()),
                        "a_out_ok": bool(torch.isfinite(a_out.detach()).all().item()),
                        "b_out_ok": bool(torch.isfinite(raw_b_out.detach()).all().item()),
                    })
            else:
                b_out = _expert_forward(i, dropped).to(dtype=delta.dtype)
            delta = delta + b_out * router[..., i].unsqueeze(-1).to(dtype=delta.dtype)
            if self._CAPTURE_FEATURES:
                expert_outputs.append(b_out.detach().float().cpu())

        delta = delta * self.scaling[self.active_adapter]
        # ---- Eval‑mode MoE global scaling ----
        if not self.training and self.__class__._MOE_EVAL_SCALE != 1.0:
            delta = delta * self.__class__._MOE_EVAL_SCALE
        if not self.training and not torch.isfinite(delta).all():
            self._diagnose_nonfinite_delta(
                x_batch=x_batch,
                dropped=dropped,
                router=router,
                delta=delta,
                debug_expert_stats=debug_expert_stats,
                active_expert_indices=active_expert_indices,
                z_used=z_batch,
            )
            if debug_nonfinite:
                max_reports = int(os.environ.get("CLMOE_DEBUG_NONFINITE_MAX_REPORTS", "20"))
                if self.__class__._NONFINITE_DEBUG_COUNT < max_reports:
                    self.__class__._NONFINITE_DEBUG_COUNT += 1
                    print(
                        "[CLMOE_NONFINITE_DELTA] "
                        f"report={self.__class__._NONFINITE_DEBUG_COUNT}/{max_reports} "
                        f"module={self.module_key} "
                        f"active_experts={active_expert_indices} "
                        f"scaling={float(self.scaling[self.active_adapter]):.6e} "
                        f"eval_scale={float(self.__class__._MOE_EVAL_SCALE):.6e} "
                        f"group_shared={float(shared_ratio):.6e} "
                        f"group_specific={float(specific_ratio):.6e} "
                        f"{self._tensor_debug_stats('x_batch', x_batch)} "
                        f"{self._tensor_debug_stats('dropped', dropped)} "
                        f"{self._tensor_debug_stats('shared_router', shared_router)} "
                        f"{self._tensor_debug_stats('specific_router', specific_router)} "
                        f"{self._tensor_debug_stats('router', router)} "
                        f"{self._tensor_debug_stats('delta_before_nan_to_num', delta)}",
                        flush=True,
                    )
                    for stat in debug_expert_stats:
                        if isinstance(stat, dict):
                            stat = stat.get("text", stat)
                        print(f"[CLMOE_NONFINITE_EXPERT] module={self.module_key} {stat}", flush=True)
            warnings.warn(
                f"Non-finite CLMoE delta in {self.module_key}; zeroing adapter delta for this forward."
            )
            delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        # --------------------------------------
        if squeeze_batch:
            delta = delta.squeeze(0)
            router = router.squeeze(0)
        if compute_fp32:
            delta = delta.to(dtype=x_batch.dtype)
        return delta, router, expert_outputs

    def _compute_current_anchor_loss(self):
        if not self.training:
            self.__class__._LAST_ANCHOR_AUX_STATUS = "not_training"
            return None
        if os.environ.get("CLMOE_DISABLE_ANCHOR", "0") == "1":
            self.__class__._LAST_ANCHOR_AUX_STATUS = "disabled"
            self.__class__._LAST_SHARED_ANCHOR_STATUS = "disabled"
            self.__class__._LAST_SPECIFIC_ANCHOR_STATUS = "disabled"
            return None
        stats = self._last_route_stats if isinstance(self._last_route_stats, dict) else {}
        shared_lambda = stats.get("shared_lambda", None)
        specific_lambda = stats.get("specific_lambda", None)
        selected_specific = stats.get("selected_specific", None)
        if shared_lambda is None or specific_lambda is None:
            self.__class__._LAST_ANCHOR_AUX_STATUS = "missing_route_stats"
            self.__class__._LAST_SHARED_ANCHOR_STATUS = "missing_route_stats"
            self.__class__._LAST_SPECIFIC_ANCHOR_STATUS = "missing_route_stats"
            return None

        shared_anchor_topk = int(os.environ.get("CLMOE_SHARED_ANCHOR_TOPK", str(self.specific_expert_k)))
        shared_anchor_topk = max(1, min(shared_anchor_topk, int(shared_lambda.numel())))
        shared_lams, shared_indices = torch.topk(shared_lambda, k=shared_anchor_topk)
        shared_has_count = sum(
            1 for idx in shared_indices.detach().cpu().tolist()
            if isinstance(self._get_anchor_entry(int(idx)), dict)
        )
        shared_loss = self._compute_anchor_penalty(
            [int(idx) for idx in shared_indices.detach().cpu().tolist()],
            [lam for lam in shared_lams],
            self.shared_anchor_alpha,
            normalizer=shared_anchor_topk,
        )
        if shared_loss is None:
            self.__class__._LAST_SHARED_ANCHOR_STATUS = (
                f"none topk={shared_anchor_topk} has_anchor_count={shared_has_count} "
                f"indices={[int(idx) for idx in shared_indices.detach().cpu().tolist()]} "
                f"lambda={[round(float(lam.detach().float().cpu()), 6) for lam in shared_lams]} "
                f"alpha={float(self.shared_anchor_alpha):.6f}"
            )
        else:
            self.__class__._LAST_SHARED_ANCHOR_STATUS = (
                f"ok topk={shared_anchor_topk} has_anchor_count={shared_has_count} "
                f"indices={[int(idx) for idx in shared_indices.detach().cpu().tolist()]} "
                f"lambda={[round(float(lam.detach().float().cpu()), 6) for lam in shared_lams]} "
                f"loss={float(shared_loss.detach().float().cpu()):.6f}"
            )

        if isinstance(selected_specific, torch.Tensor) and selected_specific.numel() > 0:
            specific_local_indices = [
                int(idx) for idx in torch.unique(selected_specific.reshape(-1)).detach().cpu().tolist()
                if 0 <= int(idx) < self.specific_expert_pool_size
            ]
        else:
            specific_local_indices = list(range(self.specific_expert_pool_size))
        global_indices = [self.shared_expert_num + idx for idx in specific_local_indices]
        specific_lam = [specific_lambda[idx] for idx in specific_local_indices]
        specific_has_count = sum(
            1 for idx in global_indices
            if isinstance(self._get_anchor_entry(int(idx)), dict)
        )
        specific_loss = self._compute_anchor_penalty(
            global_indices,
            specific_lam,
            self.specific_anchor_alpha,
        )
        if specific_loss is None:
            self.__class__._LAST_SPECIFIC_ANCHOR_STATUS = (
                f"none selected_specific={specific_local_indices} has_anchor_count={specific_has_count} "
                f"lambda={[round(float(lam.detach().float().cpu()), 6) for lam in specific_lam]} "
                f"alpha={float(self.specific_anchor_alpha):.6f}"
            )
        else:
            self.__class__._LAST_SPECIFIC_ANCHOR_STATUS = (
                f"ok selected_specific={specific_local_indices} has_anchor_count={specific_has_count} "
                f"lambda={[round(float(lam.detach().float().cpu()), 6) for lam in specific_lam]} "
                f"loss={float(specific_loss.detach().float().cpu()):.6f}"
            )

        if shared_loss is None:
            self.__class__._LAST_ANCHOR_AUX_STATUS = "specific_only" if specific_loss is not None else "none"
            return specific_loss
        if specific_loss is None:
            self.__class__._LAST_ANCHOR_AUX_STATUS = "shared_only"
            return shared_loss
        self.__class__._LAST_ANCHOR_AUX_STATUS = "shared_plus_specific"
        return shared_loss + specific_loss

    def _save_cache(self, x_in, x_processed, delta, router, expert_outputs):
        if not self._CAPTURE_FEATURES:
            return
        self.last_features["moe"] = {
            "input": None if x_in is None else x_in.detach().float().cpu(),
            "processed_input": None if x_processed is None else x_processed.detach().float().cpu(),
            "delta": None if delta is None else delta.detach().float().cpu(),
            "router": None if router is None else router.detach().float().cpu(),
            "expert_outputs": expert_outputs,
        }

    def forward(self, x: torch.Tensor, input_type: str = "text", modality_mask: Optional[torch.Tensor] = None, **kwargs):
        previous_dtype = x.dtype
        self.last_features = {}
        self.last_input_type = input_type

        base = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if self.disable_adapters or not self._has_active_adapter() or self.r.get(self.active_adapter, 0) <= 0:
            return base.to(previous_dtype)
        if self.training and not torch.is_grad_enabled():
            raise RuntimeError(
                "SSAG-MoE training requires non-reentrant gradient checkpointing "
                "(use_reentrant=False), or gradient checkpointing disabled."
            )
        if not self.training and float(self.__class__._MOE_EVAL_SCALE) == 0.0:
            return base.to(previous_dtype)

        x = x.to(self.weight.dtype)

        # ---- Bypass cross-modal + id conditioning for diagnosis ----
        if self.__class__._BYPASS_CROSS_MODAL:
            # Feed raw x directly into MoE, skip cross_modal_features and id_conditioning
            z_for_layer = None  # _compute_moe handles z_id=None
            x_conditioned = x
            self._debug_pre_moe_inputs(x, None, z_for_layer, x_conditioned)
            delta, router, expert_outputs = self._compute_moe(x_conditioned, z_for_layer)
            self._save_cache(x, x_conditioned, delta, router, expert_outputs)
            result = (base + delta).to(previous_dtype)
            return result
        # ------------------------------------------------

        if modality_mask is None:
            modality_mask = self.__class__._GLOBAL_MODALITY_MASK
        if modality_mask is not None:
            if modality_mask.dim() == x.dim() and modality_mask.shape[-1] == 1:
                modality_mask = modality_mask.squeeze(-1)
            if modality_mask.shape != x.shape[:-1]:
                raise ValueError(
                    f"modality_mask shape {tuple(modality_mask.shape)} must match token dims {tuple(x.shape[:-1])}"
                )
            modality_mask = modality_mask.to(device=x.device)

        x_processed = x

        z_id = self.__class__._FORWARD_ID_VECTOR
        if z_id is None or (self.training and self.is_id_head):
            if self.is_id_head:
                self.__class__._ID_HEAD_FORWARD_COUNT += 1
                z_id = self._compute_id_vector(x_processed, modality_mask)
                if z_id is None:
                    pooled = self._masked_mean_pool(x_processed, modality_mask)
                    if pooled.shape[-1] >= self.id_vector_dim:
                        z_raw = pooled[:, : self.id_vector_dim]
                    else:
                        pad = pooled.new_zeros((pooled.shape[0], self.id_vector_dim - pooled.shape[-1]))
                        z_raw = torch.cat([pooled, pad], dim=-1)
                    z_id = F.normalize(z_raw, dim=-1)
                self.__class__._FORWARD_ID_VECTOR = z_id
                self.__class__._FORWARD_ID_VECTOR_DETACHED = z_id.detach()

                aux_loss = self._compute_id_aux_loss(z_id)
                self.__class__._ID_AUX_ATTEMPT_COUNT += 1
                if aux_loss is not None:
                    self.__class__._accumulate_aux_loss(aux_loss, component="id", source=self.module_key)
            else:
                pooled = self._masked_mean_pool(x_processed, modality_mask)
                if pooled.shape[-1] >= self.id_vector_dim:
                    z_raw = pooled[:, : self.id_vector_dim]
                else:
                    pad = pooled.new_zeros((pooled.shape[0], self.id_vector_dim - pooled.shape[-1]))
                    z_raw = torch.cat([pooled, pad], dim=-1)
                z_id = F.normalize(z_raw, dim=-1)

        disable_id = os.environ.get("CLMOE_DISABLE_ID", "0") == "1"
        disable_id_conditioning = disable_id or os.environ.get("CLMOE_DISABLE_ID_CONDITIONING", "1") == "1"
        disable_id_routing = disable_id or os.environ.get("CLMOE_DISABLE_ID_ROUTING", "0") == "1"

        if disable_id_routing:
            z_for_layer = None
        elif self.is_id_head:
            z_for_layer = z_id
        else:
            z_for_layer = self.__class__._FORWARD_ID_VECTOR_DETACHED
            if z_for_layer is None:
                z_for_layer = z_id.detach()
        if z_for_layer is not None and not torch.isfinite(z_for_layer).all():
            if not self.training:
                warnings.warn(
                    f"Non-finite CLMoE id vector before MoE in {self.module_key}; "
                    "using no-id fallback for this forward."
                )
            z_for_layer = None
        if disable_id_conditioning:
            x_conditioned = x_processed
        else:
            x_conditioned = self._apply_id_conditioning(x_processed, z_for_layer)
        self._debug_pre_moe_inputs(x_processed, z_id, z_for_layer, x_conditioned)

        delta, router, expert_outputs = self._compute_moe(x_conditioned, z_for_layer)
        anchor_loss = self._compute_current_anchor_loss()
        if anchor_loss is not None:
            self.__class__._accumulate_aux_loss(anchor_loss, component="anchor", source=self.module_key)
        if modality_mask is not None:
            valid = modality_mask >= 0
            if x_conditioned.dim() == 3:
                delta = delta * valid.unsqueeze(-1).to(dtype=delta.dtype)
            else:
                delta = delta * valid.to(dtype=delta.dtype).unsqueeze(-1)
        self._save_cache(x, x_conditioned, delta, router, expert_outputs)

        result = (base + delta).to(previous_dtype)
        return result


class CLMoEMOELinearA(nn.Module):
    def __init__(self, in_features, out_features, expert_num, rank_splits=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.expert_num = expert_num
        self.experts = nn.ModuleList([])

        if expert_num <= 0:
            raise ValueError("expert_num must be > 0")
        if rank_splits is None:
            base = out_features // expert_num
            rem = out_features % expert_num
            rank_splits = [base + (1 if i < rem else 0) for i in range(expert_num)]
        if len(rank_splits) != expert_num or sum(rank_splits) != out_features:
            raise ValueError("rank_splits must match expert_num and sum to out_features")
        if any(r <= 0 for r in rank_splits):
            raise ValueError("every expert rank split must be > 0")
        self.rank_splits = rank_splits

        for split_rank in rank_splits:
            self.experts.append(CLMoEMOEExpert(self.in_features, split_rank))

    def forward(self, x):
        return [expert(x) for expert in self.experts]


class CLMoEMOELinearB(nn.Module):
    def __init__(self, in_features, out_features, expert_num, rank_splits=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.expert_num = expert_num
        self.experts = nn.ModuleList([])

        if expert_num <= 0:
            raise ValueError("expert_num must be > 0")
        if rank_splits is None:
            base = in_features // expert_num
            rem = in_features % expert_num
            rank_splits = [base + (1 if i < rem else 0) for i in range(expert_num)]
        if len(rank_splits) != expert_num or sum(rank_splits) != in_features:
            raise ValueError("rank_splits must match expert_num and sum to in_features")
        if any(r <= 0 for r in rank_splits):
            raise ValueError("every expert rank split must be > 0")
        self.rank_splits = rank_splits

        for split_rank in rank_splits:
            self.experts.append(CLMoEMOEExpert(split_rank, self.out_features))

    def forward(self, x_list):
        return [self.experts[i](x_list[i]) for i in range(self.expert_num)]


class CLMoEMOEExpert(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mlp = nn.Linear(in_features, out_features, bias=False)
        self.weight = self.mlp.weight

    def forward(self, x):
        # Keep expert input dtype aligned with expert weight dtype to avoid
        # Half/Float mismatch during mixed precision inference/training.
        x_in = x.to(dtype=self.mlp.weight.dtype)
        out = self.mlp(x_in)
        return out
