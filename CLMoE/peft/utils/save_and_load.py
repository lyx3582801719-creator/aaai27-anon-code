# coding=utf-8
# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from .config import PeftType, PromptLearningConfig


CLMOE_EXTRA_STATE_KEYWORDS = (
    "lora_id_mlp",
    "lora_id_norm",
    "lora_id_to_router",
    "lora_id_to_specific_router",
    "lora_id_to_group_router",
    "lora_specific_expert_keys",
)


def _is_clmoe_extra_state_key(key: str) -> bool:
    return any(keyword in key for keyword in CLMOE_EXTRA_STATE_KEYWORDS)


def _clmoe_load_key(key, adapter_name):
    """Accept full MoE names and recover names written by the old saver."""
    suffixes = {
        "lora_A": "_moe",
        "lora_B": "_moe",
        "lora_router": "_moe",
        "lora_specific_router": "_specific",
        "lora_group_router": "_group",
    }
    legacy = {name + suffix: (name, suffix) for name, suffix in suffixes.items()}
    parts = key.split(".")
    for i, part in enumerate(parts):
        if part in legacy:
            name, suffix = legacy[part]
            tail = parts[i + 1:]
            if tail and tail[0] == adapter_name:
                tail = tail[1:]
            return ".".join(parts[:i] + [name, adapter_name + suffix] + tail)
        if part in suffixes and i + 1 < len(parts):
            suffix = suffixes[part]
            if parts[i + 1].endswith(suffix):
                parts[i + 1] = adapter_name + suffix
                return ".".join(parts)
    return key


def _validate_clmoe_state(model, state_dict, adapter_name):
    """Do not silently continue with missing experts, routers, or ID weights."""
    live = model.state_dict(keep_vars=True)
    unexpected = [key for key in state_dict if "lora_" in key and key not in live]
    if unexpected:
        raise ValueError(f"Unrecognized SSAG-MoE checkpoint keys: {unexpected[:8]}")
    covered = {id(live[key]) for key in state_dict if key in live}
    missing = []
    for key, value in live.items():
        active_expert_or_router = any(
            f"{name}.{adapter_name}{suffix}." in key
            for name, suffix in (
                ("lora_A", "_moe"), ("lora_B", "_moe"),
                ("lora_router", "_moe"), ("lora_specific_router", "_specific"),
            )
        )
        essential_id = any(name in key for name in (
            "lora_id_mlp", "lora_id_norm", "lora_specific_expert_keys",
        ))
        if (active_expert_or_router or essential_id) and id(value) not in covered:
            missing.append(key)
    if missing:
        raise ValueError(f"Incomplete SSAG-MoE checkpoint; missing weights: {missing[:8]}")


def get_peft_model_state_dict(model, state_dict=None, adapter_name="default"):
    """
    Get the state dict of the Peft model.

    Args:
        model ([`PeftModel`]): The Peft model. When using torch.nn.DistributedDataParallel, DeepSpeed or FSDP,
        the model should be the underlying model/unwrapped model (i.e. model.module).
        state_dict (`dict`, *optional*, defaults to `None`):
            The state dict of the model. If not provided, the state dict of the model
        will be used.
    """
    config = model.peft_config[adapter_name]
    if state_dict is None:
        state_dict = model.state_dict()
    if config.peft_type in (PeftType.LORA, PeftType.ADALORA, PeftType.MOE_LORA_CLMoE):
        # to_return = lora_state_dict(model, bias=model.peft_config.bias)
        # adapted from `https://github.com/microsoft/LoRA/blob/main/loralib/utils.py`
        # to be used directly with the state dict which is necessary when using DeepSpeed or FSDP
        bias = config.bias
        if bias == "none":
            to_return = {k: state_dict[k] for k in state_dict if "lora_" in k}
        elif bias == "all":
            to_return = {k: state_dict[k] for k in state_dict if "lora_" in k or "bias" in k}
        elif bias == "lora_only":
            to_return = {}
            for k in state_dict:
                if "lora_" in k:
                    to_return[k] = state_dict[k]
                    bias_name = k.split("lora_")[0] + "bias"
                    if bias_name in state_dict:
                        to_return[bias_name] = state_dict[bias_name]
        else:
            raise NotImplementedError
        to_return = {
            k: v
            for k, v in to_return.items()
            if (("lora_" in k and adapter_name in k) or ("bias" in k) or _is_clmoe_extra_state_key(k))
        }
        if config.peft_type == PeftType.ADALORA:
            rank_pattern = config.rank_pattern
            if rank_pattern is not None:
                rank_pattern = {k.replace(f".{adapter_name}", ""): v for k, v in rank_pattern.items()}
                config.rank_pattern = rank_pattern
                to_return = model.resize_state_dict_by_rank_pattern(rank_pattern, to_return, adapter_name)

    elif config.peft_type == PeftType.ADAPTION_PROMPT:
        to_return = {k: state_dict[k] for k in state_dict if k.split(".")[-1].startswith("adaption_")}
    elif isinstance(config, PromptLearningConfig):
        to_return = {}
        if config.inference_mode:
            prompt_embeddings = model.prompt_encoder[adapter_name].embedding.weight
        else:
            prompt_embeddings = model.get_prompt_embedding_to_save(adapter_name)
        to_return["prompt_embeddings"] = prompt_embeddings
    elif config.peft_type == PeftType.IA3:
        to_return = {k: state_dict[k] for k in state_dict if "ia3_" in k}
    else:
        raise NotImplementedError
    if model.modules_to_save is not None:
        for key, value in state_dict.items():
            if any(f"{module_name}.modules_to_save.{adapter_name}" in key for module_name in model.modules_to_save):
                to_return[key.replace("modules_to_save.", "")] = value

    if config.peft_type != PeftType.MOE_LORA_CLMoE:
        to_return = {k.replace(f".{adapter_name}", ""): v for k, v in to_return.items()}
    return to_return


def set_peft_model_state_dict(model, peft_model_state_dict, adapter_name="default"):
    """
    Set the state dict of the Peft model.

    Args:
        model ([`PeftModel`]): The Peft model.
        peft_model_state_dict (`dict`): The state dict of the Peft model.
    """
    config = model.peft_config[adapter_name]
    state_dict = {}
    if model.modules_to_save is not None:
        for key, value in peft_model_state_dict.items():
            if any(module_name in key for module_name in model.modules_to_save):
                for module_name in model.modules_to_save:
                    if module_name in key:
                        key = key.replace(module_name, f"{module_name}.modules_to_save.{adapter_name}")
                        break
            state_dict[key] = value
    else:
        state_dict = peft_model_state_dict

    if config.peft_type in (PeftType.LORA, PeftType.ADALORA, PeftType.IA3, PeftType.MOE_LORA_CLMoE):
        peft_model_state_dict = {}
        parameter_prefix = "ia3_" if config.peft_type == PeftType.IA3 else "lora_"
        for k, v in state_dict.items():
            if config.peft_type == PeftType.MOE_LORA_CLMoE:
                key = _clmoe_load_key(k, adapter_name)
                if key in peft_model_state_dict:
                    raise ValueError(f"Duplicate SSAG-MoE checkpoint key: {key}")
                peft_model_state_dict[key] = v
            elif _is_clmoe_extra_state_key(k):
                peft_model_state_dict[k] = v
            elif parameter_prefix in k:
                suffix = k.split(parameter_prefix)[1]
                if "." in suffix:
                    suffix_to_replace = ".".join(suffix.split(".")[1:])
                    k = k.replace(suffix_to_replace, f"{adapter_name}.{suffix_to_replace}")
                else:
                    k = f"{k}.{adapter_name}"
                peft_model_state_dict[k] = v
            else:
                peft_model_state_dict[k] = v
        if config.peft_type == PeftType.ADALORA:
            rank_pattern = config.rank_pattern
            if rank_pattern is not None:
                model.resize_modules_by_rank_pattern(rank_pattern, adapter_name)
    elif isinstance(config, PromptLearningConfig) or config.peft_type == PeftType.ADAPTION_PROMPT:
        peft_model_state_dict = state_dict
    else:
        raise NotImplementedError

    if config.peft_type == PeftType.MOE_LORA_CLMoE:
        _validate_clmoe_state(model, peft_model_state_dict, adapter_name)
    load_result = model.load_state_dict(peft_model_state_dict, strict=False)
    if isinstance(config, PromptLearningConfig):
        model.prompt_encoder[adapter_name].embedding.load_state_dict(
            {"weight": peft_model_state_dict["prompt_embeddings"]}, strict=True
        )
    return load_result
