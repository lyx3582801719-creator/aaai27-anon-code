import os
import inspect
import signal
import time
import torch
import torch.distributed as dist

from torch.utils.data import Sampler

from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    has_length,
    ALL_LAYERNORM_LAYERS,
    ShardedDDPOption,
    logger,
)
from typing import List, Optional
from CLMoE.peft.tuners.ssag_moe_lora import CLMoEMOELoraLinear


class _CLMoETrainingStepTimeout(Exception):
    pass


def _clmoe_timeout_handler(signum, frame):
    raise _CLMoETrainingStepTimeout()


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(name, 'no ignore status')
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return


def split_to_even_chunks(indices, lengths, num_chunks):
    """
    Split a list of indices into `chunks` chunks of roughly equal lengths.
    """

    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks

    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]
    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")

    return chunks


def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    assert all(l != 0 for l in lengths), "Should not have zero length."
    if all(l > 0 for l in lengths) or all(l < 0 for l in lengths):
        # all samples are in the same modality
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)
    mm_indices, mm_lengths = zip(*[(i, l) for i, l in enumerate(lengths) if l > 0])
    lang_indices, lang_lengths = zip(*[(i, -l) for i, l in enumerate(lengths) if l < 0])

    mm_shuffle = [mm_indices[i] for i in get_length_grouped_indices(mm_lengths, batch_size, world_size, generator=None)]
    lang_shuffle = [lang_indices[i] for i in get_length_grouped_indices(lang_lengths, batch_size, world_size, generator=None)]
    megabatch_size = world_size * batch_size
    mm_megabatches = [mm_shuffle[i : i + megabatch_size] for i in range(0, len(mm_shuffle), megabatch_size)]
    lang_megabatches = [lang_shuffle[i : i + megabatch_size] for i in range(0, len(lang_shuffle), megabatch_size)]

    last_mm = mm_megabatches[-1]
    last_lang = lang_megabatches[-1]
    additional_batch = last_mm + last_lang
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]

    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))

    return [i for megabatch in megabatches for i in megabatch]


def get_length_grouped_indices(lengths, batch_size, world_size, generator=None, merge=True):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [indices[i : i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]
    megabatches = [split_to_even_chunks(megabatch, lengths, world_size) for megabatch in megabatches]

    return [i for megabatch in megabatches for batch in megabatch for i in batch]


class LengthGroupedSampler(Sampler):
    r"""
    Sampler that samples indices in a way that groups together features of the dataset of roughly the same length while
    keeping a bit of randomness.
    """

    def __init__(
        self,
        batch_size: int,
        world_size: int,
        lengths: Optional[List[int]] = None,
        generator=None,
        group_by_modality: bool = False,
    ):
        if lengths is None:
            raise ValueError("Lengths must be provided.")

        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        self.generator = generator
        self.group_by_modality = group_by_modality

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            indices = get_modality_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        else:
            indices = get_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        return iter(indices)


class LLaVATrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._clmoe_skipped_timeout_steps = 0
        self._clmoe_timeout_seconds = float(os.environ.get("CLMOE_STEP_TIMEOUT_SECONDS", "120"))
        self._clmoe_timeout_enabled = os.environ.get("CLMOE_SKIP_TIMEOUT_BATCH", "1") == "1"
        self._clmoe_sync_timeout_skip = os.environ.get("CLMOE_SYNC_TIMEOUT_SKIP", "0") == "1"
        self._clmoe_aux_log_every = int(os.environ.get("CLMOE_AUX_LOG_EVERY", "20"))
        self._configure_clmoe_checkpointing()

    def _configure_clmoe_checkpointing(self):
        if not getattr(self.args, "gradient_checkpointing", False):
            return
        enable = getattr(self.model, "gradient_checkpointing_enable", None)
        if enable is None or "gradient_checkpointing_kwargs" not in inspect.signature(enable).parameters:
            # Older Transformers cannot request non-reentrant checkpointing.
            # Preserve correct gradients instead of silently running the broken path.
            self.args.gradient_checkpointing = False
            disable = getattr(self.model, "gradient_checkpointing_disable", None)
            if disable is not None:
                disable()
            logger.warning(
                "SSAG-MoE: this model API cannot configure non-reentrant checkpointing; "
                "gradient checkpointing has been disabled. GPU memory use will increase."
            )
            return
        self.args.gradient_checkpointing_kwargs = {"use_reentrant": False}

        def enable_non_reentrant(gradient_checkpointing_kwargs=None):
            options = dict(gradient_checkpointing_kwargs or {})
            options["use_reentrant"] = False
            return enable(gradient_checkpointing_kwargs=options)

        self.model.gradient_checkpointing_enable = enable_non_reentrant

    def _sync_timeout_skip(self, local_timeout: bool) -> bool:
        if not self._clmoe_sync_timeout_skip:
            return local_timeout
        if not dist.is_available() or not dist.is_initialized():
            return local_timeout
        try:
            flag = torch.tensor(
                1 if local_timeout else 0,
                device=self.args.device,
                dtype=torch.int32,
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            return bool(flag.item())
        except Exception as exc:
            rank = getattr(self.args, "local_rank", -1)
            if rank in (-1, 0):
                print(
                    "[CLMOE_SKIP_TIMEOUT_SYNC_FALLBACK] "
                    f"rank={rank} "
                    f"reason={type(exc).__name__}: {exc}",
                    flush=True,
            )
            return local_timeout

    def _zero_clmoe_timeout_grads(self, model):
        if self.optimizer is not None:
            try:
                self.optimizer.zero_grad(set_to_none=True)
            except TypeError:
                self.optimizer.zero_grad()
        try:
            model.zero_grad(set_to_none=True)
        except TypeError:
            model.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _log_clmoe_timeout(self, sample_indices, raw_lengths, image_files):
        rank = getattr(self.args, "local_rank", -1)
        samples = sample_indices.detach().cpu().tolist() if isinstance(sample_indices, torch.Tensor) else sample_indices
        lengths = raw_lengths.detach().cpu().tolist() if isinstance(raw_lengths, torch.Tensor) else raw_lengths
        print(
            "[CLMOE_SKIP_TIMEOUT] "
            f"rank={rank} "
            f"global_step={self.state.global_step} "
            f"timeout_seconds={self._clmoe_timeout_seconds:.1f} "
            f"skipped_steps={self._clmoe_skipped_timeout_steps + 1} "
            f"samples={samples} "
            f"raw_lengths={lengths} "
            f"image_files={image_files}",
            flush=True,
        )

    def _backward_clmoe_loss(self, loss):
        if getattr(self, "use_apex", False):
            from apex import amp
            with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                scaled_loss.backward()
        elif getattr(self, "do_grad_scaling", False):
            self.scaler.scale(loss).backward()
        elif hasattr(self, "accelerator"):
            self.accelerator.backward(loss)
        elif getattr(self, "deepspeed", None) is not None:
            self.deepspeed.backward(loss)
        else:
            loss.backward()

    def _synced_timeout_training_step(self, model, inputs, sample_indices, raw_lengths, image_files, timeout_enabled):
        model.train()
        inputs = self._prepare_inputs(inputs)

        old_handler = None
        if timeout_enabled:
            old_handler = signal.getsignal(signal.SIGALRM)
            signal.signal(signal.SIGALRM, _clmoe_timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, self._clmoe_timeout_seconds)

        loss = None
        local_timeout = False
        try:
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
        except _CLMoETrainingStepTimeout:
            local_timeout = True
        finally:
            if timeout_enabled:
                signal.setitimer(signal.ITIMER_REAL, 0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)

        if local_timeout:
            self._log_clmoe_timeout(sample_indices, raw_lengths, image_files)

        should_skip = self._sync_timeout_skip(local_timeout)
        if should_skip:
            self._clmoe_skipped_timeout_steps += 1
            self._zero_clmoe_timeout_grads(model)
            rank = getattr(self.args, "local_rank", -1)
            if rank in (-1, 0):
                print(
                    "[CLMOE_SKIP_TIMEOUT_SYNCED] "
                    f"global_step={self.state.global_step} "
                    f"skipped_steps={self._clmoe_skipped_timeout_steps}",
                    flush=True,
                )
            return torch.tensor(0.0, device=self.args.device)

        if loss is None:
            return torch.tensor(0.0, device=self.args.device)

        if self.args.n_gpu > 1:
            loss = loss.mean()

        self._backward_clmoe_loss(loss)
        return loss.detach() / self.args.gradient_accumulation_steps

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        CLMoEMOELoraLinear.reset_aux_loss()
        # The trainer owns the single addition of L_id + L_anchor to CE.
        # PEFT wrappers using consume_aux_loss() must leave that addition here.
        previous_defer = CLMoEMOELoraLinear._DEFER_AUX_LOSS_CONSUMPTION
        CLMoEMOELoraLinear._DEFER_AUX_LOSS_CONSUMPTION = True
        try:
            outputs = model(**inputs)
        finally:
            CLMoEMOELoraLinear._DEFER_AUX_LOSS_CONSUMPTION = previous_defer
        if isinstance(outputs, dict):
            loss = outputs["loss"] if "loss" in outputs else outputs[0]
        else:
            loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]

        aux_loss = None
        if CLMoEMOELoraLinear is not None:
            attached_aux_loss = outputs.get("clmoe_aux_loss") if isinstance(outputs, dict) else getattr(outputs, "clmoe_aux_loss", None)
            if attached_aux_loss is not None:
                raise RuntimeError(
                    "The model wrapper independently attached clmoe_aux_loss. "
                    "Use the shared consume_aux_loss() API and let this trainer add it once."
                )
            aux_source = "trainer_consume"
            pre_consume_sum = getattr(CLMoEMOELoraLinear, "_AUX_LOSS_SUM", None)
            pre_consume_count = getattr(CLMoEMOELoraLinear, "_AUX_LOSS_COUNT", -1)
            pre_consume_sum_is_none = pre_consume_sum is None
            if pre_consume_sum is not None:
                try:
                    pre_consume_sum_value = float(pre_consume_sum.detach().float().mean().cpu())
                except Exception:
                    pre_consume_sum_value = None
            else:
                pre_consume_sum_value = None
            aux_loss = CLMoEMOELoraLinear.consume_aux_loss()
            should_log = (
                self._clmoe_aux_log_every > 0
                and getattr(self.state, "global_step", 0) % self._clmoe_aux_log_every == 0
                and getattr(self.args, "local_rank", -1) in (-1, 0)
            )
            if aux_loss is not None:
                aux_loss = aux_loss.to(device=loss.device, dtype=loss.dtype)
                loss = loss + aux_loss
                if should_log:
                    ce_val = float((loss.detach() - aux_loss.detach()).float().cpu())
                    aux_val = float(aux_loss.detach().float().cpu())
                    print(
                        "[CLMOE_AUX_LOSS] "
                        f"global_step={self.state.global_step} "
                        f"ce_loss={ce_val:.6f} "
                        f"aux_loss={aux_val:.6f} "
                        f"total_loss={float(loss.detach().float().cpu()):.6f} "
                        f"aux_source={aux_source} "
                        f"consumed_count={getattr(CLMoEMOELoraLinear, '_LAST_CONSUMED_AUX_COUNT', -1)} "
                        f"components={getattr(CLMoEMOELoraLinear, '_LAST_AUX_COMPONENTS', 'unknown')} "
                        f"id_head_forward_count={getattr(CLMoEMOELoraLinear, '_ID_HEAD_FORWARD_COUNT', -1)} "
                        f"id_aux_attempt_count={getattr(CLMoEMOELoraLinear, '_ID_AUX_ATTEMPT_COUNT', -1)} "
                        f"id_aux_status={getattr(CLMoEMOELoraLinear, '_LAST_ID_AUX_STATUS', 'unknown')} "
                        f"anchor_status={getattr(CLMoEMOELoraLinear, '_LAST_ANCHOR_AUX_STATUS', 'unknown')} "
                        f"shared_anchor_status={getattr(CLMoEMOELoraLinear, '_LAST_SHARED_ANCHOR_STATUS', 'unknown')} "
                        f"specific_anchor_status={getattr(CLMoEMOELoraLinear, '_LAST_SPECIFIC_ANCHOR_STATUS', 'unknown')} "
                        f"last_accumulate={getattr(CLMoEMOELoraLinear, '_LAST_AUX_ACCUMULATE_STATUS', 'unknown')} "
                        f"pre_consume_sum_is_none={pre_consume_sum_is_none} "
                        f"pre_consume_count={pre_consume_count} "
                        f"pre_consume_sum_value={pre_consume_sum_value} "
                        f"consume_status={getattr(CLMoEMOELoraLinear, '_LAST_CONSUME_STATUS', 'unknown')}",
                        flush=True,
                    )
            elif should_log:
                clmoe_modules = sum(
                    1 for module in model.modules() if isinstance(module, CLMoEMOELoraLinear)
                )
                print(
                    "[CLMOE_AUX_LOSS] "
                    f"global_step={self.state.global_step} "
                    "aux_loss=None "
                    f"aux_source={aux_source} "
                    f"clmoe_modules={clmoe_modules} "
                    f"id_head_forward_count={getattr(CLMoEMOELoraLinear, '_ID_HEAD_FORWARD_COUNT', -1)} "
                    f"id_aux_attempt_count={getattr(CLMoEMOELoraLinear, '_ID_AUX_ATTEMPT_COUNT', -1)} "
                    f"id_aux_status={getattr(CLMoEMOELoraLinear, '_LAST_ID_AUX_STATUS', 'unknown')} "
                    f"anchor_status={getattr(CLMoEMOELoraLinear, '_LAST_ANCHOR_AUX_STATUS', 'unknown')} "
                    f"shared_anchor_status={getattr(CLMoEMOELoraLinear, '_LAST_SHARED_ANCHOR_STATUS', 'unknown')} "
                    f"specific_anchor_status={getattr(CLMoEMOELoraLinear, '_LAST_SPECIFIC_ANCHOR_STATUS', 'unknown')} "
                    f"last_accumulate={getattr(CLMoEMOELoraLinear, '_LAST_AUX_ACCUMULATE_STATUS', 'unknown')} "
                    f"accumulate_count={getattr(CLMoEMOELoraLinear, '_LAST_AUX_ACCUMULATE_COUNT', -1)} "
                    f"pre_consume_sum_is_none={pre_consume_sum_is_none} "
                    f"pre_consume_count={pre_consume_count} "
                    f"pre_consume_sum_value={pre_consume_sum_value} "
                    f"consume_status={getattr(CLMoEMOELoraLinear, '_LAST_CONSUME_STATUS', 'unknown')} "
                    f"training={model.training}",
                    flush=True,
                )

        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs):
        sample_indices = inputs.pop("sample_indices", None)
        raw_lengths = inputs.pop("raw_lengths", None)
        image_files = inputs.pop("image_files", None)

        timeout_enabled = (
            self._clmoe_timeout_enabled
            and self._clmoe_timeout_seconds > 0
            and hasattr(signal, "SIGALRM")
        )

        if timeout_enabled and self._clmoe_sync_timeout_skip:
            start_time = time.time()
            loss = self._synced_timeout_training_step(
                model,
                inputs,
                sample_indices,
                raw_lengths,
                image_files,
                timeout_enabled,
            )
            elapsed = time.time() - start_time
            slow_log_seconds = float(os.environ.get("CLMOE_SLOW_STEP_LOG_SECONDS", "60"))
            if slow_log_seconds > 0 and elapsed >= slow_log_seconds:
                rank = getattr(self.args, "local_rank", -1)
                samples = sample_indices.detach().cpu().tolist() if isinstance(sample_indices, torch.Tensor) else sample_indices
                lengths = raw_lengths.detach().cpu().tolist() if isinstance(raw_lengths, torch.Tensor) else raw_lengths
                print(
                    "[CLMOE_SLOW_STEP] "
                    f"rank={rank} "
                    f"global_step={self.state.global_step} "
                    f"elapsed={elapsed:.2f}s "
                    f"samples={samples} "
                    f"raw_lengths={lengths} "
                    f"image_files={image_files}",
                    flush=True,
                )
            return loss

        old_handler = None
        if timeout_enabled:
            old_handler = signal.getsignal(signal.SIGALRM)
            signal.signal(signal.SIGALRM, _clmoe_timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, self._clmoe_timeout_seconds)

        start_time = time.time()
        try:
            loss = super().training_step(model, inputs)
        except _CLMoETrainingStepTimeout:
            rank = getattr(self.args, "local_rank", -1)
            self._log_clmoe_timeout(sample_indices, raw_lengths, image_files)
            self._clmoe_skipped_timeout_steps += 1
            self._zero_clmoe_timeout_grads(model)
            if rank in (-1, 0):
                print(
                    "[CLMOE_SKIP_TIMEOUT_SYNCED] "
                    f"global_step={self.state.global_step} "
                    f"skipped_steps={self._clmoe_skipped_timeout_steps}",
                    flush=True,
                )
            return torch.tensor(0.0, device=self.args.device)
        finally:
            if timeout_enabled:
                signal.setitimer(signal.ITIMER_REAL, 0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)

        elapsed = time.time() - start_time
        slow_log_seconds = float(os.environ.get("CLMOE_SLOW_STEP_LOG_SECONDS", "60"))
        if slow_log_seconds > 0 and elapsed >= slow_log_seconds:
            rank = getattr(self.args, "local_rank", -1)
            samples = sample_indices.detach().cpu().tolist() if isinstance(sample_indices, torch.Tensor) else sample_indices
            lengths = raw_lengths.detach().cpu().tolist() if isinstance(raw_lengths, torch.Tensor) else raw_lengths
            print(
                "[CLMOE_SLOW_STEP] "
                f"rank={rank} "
                f"global_step={self.state.global_step} "
                f"elapsed={elapsed:.2f}s "
                f"samples={samples} "
                f"raw_lengths={lengths} "
                f"image_files={image_files}",
                flush=True,
            )
        return loss

    def train(self, *args, **kwargs):
        output = super().train(*args, **kwargs)
        rank = getattr(self.args, "local_rank", -1)
        if rank in (-1, 0):
            print(
                "[CLMOE_SKIP_TIMEOUT_SUMMARY] "
                f"skipped_timeout_steps={self._clmoe_skipped_timeout_steps}",
                flush=True,
            )
        return output

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        if self.args.group_by_modality_length:
            lengths = self.train_dataset.modality_lengths
            return LengthGroupedSampler(
                self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=lengths,
                group_by_modality=True,
            )
        else:
            return super()._get_train_sampler()

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        if self.sharded_ddp == ShardedDDPOption.SIMPLE:
            return super().create_optimizer()

        opt_model = self.model

        # for name, param in opt_model.named_parameters():
        #     for k in ['lora_router.default.weight']:
        #         if str(k) in name:
        #             param.requires_grad = False

        # txt_file_path = "params.txt"
        # for name, param in opt_model.named_parameters():
        #     for k in ['loraA.0.', 'loraB.0.', 'loraA.2.', 'loraB.2.', 'lora_router.default.weight']:
        #         if str(k) in name:
        #             with open(txt_file_path, "a") as txt_file:
        #                 txt_file.write(f"{param}")
        
        # for name, p in opt_model.named_parameters():
        #     print(name, p.requires_grad)

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            if self.args.mm_projector_lr is not None:
                projector_parameters = [name for name, _ in opt_model.named_parameters() if "mm_projector" in name]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

            if self.sharded_ddp == ShardedDDPOption.SIMPLE:
                self.optimizer = OSS(
                    params=optimizer_grouped_parameters,
                    optim=optimizer_cls,
                    **optimizer_kwargs,
                )
            else:
                self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
                if optimizer_cls.__name__ == "Adam8bit":
                    import bitsandbytes

                    manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                    skipped = 0
                    for module in opt_model.modules():
                        if isinstance(module, nn.Embedding):
                            skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                            logger.info(f"skipped {module}: {skipped/2**20}M params")
                            manager.register_module_override(module, "weight", {"optim_bits": 32})
                            logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                    logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer

    def _save_checkpoint(self, model, trial, metrics=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)

            # Only save Adapter
            keys_to_match = ['mm_projector', 'vision_resampler']
            if getattr(self.args, "use_im_start_end", False):
                keys_to_match.extend(['embed_tokens', 'embed_in'])

            weight_to_save = get_mm_adapter_state_maybe_zero_3(self.model.named_parameters(), keys_to_match)

            if self.args.local_rank == 0 or self.args.local_rank == -1:
                self.model.config.save_pretrained(output_dir)
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
        else:
            super(LLaVATrainer, self)._save_checkpoint(model, trial, metrics)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            pass
        else:
            super(LLaVATrainer, self)._save(output_dir, state_dict)
