#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


import os, sys
import warnings
import shutil

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from llava.model import *
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

sys.path.append('~/CLMoE/')


def _is_llava_checkpoint(model_path, model_name):
    if 'llava' in str(model_name).lower():
        return True
    try:
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        model_type = str(getattr(cfg, "model_type", "")).lower()
        if model_type == "llava":
            return True
        if hasattr(cfg, "mm_vision_tower") or hasattr(cfg, "mm_projector_type"):
            return True
    except Exception:
        pass
    return False


def _has_peft_adapter(model_path):
    adapter_cfg = os.path.join(model_path, "adapter_config.json")
    adapter_bin = os.path.join(model_path, "adapter_model.bin")
    adapter_safe = os.path.join(model_path, "adapter_model.safetensors")
    return os.path.exists(adapter_cfg) or os.path.exists(adapter_bin) or os.path.exists(adapter_safe)


def _has_mm_projector_only(model_path):
    return os.path.exists(os.path.join(model_path, "mm_projector.bin"))

def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", device="cuda", **kwargs):
    kwargs = {"device_map": device_map, **kwargs}
    eval_dtype = torch.float32 if os.environ.get("CLMOE_EVAL_FP32", "0") == "1" else torch.float16

    if device != "cuda":
        kwargs['device_map'] = {"": device}
    elif os.environ.get("CLMOE_EVAL_FP32", "0") == "1" and not (load_8bit or load_4bit):
        kwargs['device_map'] = {"": device}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = eval_dtype

    is_llava = _is_llava_checkpoint(model_path, model_name)

    if is_llava:
        # Load LLaVA model
        has_adapter = _has_peft_adapter(model_path)
        has_mm_projector = _has_mm_projector_only(model_path)

        if has_adapter and model_base is None:
            warnings.warn('Adapter checkpoint detected but no `model_base` is provided. If you are loading a LoRA/PEFT model, please provide `model_base`.')
        if has_adapter and model_base is not None:
            lora_cfg_pretrained = AutoConfig.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            print('Loading LLaVA from base model...')
            model = LlavaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **kwargs)
            token_num, tokem_dim = model.lm_head.out_features, model.lm_head.in_features
            current_vocab_size = model.lm_head.weight.shape[0]
            if current_vocab_size != token_num:
                # Preserve pretrained weights, only initialize new token slots
                if current_vocab_size < token_num:
                    old_lm_head_weight = model.lm_head.weight.data
                    old_embed_weight = model.model.embed_tokens.weight.data
                    # lm_head: keep old weights, fill new slots with mean of old weights
                    new_lm_head = torch.zeros(token_num, tokem_dim, device=model.device, dtype=model.dtype)
                    new_lm_head[:current_vocab_size] = old_lm_head_weight
                    new_lm_head[current_vocab_size:] = old_lm_head_weight.mean(dim=0, keepdim=True)
                    model.lm_head.weight = torch.nn.Parameter(new_lm_head)
                    # embed_tokens: same treatment
                    new_embed = torch.zeros(token_num, tokem_dim, device=model.device, dtype=model.dtype)
                    new_embed[:current_vocab_size] = old_embed_weight
                    new_embed[current_vocab_size:] = old_embed_weight.mean(dim=0, keepdim=True)
                    model.model.embed_tokens.weight = torch.nn.Parameter(new_embed)
                else:
                    # Truncate (should rarely happen)
                    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight[:token_num])
                    model.model.embed_tokens.weight = torch.nn.Parameter(model.model.embed_tokens.weight[:token_num])

            print('Loading additional LLaVA weights...')
            non_lora_trainables_bin = os.path.join(model_path, 'non_lora_trainables.bin')
            if os.path.exists(non_lora_trainables_bin):
                non_lora_trainables = torch.load(non_lora_trainables_bin, map_location='cpu')
            elif model_base and os.path.exists(os.path.join(model_base, 'non_lora_trainables.bin')):
                non_lora_trainables = torch.load(os.path.join(model_base, 'non_lora_trainables.bin'), map_location='cpu')
            elif os.path.isdir(model_path):
                # Local PEFT checkpoint without non_lora_trainables.bin â€?                # all trainable weights reside in the adapter. Skip safely.
                print('  (non_lora_trainables.bin not found â€?assuming all trainable weights are in the adapter)')
                non_lora_trainables = {}
            else:
                # this is probably from HF Hub
                from huggingface_hub import hf_hub_download
                def load_from_hf(repo_id, filename, subfolder=None):
                    cache_file = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        subfolder=subfolder)
                    return torch.load(cache_file, map_location='cpu')
                non_lora_trainables = load_from_hf(model_path, 'non_lora_trainables.bin')
            non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}
            if any(k.startswith('model.model.') for k in non_lora_trainables):
                non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
            # Filter out lm_head and embed_tokens from non_lora_trainables,
            # because they may contain corrupted weights saved during fine-tuning.
            # These weights should always come from the pretrained base model
            # and be properly resized by resize_token_embeddings later.
            non_lora_trainables = {
                k: v for k, v in non_lora_trainables.items()
                if 'lm_head' not in k and 'embed_tokens' not in k
            }
            model.load_state_dict(non_lora_trainables, strict=False)

            from CLMoE.peft import PeftModel
            print('Loading LoRA weights...')
            model = PeftModel.from_pretrained(model, model_path)
            active_cfg = getattr(model, "active_peft_config", None)
            peft_type_name = str(getattr(active_cfg, "peft_type", ""))
            if "MOE_LORA_CLMoE" in peft_type_name:
                print("Detected CLMoE dynamic MoE adapter, keeping adapter unmerged for inference.")
            else:
                print('Merging LoRA weights...')
                model = model.merge_and_unload()
            print('Model is loaded...')
        elif model_base is not None and has_mm_projector:
            # mm projector only checkpoint
            print('Loading LLaVA from base model...')
            if 'mpt' in model_name.lower():
                if not os.path.isfile(os.path.join(model_path, 'configuration_mpt.py')):
                    shutil.copyfile(os.path.join(model_base, 'configuration_mpt.py'), os.path.join(model_path, 'configuration_mpt.py'))
                tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=True)
                cfg_pretrained = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
                model = LlavaMPTForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                cfg_pretrained = AutoConfig.from_pretrained(model_path)
                model = LlavaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)

            mm_projector_weights = torch.load(os.path.join(model_path, 'mm_projector.bin'), map_location='cpu')
            mm_projector_weights = {k: v.to(eval_dtype) for k, v in mm_projector_weights.items()}
            model.load_state_dict(mm_projector_weights, strict=False)
        elif model_base is not None:
            # Full LLaVA checkpoint directory without adapter/mm_projector-only layout.
            if 'mpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = LlavaMPTForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                model = LlavaLlamaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
        else:
            if 'mpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = LlavaMPTForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                model = LlavaLlamaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
    else:
        # Load language model
        if model_base is not None:
            # PEFT model
            from CLMoE.peft import PeftModel
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, **kwargs)
            print(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            print(f"Merging weights")
            model = model.merge_and_unload()
            print(f'Convert to {eval_dtype}...')
            model.to(eval_dtype)
        else:
            use_fast = False
            if 'mpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, trust_remote_code=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    image_processor = None

    if is_llava:
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(device=device, dtype=eval_dtype)
        image_processor = vision_tower.image_processor

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len
