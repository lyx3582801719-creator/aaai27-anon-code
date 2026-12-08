import argparse
import json
import math
import os

import shortuuid
import torch
from PIL import Image
from tqdm import tqdm

from llava.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

try:
    from CLMoE.peft.tuners.clitmoelora import CLMoEMOELoraLinear
except Exception:
    CLMoEMOELoraLinear = None


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def eval_model(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, args.model_base, model_name
    )
    vision_tower = model.get_vision_tower() if hasattr(model, "get_vision_tower") else None
    if vision_tower is not None:
        vision_param = next(vision_tower.parameters(), None)
        image_device = vision_param.device if vision_param is not None else torch.device("cuda")
        image_dtype = vision_param.dtype if vision_param is not None else torch.float16
    else:
        image_device = torch.device("cuda")
        image_dtype = torch.float16

    # Debug switch: fully disable CLMoE adapter branches during eval and
    # fall back to base model forward only.
    if args.disable_clmoe_adapter and CLMoEMOELoraLinear is not None:
        disabled = 0
        for module in model.modules():
            if isinstance(module, CLMoEMOELoraLinear):
                module.disable_adapters = True
                disabled += 1
        print(f"[CLMoE] disable_clmoe_adapter=True, disabled modules: {disabled}")

    if CLMoEMOELoraLinear is not None:
        if args.require_task and not args.task:
            raise ValueError("CLMoE eval requires --task to use task-specific router mapping.")
        CLMoEMOELoraLinear.configure_task_context(
            task_name=args.task if args.task else None,
            bank_path=args.id_bank_path,
            sep_margin=args.id_sep_margin,
            intra_weight=args.id_intra_weight,
            sep_weight=args.id_sep_weight,
            ema_beta=args.id_ema_beta,
        )
        CLMoEMOELoraLinear._USE_STORED_ROUTER_IN_EVAL = bool(args.use_stored_task_router)
        CLMoEMOELoraLinear._EVAL_ID_SIM_ROUTER = bool(args.use_id_sim_router)
        CLMoEMOELoraLinear._EVAL_AUTO_TASK_ROUTER = bool(args.auto_task_router)
        CLMoEMOELoraLinear._EVAL_SELECTED_TASK_NAME = None
        CLMoEMOELoraLinear._EVAL_SHARED_GROUP_WEIGHT = float(args.eval_shared_group_weight)
        CLMoEMOELoraLinear._EVAL_SPECIFIC_GROUP_WEIGHT = float(args.eval_specific_group_weight)
        print(
            "[CLMoE] eval routing: "
            f"auto_task_router={CLMoEMOELoraLinear._EVAL_AUTO_TASK_ROUTER}, "
            f"id_sim_router={CLMoEMOELoraLinear._EVAL_ID_SIM_ROUTER}, "
            f"use_stored_task_router={CLMoEMOELoraLinear._USE_STORED_ROUTER_IN_EVAL}, "
            "shared=all, "
            f"group=({CLMoEMOELoraLinear._EVAL_SHARED_GROUP_WEIGHT}, "
            f"{CLMoEMOELoraLinear._EVAL_SPECIFIC_GROUP_WEIGHT})"
        )
        if args.strict_task_router and args.task:
            task_bank = CLMoEMOELoraLinear._TASK_SPECIFIC_ROUTER_BANK.get(args.task, {})
            if not isinstance(task_bank, dict) or len(task_bank) == 0:
                router_path = getattr(CLMoEMOELoraLinear, "_TASK_ROUTER_BANK_PATH", None)
                raise ValueError(
                    f"No saved specific-router mapping for task '{args.task}'. Expected: {router_path}"
                )

    with open(os.path.expanduser(args.question_file), "r") as f:
        questions = json.load(f)
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    for line in tqdm(questions):
        idx = line["question_id"]
        image_file = line["image"]
        qs = line["text"]
        cur_prompt = qs

        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).cuda()

        image = Image.open(os.path.join(args.image_folder, image_file))
        image_tensor = image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

        with torch.inference_mode():
            if CLMoEMOELoraLinear is not None:
                CLMoEMOELoraLinear.reset_aux_loss()
            do_sample = bool(args.temperature and args.temperature > 0)
            generate_kwargs = {
                "input_ids": input_ids,
                "images": image_tensor.unsqueeze(0).to(device=image_device, dtype=image_dtype),
                "do_sample": do_sample,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "num_beams": args.num_beams,
                "max_new_tokens": args.max_new_tokens,
                "use_cache": True,
            }
            if args.use_stop_criteria:
                generate_kwargs["stopping_criteria"] = [stopping_criteria]
            if args.min_new_tokens and args.min_new_tokens > 0:
                generate_kwargs["min_new_tokens"] = args.min_new_tokens
            output_ids = model.generate(**generate_kwargs)

        input_token_len = input_ids.shape[1]
        raw_outputs = tokenizer.batch_decode(
            output_ids[:, input_token_len:], skip_special_tokens=False
        )[0]
        decoded_outputs = tokenizer.batch_decode(
            output_ids[:, input_token_len:], skip_special_tokens=True
        )[0]
        gen_ids = output_ids[:, input_token_len:]
        gen_id_list = gen_ids[0].tolist() if gen_ids.numel() > 0 else []
        unk_id = tokenizer.unk_token_id
        unk_count = 0
        if unk_id is not None and len(gen_id_list) > 0:
            unk_count = sum(1 for t in gen_id_list if int(t) == int(unk_id))
        gen_len = len(gen_id_list)
        unk_ratio = (float(unk_count) / float(gen_len)) if gen_len > 0 else 0.0
        outputs = decoded_outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[: -len(stop_str)]
        outputs = outputs.strip()
        if outputs == "" and args.debug_empty_fallback:
            outputs = decoded_outputs.strip() if decoded_outputs.strip() else raw_outputs.strip()

        metadata = {"raw_text": raw_outputs} if args.save_raw_text else {}
        if args.save_token_debug:
            metadata.update(
                {
                    "gen_token_ids": gen_id_list,
                    "gen_token_count": gen_len,
                    "unk_token_id": unk_id,
                    "unk_count": int(unk_count),
                    "unk_ratio": float(unk_ratio),
                }
            )

        ans_id = shortuuid.uuid()
        ans_file.write(
            json.dumps(
                {
                    "question_id": idx,
                    "prompt": cur_prompt,
                    "text": outputs,
                    "answer_id": ans_id,
                    "model_id": model_name,
                    "metadata": metadata,
                }
            )
            + "\n"
        )
        ans_file.flush()
    ans_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--min_new_tokens", type=int, default=0)
    parser.add_argument("--use-stop-criteria", dest="use_stop_criteria", action="store_true")
    parser.add_argument("--no-use-stop-criteria", dest="use_stop_criteria", action="store_false")
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--require-task", dest="require_task", action="store_true")
    parser.add_argument("--no-require-task", dest="require_task", action="store_false")
    parser.add_argument("--strict-task-router", dest="strict_task_router", action="store_true")
    parser.add_argument("--no-strict-task-router", dest="strict_task_router", action="store_false")
    parser.add_argument("--use-id-sim-router", dest="use_id_sim_router", action="store_true")
    parser.add_argument("--no-use-id-sim-router", dest="use_id_sim_router", action="store_false")
    parser.add_argument("--auto-task-router", dest="auto_task_router", action="store_true")
    parser.add_argument("--no-auto-task-router", dest="auto_task_router", action="store_false")
    parser.add_argument("--use-stored-task-router", dest="use_stored_task_router", action="store_true")
    parser.add_argument("--no-use-stored-task-router", dest="use_stored_task_router", action="store_false")
    parser.add_argument("--eval-shared-group-weight", type=float, default=0.5)
    parser.add_argument("--eval-specific-group-weight", type=float, default=0.5)
    parser.add_argument("--id_bank_path", type=str, default="./checkpoints/CL4VQA/task_id_bank.pt")
    parser.add_argument("--id_sep_margin", type=float, default=0.0)
    parser.add_argument("--id_intra_weight", type=float, default=0.0)
    parser.add_argument("--id_sep_weight", type=float, default=0.0)
    parser.add_argument("--id_ema_beta", type=float, default=0.99)
    parser.add_argument("--debug-empty-fallback", dest="debug_empty_fallback", action="store_true")
    parser.add_argument("--save-raw-text", dest="save_raw_text", action="store_true")
    parser.add_argument("--save-token-debug", dest="save_token_debug", action="store_true")
    parser.add_argument("--disable-clmoe-adapter", dest="disable_clmoe_adapter", action="store_true")

    parser.set_defaults(
        require_task=True,
        strict_task_router=False,
        use_id_sim_router=True,
        auto_task_router=True,
        use_stored_task_router=True,
        use_stop_criteria=False,
    )
    args = parser.parse_args()
    eval_model(args)
