"""Offline GPU inference process. Its only inputs are text and RGB snapshots."""

import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def serve(path):
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    print(
        json.dumps(
            {"ready": True, "model": os.path.basename(path), "gpu": torch.cuda.get_device_name(0)}
        ),
        flush=True,
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            images = []
            for filename in request["images"]:
                with Image.open(filename) as img:
                    images.append(img.convert("RGB").resize((512, 384), Image.Resampling.LANCZOS))
            content = [{"type": "image"} for _ in images]
            content.append({"type": "text", "text": request["prompt"]})
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=[prompt], images=images, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=request["limit"])
            response = processor.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            print(json.dumps({"response": response}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


if __name__ == "__main__":
    serve(sys.argv[1])
