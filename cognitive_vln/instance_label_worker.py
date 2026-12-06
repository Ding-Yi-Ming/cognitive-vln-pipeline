"""Offline multi-image Qwen generation, separate from navigation letter scoring."""
from pathlib import Path
from time import perf_counter
import json

from .io import file_digest


def decode_final_answer(processor, generated, thinking):
    """Read only the answer after the reasoning terminator when present."""
    if not thinking:
        return processor.decode(generated, skip_special_tokens=True).strip()
    close = processor.tokenizer.convert_tokens_to_ids("</think>")
    if close is not None and close != processor.tokenizer.unk_token_id and close in generated:
        final_ids = generated[len(generated)-generated[::-1].index(close):]
        return processor.decode(final_ids, skip_special_tokens=True).strip()
    # Some snapshots emit a direct JSON answer despite the thinking flag.
    # Only accept a complete standalone object, never a partial reasoning trace.
    raw = processor.decode(generated, skip_special_tokens=False)
    if "<think>" in raw or "</think>" in raw:
        return ""
    text = processor.decode(generated, skip_special_tokens=True).strip()
    try:
        return text if isinstance(json.loads(text), dict) else ""
    except (ValueError, TypeError):
        return ""


class InstanceLabelWorker:
    def __init__(self, model_path):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        path = Path(model_path).resolve()
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"Missing local label model {path}; download it first")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for offline instance labeling")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, device_map={"": "cuda:0"}
        ).eval()
        self.meta = {"model": path.name, "model_path": str(path), "dtype": "bfloat16",
                     "config_sha256": file_digest(path / "config.json"),
                     "weights": {p.name: file_digest(p) for p in sorted(path.glob("*.safetensors"))},
                     "transformers": transformers.__version__, "torch": torch.__version__,
                     "device": torch.cuda.get_device_name(), "mode": "instance-label"}
        if not self.meta["weights"]:
            raise ValueError("expected local safetensors weights")

    def infer(self, request):
        torch = self.torch
        start = perf_counter()
        images = request["images"]
        if not isinstance(images, list) or not images:
            raise ValueError("instance annotation requires visual evidence")
        content = [{"type": "image", "image": str(Path(p).resolve())} for p in images]
        content.append({"type": "text", "text": request["prompt"]})
        messages = [{"role": "user", "content": content}]
        thinking = request.get("enable_thinking", False)
        if type(thinking) is not bool:
            raise ValueError("enable_thinking must be boolean")
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=thinking, return_dict=True, return_tensors="pt").to(self.model.device)
        if "pixel_values" not in inputs:
            raise ValueError("missing visual tensors")
        n = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            result = self.model.generate(**inputs, do_sample=False,
                                         max_new_tokens=request["max_new_tokens"])
        generated = result[0, n:].tolist()
        text = decode_final_answer(self.processor, generated, thinking)
        response = {"text": text, "input_tokens": int(n), "output_tokens": len(generated),
                    "thinking_enabled": thinking, "reached_token_cap": len(generated) >= request["max_new_tokens"]}
        return {**response, "seconds": perf_counter()-start}
