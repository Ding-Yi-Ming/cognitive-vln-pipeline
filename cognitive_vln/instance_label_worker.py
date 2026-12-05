"""Offline multi-image Qwen generation, separate from navigation letter scoring."""
from pathlib import Path
from time import perf_counter
import json

from .io import file_digest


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
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=True, return_tensors="pt").to(self.model.device)
        if "pixel_values" not in inputs:
            raise ValueError("missing visual tensors")
        with torch.inference_mode():
            result = self.model.generate(**inputs, do_sample=False, max_new_tokens=request["max_new_tokens"])
        n = inputs["input_ids"].shape[-1]
        text = self.processor.decode(result[0, n:], skip_special_tokens=True).strip()
        return {"text": text, "input_tokens": int(n), "output_tokens": int(result.shape[-1]-n),
                "seconds": perf_counter()-start}
