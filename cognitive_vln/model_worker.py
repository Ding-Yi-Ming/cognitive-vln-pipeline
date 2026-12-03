"""Local inference process. Standard output contains only protocol responses."""
import json
import os
import resource
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

from .io import file_digest


class Qwen:
    def __init__(self, model_path):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.torch = torch
        torch.manual_seed(173)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this frozen-model experiment")
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=self.dtype, local_files_only=True,
        ).to("cuda").eval()
        torch.cuda.synchronize()
        weights = sorted(Path(model_path).glob("*.safetensors"))
        self.meta = {"model": Path(model_path).name, "model_path": str(Path(model_path).resolve()),
                     "parameters": sum(p.numel() for p in self.model.parameters()),
                     "cuda": torch.version.cuda, "torch": torch.__version__, "transformers": transformers.__version__,
                     "device": torch.cuda.get_device_name(), "dtype": str(self.dtype),
                     "weight_bytes": sum(w.stat().st_size for w in weights),
                     "file_hashes": {w.name: file_digest(w) for w in weights},
                     "weights_allocated_mib": torch.cuda.memory_allocated() / 2**20,
                     "gpu_memory_scope": "PyTorch allocated bytes in worker; CUDA/driver memory excluded",
                     "rss_scope": "worker high-water resident set including loading and previous requests",
                     "generation": "non-thinking JSON task-state generation and fixed-letter action scoring", "batch_size": 1,
                     "torch_cpu_threads": torch.get_num_threads()}
        self.meta["vision_parameters"] = sum(p.numel() for p in self.model.model.visual.parameters())
        self.meta["text_parameters"] = self.meta["parameters"] - self.meta["vision_parameters"]

    def rank(self, request):
        torch = self.torch
        tokenizer = self.processor.tokenizer
        identifiers = request["ids"]
        if not identifiers or len(set(identifiers)) != len(identifiers) or any(
                len(label) != 1 or label not in "ABCDEFGHIJKLMNOP" for label in identifiers):
            raise ValueError("expected unique candidate letters from A to P")
        tokens = [tokenizer.encode(label, add_special_tokens=False) for label in identifiers]
        if any(len(token) != 1 for token in tokens):
            raise ValueError("candidate letter is not a single token")
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        image = request.get("image")
        content = ([{"type": "image", "image": image}, {"type": "text", "text": request["prompt"]}]
                   if image else request["prompt"])
        system = [{"type": "text", "text": request["system"]}] if image else request["system"]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        # Place the candidate letter immediately after the assistant prefix.
        vision = {}
        if image:
            inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                        enable_thinking=False, return_dict=True, return_tensors="pt")
            if "pixel_values" not in inputs:
                raise ValueError("the visual decision is missing its image tensor")
            token = tokenizer.convert_tokens_to_ids(self.processor.image_token)
            vision = {"image_tokens": int((inputs["input_ids"] == token).sum()),
                      "image_grid_thw": inputs["image_grid_thw"].tolist()}
            if not vision["image_tokens"]:
                raise ValueError("the visual decision is missing its image tokens")
        else:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        inputs = inputs.to("cuda")
        with torch.inference_mode():
            output = self.model(**inputs, use_cache=False, logits_to_keep=1)
            logits = output.logits[0, -1, [token[0] for token in tokens]].float().cpu().tolist()
        return {"scores": dict(zip(identifiers, logits)), "input_tokens": inputs["input_ids"].shape[-1],
                "output_tokens": 0, "seconds": perf_counter() - start,
                "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, **vision}

    def task_state(self, request):
        torch = self.torch
        tokenizer = self.processor.tokenizer
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        image = request.get("image")
        user = ([{"type":"image","image":image},{"type":"text","text":request["prompt"]}]
                if image else request["prompt"])
        system=[{"type":"text","text":request["system"]}] if image else request["system"]
        messages = [{"role":"system","content":system},{"role":"user","content":user}]
        vision={}
        if image:
            inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=True, return_tensors="pt")
            if "pixel_values" not in inputs:
                raise ValueError("task-state image was not encoded")
            token=tokenizer.convert_tokens_to_ids(self.processor.image_token)
            vision={"image_tokens":int((inputs["input_ids"]==token).sum())}
            if not vision["image_tokens"]:
                raise ValueError("task-state image tokens missing")
        else:
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs=tokenizer(prompt,add_special_tokens=False,return_tensors="pt")
        inputs=inputs.to("cuda")
        with torch.inference_mode():
            generated=self.model.generate(**inputs,max_new_tokens=min(384,int(request["max_new_tokens"])),do_sample=False)
        count=inputs["input_ids"].shape[-1]
        continuation=generated[0,count:]
        return {"text":tokenizer.decode(continuation,skip_special_tokens=True).strip(),
                "input_tokens":count,"output_tokens":int(continuation.shape[-1]),
                "seconds":perf_counter()-start,"peak_gpu_mib":torch.cuda.max_memory_allocated()/2**20,
                "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**vision}

class Detector:
    def __init__(self, weights):
        from ultralytics import YOLOE

        path = Path(weights).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        self.model = YOLOE(str(path))
        self.prompt_free = path.name.endswith("-pf.pt")
        self.classes = None
        self.meta = {"weights_sha256": file_digest(path), "prompt_free": self.prompt_free}

    def infer(self, request):
        classes = request.get("classes")
        if classes and not self.prompt_free and classes != self.classes:
            self.model.set_classes(classes, self.model.get_text_pe(classes))
            self.classes = classes
        image = self.model.predict(source=request["image"], device=0, conf=.20, imgsz=request.get("imgsz",480), max_det=45, verbose=False)[0]
        polygons = [] if image.masks is None else image.masks.xyn
        return {"detections": [
            {"category": image.names[int(box.cls.item())], "confidence": float(box.conf.item()), "polygon": poly.tolist()}
            for box, poly in zip(image.boxes, polygons)]}


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".bootstrap/ultralytics").resolve()))
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            mode, model = sys.argv[1:]
            if mode == "qwen-rank":
                worker = Qwen(model)
            elif mode == "detector":
                worker = Detector(model)
            else:
                raise ValueError(f"unsupported model worker mode: {mode}")
            print(json.dumps({"ready": True, "meta": worker.meta}), file=protocol, flush=True)
        except Exception as error:
            print(json.dumps({"error": type(error).__name__ + ": " + str(error)}), file=protocol, flush=True)
            raise
        for line in sys.stdin:
            try:
                request = json.loads(line)
                result = (worker.task_state(request) if request.get("operation")=="task_state" else worker.rank(request)) if mode == "qwen-rank" else worker.infer(request)
            except Exception as error:
                result = {"error": type(error).__name__ + ": " + str(error)}
            print(json.dumps(result, allow_nan=False), file=protocol, flush=True)


if __name__ == "__main__":
    main()
