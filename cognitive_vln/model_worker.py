"""Local inference process. Standard output contains only protocol responses."""
import json
import os
import resource
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

from .io import file_metadata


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
        weights = {p.name: file_metadata(p) for p in sorted(Path(model_path).glob("*.safetensors"))}
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        # Stream the checkpoint onto the target device during loading.
        # Staging the entire model on CPU first can evict mapped shards
        # before the subsequent copy when host memory is smaller than 27B.
        load_start = perf_counter()
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=self.dtype, local_files_only=True, device_map={"": "cuda:0"},
        ).eval()
        if any(p.device != torch.device("cuda:0") for p in self.model.parameters()):
            raise RuntimeError("Qwen ranker did not load all parameters on CUDA")
        torch.cuda.synchronize()
        print(f"Qwen ranker loaded on cuda:0 in {perf_counter()-load_start:.2f}s",
              file=sys.stderr, flush=True)
        self.meta = {"model": Path(model_path).name, "model_path": str(Path(model_path).resolve()),
                     "parameters": sum(p.numel() for p in self.model.parameters()),
                     "cuda": torch.version.cuda, "torch": torch.__version__, "transformers": transformers.__version__,
                     "device": torch.cuda.get_device_name(), "dtype": str(self.dtype),
                     "weight_bytes": sum(w["size_bytes"] for w in weights.values()),
                     "weight_files": weights,
                     "weights_allocated_mib": torch.cuda.memory_allocated() / 2**20,
                     "gpu_memory_scope": "PyTorch allocated bytes in worker; CUDA/driver memory excluded",
                     "rss_scope": "worker high-water resident set including loading and previous requests",
                     "generation": "fixed-letter visual action scoring only; zero generated tokens", "batch_size": 1,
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


def sentence_settings(path):
    """Read the local, merged Sentence Transformers inference recipe."""
    root = Path(path)
    pool_file = root / "1_Pooling" / "config.json"
    config_file = root / "config_sentence_transformers.json"
    pooling, prefix = "mean_tokens", ""
    if pool_file.exists():
        active = [key[len("pooling_mode_"):] for key, enabled in json.loads(pool_file.read_text()).items()
                  if key.startswith("pooling_mode_") and enabled]
        if active not in (["mean_tokens"], ["lasttoken"]):
            raise ValueError(f"unsupported sentence pooling modes: {active}")
        pooling = active[0]
    if config_file.exists():
        config = json.loads(config_file.read_text())
        name = config.get("default_prompt_name")
        if name:
            prefix = config["prompts"][name]
    return pooling, prefix


class TextEncoder:
    """Frozen, local sentence embeddings; no generation and no GPU."""
    def __init__(self, model_path):
        import torch
        from transformers import AutoTokenizer, AutoModel

        self.torch = torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        weights = {p.name: file_metadata(p) for p in sorted(Path(model_path).glob("*.safetensors"))}
        self.pooling, self.prefix = sentence_settings(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True,
                                               use_safetensors=True, trust_remote_code=False,
                                               dtype=torch.float32).cpu().eval()
        self.meta = {"model": Path(model_path).name, "device": "cpu",
                     "parameters": sum(p.numel() for p in self.model.parameters()),
                     "dimensions": self.model.config.hidden_size,
                     "pooling": "attention-mask mean, L2 normalized",
                     "weight_files": weights}
        if self.pooling == "lasttoken":
            self.meta["pooling"] = "last non-padding token, L2 normalized"
        if self.prefix:
            self.meta["prefix"] = self.prefix

    def infer(self, request):
        texts = request["texts"]
        if not isinstance(texts, list) or not 0 < len(texts) <= 128 or any(
                not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("expected 1–128 non-empty texts")
        torch = self.torch
        start = perf_counter()
        inputs = self.tokenizer([self.prefix + t for t in texts], padding=True, truncation=True, max_length=256,
                                return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"]
            if self.pooling == "lasttoken":
                # EOS and padding can share an ID. Use the mask for either padding side.
                last = mask.shape[1] - 1 - mask.flip(1).long().argmax(1)
                pooled = hidden[torch.arange(len(texts)), last]
            else:
                mask = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return {"vectors": vectors.tolist(), "seconds": perf_counter() - start,
                "input_tokens": int(inputs["attention_mask"].sum().item())}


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
            elif mode == "text-embed":
                worker = TextEncoder(model)
            elif mode == "blink-supplement":
                from .v3.candidate_supplement import BlinkSupplement
                worker = BlinkSupplement(model)
            elif mode == "sam31-auto":
                from .sam31_detector import SAM31AutomaticDetector
                worker = SAM31AutomaticDetector(model)
            elif mode == "instance-label":
                from .instance_label_worker import InstanceLabelWorker
                worker = InstanceLabelWorker(model)
            elif mode == "sam31-detector":
                from .sam31_detector import SAM31Detector
                worker = SAM31Detector(model)
            else:
                raise ValueError(f"unsupported model worker mode: {mode}")
            print(json.dumps({"ready": True, "meta": worker.meta}), file=protocol, flush=True)
        except Exception as error:
            print(json.dumps({"error": type(error).__name__ + ": " + str(error)}), file=protocol, flush=True)
            raise
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if mode == "blink-supplement":
                    scores = worker.score(request["query"], request["passages"])
                    result = {"scores": scores.tolist()}
                else:
                    result = worker.rank(request) if mode == "qwen-rank" else worker.infer(request)
            except Exception as error:
                if mode in {"sam31-detector", "sam31-auto"}:
                    from traceback import print_exc
                    print_exc()
                result = {"error": type(error).__name__ + ": " + str(error)}
            print(json.dumps(result, allow_nan=False), file=protocol, flush=True)


if __name__ == "__main__":
    main()

