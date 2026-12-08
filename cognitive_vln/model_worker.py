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
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=self.dtype, local_files_only=True,
        ).to("cuda").eval()
        torch.cuda.synchronize()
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



class Qwen3Reranker:
    """Official Qwen3-Reranker-4B pair scoring, independent of Qwen VLM."""
    BATCH_SIZE = 16
    # The native reranker prompt format is documented by QwenLM/Qwen3-Embedding.
    PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements '
              'based on the Query and the Instruct provided. Note that the answer can only be '
              '"yes" or "no".<|im_end|>\n<|im_start|>user\n')
    SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    INSTRUCTION = ("Retrieve reachable indoor navigation routes that can help advance "
                   "the instruction given the current region and executed history. Include "
                   "useful intermediate waypoints, not only final destinations.")

    def __init__(self, model_path):
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Qwen3-Reranker-4B comparison requires CUDA BF16")
        self.torch = torch
        root = Path(model_path)
        weights = {p.name: file_metadata(p) for p in sorted(root.glob("*.safetensors"))}
        if not weights:
            raise FileNotFoundError(f"Missing safetensors in {root}; download Qwen/Qwen3-Reranker-4B")
        self.tokenizer = AutoTokenizer.from_pretrained(root, padding_side="left", local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            root, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa").to("cuda").eval()
        parameters = sum(p.numel() for p in self.model.parameters())
        if self.model.config.model_type != "qwen3" or not 3_000_000_000 <= parameters <= 5_000_000_000:
            raise ValueError("expected Qwen3-Reranker-4B text checkpoint")
        tokenizer = self.tokenizer
        self.prefix_ids = tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = tokenizer.encode(self.SUFFIX, add_special_tokens=False)
        answers = [tokenizer.encode(label, add_special_tokens=False) for label in ("no", "yes")]
        if (any(len(row) != 1 for row in answers) or answers[0] == answers[1]
                or any(row[0] in tokenizer.all_special_ids for row in answers)):
            raise ValueError("reranker answers must be distinct non-special tokens")
        self.answer_ids = [row[0] for row in answers]
        self.max_length = int(self.model.config.max_position_embeddings)
        self.meta = {"model": "Qwen/Qwen3-Reranker-4B", "model_path": str(root.resolve()),
                     "parameters": parameters, "device": torch.cuda.get_device_name(),
                     "dtype": "torch.bfloat16", "torch": torch.__version__,
                     "transformers": transformers.__version__, "cuda": torch.version.cuda,
                     "attention": self.model.config._attn_implementation,
                     "weight_files": weights, "batch_size": self.BATCH_SIZE,
                     "prompt_protocol": "qwen3_native_reranker_navigation_v1",
                     "instruction": self.INSTRUCTION, "scoring": "yes_minus_no_logit",
                     "max_length": self.max_length, "generated_tokens": 0}

    def infer(self, request):
        query, passages = request["query"], request["passages"]
        if (not isinstance(query, str) or not query.strip() or not isinstance(passages, list)
                or not all(isinstance(p, str) and p.strip() for p in passages)):
            raise ValueError("expected query and nonempty passage strings")
        torch = self.torch
        tokenizer = self.tokenizer
        started = perf_counter()
        scores, probabilities, input_tokens, batches = [], [], 0, 0
        torch.cuda.reset_peak_memory_stats()
        for i in range(0, len(passages), self.BATCH_SIZE):
            bodies = [f"<Instruct>: {self.INSTRUCTION}\n<Query>: {query}\n<Document>: {p}"
                      for p in passages[i:i+self.BATCH_SIZE]]
            token_rows = tokenizer(bodies, add_special_tokens=False, padding=False,
                                   return_attention_mask=False)["input_ids"]
            token_rows = [self.prefix_ids + row + self.suffix_ids for row in token_rows]
            if max(map(len, token_rows)) > self.max_length:
                raise ValueError("candidate exceeds reranker context; refusing to truncate evidence")
            inputs = tokenizer.pad({"input_ids": token_rows}, padding=True, return_tensors="pt")
            input_tokens += int(inputs["attention_mask"].sum().item())
            inputs = inputs.to("cuda")
            with torch.inference_mode():
                result = self.model(**inputs, use_cache=False, logits_to_keep=1)
                pair = result.logits[:, -1, self.answer_ids].float()
                margin = pair[:, 1] - pair[:, 0]
                # The official yes probability has this log-odds; the margin
                # preserves its ordering without saturation in the gap heuristic.
                scores.extend(margin.cpu().tolist())
                probabilities.extend(torch.sigmoid(margin).cpu().tolist())
            batches += 1
        return {"scores": scores, "probabilities": probabilities, "input_tokens": input_tokens,
                "output_tokens": 0, "batches": batches, "seconds": perf_counter() - started,
                "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20}


class TextEncoder:
    """Frozen, local MiniLM sentence embeddings; no generation and no GPU."""
    def __init__(self, model_path):
        import torch
        from transformers import AutoTokenizer, AutoModel

        self.torch = torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        weights = {p.name: file_metadata(p) for p in sorted(Path(model_path).glob("*.safetensors"))}
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True,
                                               use_safetensors=True).cpu().eval()
        self.meta = {"model": Path(model_path).name, "device": "cpu",
                     "parameters": sum(p.numel() for p in self.model.parameters()),
                     "dimensions": self.model.config.hidden_size,
                     "pooling": "attention-mask mean, L2 normalized",
                     "weight_files": weights}

    def infer(self, request):
        texts = request["texts"]
        if not isinstance(texts, list) or not 0 < len(texts) <= 128 or any(
                not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("expected 1–128 non-empty texts")
        torch = self.torch
        start = perf_counter()
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=256,
                                return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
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
            elif mode == "qwen3-reranker-score":
                worker = Qwen3Reranker(model)
            elif mode == "text-embed":
                worker = TextEncoder(model)
            elif mode == "sam31-auto":
                from .sam31_detector import SAM31AutomaticDetector
                worker = SAM31AutomaticDetector(model)
            elif mode == "instance-label":
                from .instance_label_worker import InstanceLabelWorker
                worker = InstanceLabelWorker(model)
            elif mode == "sam31-detector":
                from .sam31_detector import SAM31Detector
                worker = SAM31Detector(model)
            elif mode == "optical-segmentation":
                from .optical_models import OpticalSegmentation
                worker = OpticalSegmentation(model)
            elif mode == "optical-depth":
                from .optical_models import OpticalDepth
                worker = OpticalDepth(model)
            else:
                raise ValueError(f"unsupported model worker mode: {mode}")
            print(json.dumps({"ready": True, "meta": worker.meta}), file=protocol, flush=True)
        except Exception as error:
            print(json.dumps({"error": type(error).__name__ + ": " + str(error)}), file=protocol, flush=True)
            raise
        for line in sys.stdin:
            try:
                request = json.loads(line)
                result = worker.rank(request) if mode == "qwen-rank" else worker.infer(request)
            except Exception as error:
                result = {"error": type(error).__name__ + ": " + str(error)}
            print(json.dumps(result, allow_nan=False), file=protocol, flush=True)


if __name__ == "__main__":
    main()




