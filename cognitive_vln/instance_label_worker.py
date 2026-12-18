"""Offline multi-image Qwen generation, separate from navigation letter scoring."""
from pathlib import Path
from time import perf_counter
import json
import sys

from .io import file_metadata
from .qwen_acceleration import ATTENTION_BACKEND, require_qwen_acceleration, validate_loaded_qwen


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

        path = Path(model_path).resolve()
        config = path / "config.json"
        if not config.is_file():
            raise FileNotFoundError(f"Missing local label model {path}; download it first")
        config_file = file_metadata(config)
        weights = {p.name: file_metadata(p) for p in sorted(path.glob("*.safetensors"))}
        if not weights:
            raise ValueError("expected local safetensors weights")
        acceleration = require_qwen_acceleration(torch)
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, device_map={"": "cuda:0"},
            attn_implementation=ATTENTION_BACKEND
        ).eval()
        acceleration = validate_loaded_qwen(self.model, acceleration)
        print("Qwen acceleration: " + json.dumps(acceleration, sort_keys=True), file=sys.stderr, flush=True)
        self.meta = {"acceleration": acceleration, "model": path.name, "model_path": str(path), "dtype": "bfloat16",
                     "config_file": config_file, "weights": weights,
                     "transformers": transformers.__version__, "torch": torch.__version__,
                     "device": torch.cuda.get_device_name(), "mode": "instance-label"}
        self._grammar_compiler = None

    def _json_logits_processor(self, schema):
        # Use the upstream XGrammar Transformers integration, not a
        # character-by-character Python decoder or a different model backend.
        try:
            import xgrammar as xgr
            from xgrammar.contrib.hf import LogitsProcessor
        except ImportError as error:
            raise RuntimeError("Structured Qwen review requires xgrammar==0.2.9; "
                               "run .model/bin/python -m pip install xgrammar==0.2.9") from error
        if self._grammar_compiler is None:
            info = xgr.TokenizerInfo.from_huggingface(
                self.processor.tokenizer,
                vocab_size=self.model.get_output_embeddings().weight.shape[0],
                stop_token_ids=self.model.generation_config.eos_token_id)
            self._grammar_compiler = xgr.GrammarCompiler(info, cache_limit_bytes=64*1024*1024)
        compiled = self._grammar_compiler.compile_json_schema(
            schema, any_whitespace=False, separators=(",",":"), strict_mode=True)
        # A fresh matcher is mandatory for each independent generation.
        return LogitsProcessor(compiled)

    def infer(self, request):
        torch = self.torch
        if request.get("control") == "release_cuda_cache":
            # Generation has finished; inputs and request-local KV cache are
            # no longer live. Keep the actual model and processor intact.
            import gc
            gc.collect()
            torch.cuda.synchronize()
            reserved_before = torch.cuda.memory_reserved()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            return {"control": "release_cuda_cache", "allocated_mib": torch.cuda.memory_allocated()/2**20,
                    "reserved_before_mib": reserved_before/2**20,
                    "reserved_mib": torch.cuda.memory_reserved()/2**20,
                    "free_mib": free/2**20, "total_mib": total/2**20}
        start = perf_counter()
        batch = request.get("independent_reviews")
        requests = [request] if batch is None else batch
        if not isinstance(requests, list) or not requests:
            raise ValueError("empty review batch")
        request = requests[0]
        conversations = []
        for row in requests:
            if any(row.get(k) != request.get(k) for k in ("json_schema","enable_thinking","max_new_tokens")):
                raise ValueError("incompatible review generation settings")
            images = row["images"]
            if not isinstance(images, list) or not images:
                raise ValueError("instance annotation requires visual evidence")
            content = [{"type": "image", "image": str(Path(p).resolve())} for p in images]
            content.append({"type": "text", "text": row["prompt"]})
            conversations.append([{"role": "user", "content": content}])
        thinking = request.get("enable_thinking", False)
        if type(thinking) is not bool:
            raise ValueError("enable_thinking must be boolean")
        schema = request.get("json_schema")
        generation_kwargs = {}
        grammar_seconds = 0.
        if schema is not None:
            if thinking or not isinstance(schema,dict):
                raise ValueError("JSON constrained generation needs a schema and non-thinking mode")
            grammar_start = perf_counter()
            generation_kwargs["logits_processor"] = [self._json_logits_processor(schema)]
            grammar_seconds = perf_counter()-grammar_start
        options = dict(tokenize=True, add_generation_prompt=True, enable_thinking=thinking,
                       return_dict=True, return_tensors="pt")
        if batch is None:
            inputs = self.processor.apply_chat_template(conversations[0], **options)
        else:
            # Decoder-only generation starts at the last column for every row.
            tokenizer = self.processor.tokenizer
            previous = tokenizer.padding_side
            try:
                tokenizer.padding_side = "left"
                inputs = self.processor.apply_chat_template(conversations, padding=True, **options)
            finally:
                tokenizer.padding_side = previous
            if len(inputs["input_ids"]) != len(requests) or not inputs["attention_mask"][:, -1].all():
                raise ValueError("invalid independent review batch or right padding")
        inputs = inputs.to(self.model.device)
        if "pixel_values" not in inputs:
            raise ValueError("missing visual tensors")
        n = inputs["input_ids"].shape[-1]
        torch.cuda.synchronize()
        generation_start = perf_counter()
        with torch.inference_mode():
            result = self.model.generate(**inputs, do_sample=False, use_cache=True,
                                         max_new_tokens=request["max_new_tokens"], **generation_kwargs)
        sequences = [result[0, n:].tolist()] if batch is None else result[:, n:].tolist()
        generation_seconds = perf_counter()-generation_start
        if len(sequences) != len(requests):
            raise ValueError("unexpected model response count")
        sizes = inputs["attention_mask"].sum(-1).tolist() if batch is not None else [n]
        eos = self.model.generation_config.eos_token_id if batch is not None else None
        stops = set(eos if isinstance(eos, (list,tuple)) else [eos])
        responses = []
        for generated, size in zip(sequences, sizes):
            # Rows finish independently. Discard only padding after the first EOS.
            end = next((i+1 for i,t in enumerate(generated) if t in stops), None)
            generated = generated[:end]
            text = decode_final_answer(self.processor, generated, thinking)
            response = {"text": text, "input_tokens": int(size), "output_tokens": len(generated),
                        "preprocess_seconds": (generation_start-start)/len(requests),
                        "generation_seconds": generation_seconds/len(requests),
                        "thinking_enabled": thinking, "reached_token_cap": end is None and
                        len(generated) >= request["max_new_tokens"]}
            if schema is not None:
                response.update(structured_decoding="xgrammar_json_schema",
                                grammar_prepare_seconds=grammar_seconds/len(requests))
            responses.append(response)
        elapsed = perf_counter()-start
        for row in responses:
            row.update(seconds=elapsed/len(requests), generation_batch_size=len(requests))
        return responses[0] if batch is None else {"responses": responses}
