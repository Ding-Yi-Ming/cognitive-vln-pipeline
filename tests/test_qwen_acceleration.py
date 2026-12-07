import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from cognitive_vln.qwen_acceleration import (
    ATTENTION_BACKEND, require_qwen_acceleration, validate_loaded_qwen,
)


class QwenAccelerationTests(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda: True,
            get_device_capability=lambda: (8, 0)), version=SimpleNamespace(cuda="12.8"))
        self.utils = SimpleNamespace(is_flash_attn_2_available=lambda: True)
        self.modeling = SimpleNamespace(is_fast_path_available=True, FusedRMSNormGated=lambda: None)
        for name in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"):
            setattr(self.modeling, name, MagicMock())

        class Delta:
            pass

        self.modeling.Qwen3_5GatedDeltaNet = Delta
        self.layer = Delta()
        for name in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule"):
            setattr(self.layer, name, getattr(self.modeling, name))
        self.layer.recurrent_gated_delta_rule = self.modeling.fused_recurrent_gated_delta_rule
        self.text = SimpleNamespace(_attn_implementation=ATTENTION_BACKEND, layer_types=["linear_attention", "full_attention"])
        self.vision = SimpleNamespace(_attn_implementation=ATTENTION_BACKEND)
        self.model = SimpleNamespace(model=SimpleNamespace(
            language_model=SimpleNamespace(config=self.text), visual=SimpleNamespace(config=self.vision)),
            modules=lambda: [self.layer])

    def fake_import(self, name):
        if name == "transformers.utils":
            return self.utils
        if name.endswith("modeling_qwen3_5"):
            return self.modeling
        return SimpleNamespace()

    def test_required_libraries_and_actual_backends(self):
        with patch("cognitive_vln.qwen_acceleration.import_module", side_effect=self.fake_import), \
                patch("cognitive_vln.qwen_acceleration.version", return_value="test"):
            meta = require_qwen_acceleration(self.torch)
            result = validate_loaded_qwen(self.model, meta)
        self.assertTrue(result["verified_loaded_model"])
        self.assertTrue(result["kv_cache"])
        self.assertEqual(result["accelerated_linear_layers"], 1)
        self.assertEqual(result["actual_attention_backends"], {"text": ATTENTION_BACKEND, "vision": ATTENTION_BACKEND})
        self.assertIn("flash-linear-attention", result["packages"])

    def test_missing_or_incompatible_dependency_fails_closed(self):
        with patch("cognitive_vln.qwen_acceleration.import_module", side_effect=ImportError("broken CUDA extension")):
            with self.assertRaisesRegex(RuntimeError, "broken CUDA extension.*setup_env.sh qwen-accel"):
                require_qwen_acceleration(self.torch)
        self.modeling.is_fast_path_available = False
        with patch("cognitive_vln.qwen_acceleration.import_module", side_effect=self.fake_import):
            with self.assertRaisesRegex(RuntimeError, "Gated DeltaNet fast path"):
                require_qwen_acceleration(self.torch)
        self.modeling.is_fast_path_available = True
        self.utils.is_flash_attn_2_available = lambda: False
        with patch("cognitive_vln.qwen_acceleration.import_module", side_effect=self.fake_import):
            with self.assertRaisesRegex(RuntimeError, "does not recognize FlashAttention-2"):
                require_qwen_acceleration(self.torch)

    def test_reject_slow_loaded_backend_and_kernel_fallback(self):
        with patch("cognitive_vln.qwen_acceleration.import_module", side_effect=self.fake_import):
            self.vision._attn_implementation = "sdpa"
            with self.assertRaisesRegex(RuntimeError, "attention backend mismatch"):
                validate_loaded_qwen(self.model, {})
            self.vision._attn_implementation = ATTENTION_BACKEND
            self.layer.recurrent_gated_delta_rule = MagicMock()
            with self.assertRaisesRegex(RuntimeError, "slow fallback kernels"):
                validate_loaded_qwen(self.model, {})

    def test_worker_explicitly_loads_fast_attention_and_enables_cache(self):
        from cognitive_vln.instance_label_worker import InstanceLabelWorker

        self.torch.bfloat16 = "bf16"
        self.torch.__version__ = "test"
        self.torch.cuda.get_device_name = lambda: "A100"
        self.torch.cuda.synchronize = lambda: None
        self.torch.inference_mode = nullcontext
        checkpoint = MagicMock()
        model = checkpoint.from_pretrained.return_value.eval.return_value
        model.device = "cuda:0"
        model.generate.return_value.__getitem__.return_value.tolist.return_value = [1, 2]
        processor = MagicMock()
        inputs = MagicMock(spec=dict)
        inputs.to = lambda _: {"pixel_values": 1, "input_ids": SimpleNamespace(shape=(1, 5))}
        processor.apply_chat_template.return_value = inputs
        processor.decode.return_value = '["chair"]'
        transformers = SimpleNamespace(__version__="test", AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: processor),
                                       Qwen3_5ForConditionalGeneration=checkpoint)
        with TemporaryDirectory() as directory, patch.dict("sys.modules", {"torch": self.torch, "transformers": transformers}), \
                patch("cognitive_vln.instance_label_worker.require_qwen_acceleration", return_value={}), \
                patch("cognitive_vln.instance_label_worker.validate_loaded_qwen", return_value={"verified_loaded_model": True}):
            root = Path(directory)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors").write_bytes(b"dummy")
            with patch("builtins.open", side_effect=AssertionError("startup metadata must not read files")):
                worker = InstanceLabelWorker(root)
            self.assertEqual(worker.meta["config_file"]["size_bytes"], 2)
            self.assertEqual(worker.meta["weights"]["model.safetensors"]["size_bytes"], 5)
            self.assertEqual(checkpoint.from_pretrained.call_args.kwargs["attn_implementation"], ATTENTION_BACKEND)
            result = worker.infer({"images":["view.jpg"], "prompt":"objects", "max_new_tokens":128})
            self.assertTrue(model.generate.call_args.kwargs["use_cache"])
            self.assertFalse(model.generate.call_args.kwargs["do_sample"])
            self.assertEqual(result["text"], '["chair"]')
            self.assertIn("preprocess_seconds", result)
            self.assertIn("generation_seconds", result)
            self.assertNotIn("logits_processor",model.generate.call_args.kwargs)
            # Only the explicit structured review path changes generation.
            schema={"type":"object"}
            grammar_processor=object()
            with patch.object(worker,"_json_logits_processor",return_value=grammar_processor) as compile_schema:
                result=worker.infer({"images":["view.jpg"],"prompt":"check","max_new_tokens":128,"json_schema":schema})
            compile_schema.assert_called_once_with(schema)
            self.assertEqual(model.generate.call_args.kwargs["logits_processor"],[grammar_processor])
            self.assertTrue(model.generate.call_args.kwargs["use_cache"])
            self.assertEqual(result["structured_decoding"],"xgrammar_json_schema")
            self.assertIn("grammar_prepare_seconds",result)

    def test_json_processor_uses_actual_vocab_and_fresh_upstream_matcher(self):
        from cognitive_vln.instance_label_worker import InstanceLabelWorker
        worker=InstanceLabelWorker.__new__(InstanceLabelWorker)
        worker._grammar_compiler=None
        worker.processor=SimpleNamespace(tokenizer=object())
        worker.model=SimpleNamespace(get_output_embeddings=lambda: SimpleNamespace(weight=SimpleNamespace(shape=(248320,512))),
                                     generation_config=SimpleNamespace(eos_token_id=[3,4]))
        xgr=MagicMock()
        hf=MagicMock()
        hf.LogitsProcessor.side_effect=lambda _: object()
        schema={"type":"object"}
        with patch.dict("sys.modules",{"xgrammar":xgr,"xgrammar.contrib.hf":hf}):
            first=worker._json_logits_processor(schema)
            second=worker._json_logits_processor(schema)
        xgr.TokenizerInfo.from_huggingface.assert_called_once_with(worker.processor.tokenizer,vocab_size=248320,stop_token_ids=[3,4])
        xgr.GrammarCompiler.assert_called_once()
        self.assertEqual(xgr.GrammarCompiler.return_value.compile_json_schema.call_count,2)
        xgr.GrammarCompiler.return_value.compile_json_schema.assert_called_with(schema,any_whitespace=False,separators=(",",":"),strict_mode=True)
        self.assertIsNot(first,second)

    def test_unsupported_gpu_rejected_before_importing(self):
        self.torch.cuda.get_device_capability = lambda: (7, 5)
        with patch("cognitive_vln.qwen_acceleration.import_module") as imports:
            with self.assertRaisesRegex(RuntimeError, "Ampere"):
                require_qwen_acceleration(self.torch)
            imports.assert_not_called()


if __name__ == "__main__":
    unittest.main()
