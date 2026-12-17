"""Required CUDA kernels for offline Qwen visual generation.

Keep the existing BF16 checkpoint and Transformers generation semantics.
Do not silently run the slow PyTorch Gated DeltaNet or eager attention path.
"""
from importlib import import_module
from importlib.metadata import version
import json

ATTENTION_BACKEND = "flash_attention_2"
KERNEL_PACKAGES = ("flash-attn", "flash-linear-attention", "fla-core", "causal-conv1d", "triton")
INSTALL = "bash scripts/setup_env.sh qwen-accel"


def require_qwen_acceleration(torch):
    """Check the installed kernels before allocating a large checkpoint."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Offline Qwen accelerated inference requires a BF16-capable NVIDIA Ampere or newer CUDA GPU")
    try:
        # Import the compiled extensions, not just their package metadata.
        import_module("flash_attn")
        import_module("causal_conv1d")
        import_module("fla.ops.gated_delta_rule")
        import_module("fla.modules")
        import_module("triton")
        # Upstream v5.3.0 sends the 3-D rotary positions to FlashAttention
        # packed-sequence detection (HF transformers issue #44643). Refuse
        # that known broken combination before allocating a 27B checkpoint.
        if getattr(import_module("transformers"),"__version__",None)=="5.3.0":
            raise RuntimeError("Transformers 5.3.0 Qwen3.5 position_ids bug; install the pinned 5.4.0 from requirements-model.txt")
        utils = import_module("transformers.utils")
        modeling = import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        if not utils.is_flash_attn_2_available():
            raise RuntimeError("Transformers does not recognize FlashAttention-2")
        if not modeling.is_fast_path_available or not callable(modeling.FusedRMSNormGated):
            raise RuntimeError("Transformers Qwen Gated DeltaNet fast path is unavailable")
        packages = {name: version(name) for name in KERNEL_PACKAGES}
    except Exception as error:
        raise RuntimeError(f"Required Qwen acceleration unavailable: {error}. Install/check with: {INSTALL}") from error
    return {"required": True, "attention_backend": ATTENTION_BACKEND,
            "gated_delta_net_fast_path": True, "packages": packages,
            "cuda": torch.version.cuda, "compute_capability": list(torch.cuda.get_device_capability())}


def validate_loaded_qwen(model, acceleration):
    """Verify the actual text/vision configs and per-layer kernel bindings."""
    modeling = import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    text = model.model.language_model.config
    vision = model.model.visual.config
    backends = {"text": text._attn_implementation, "vision": vision._attn_implementation}
    if any(backend != ATTENTION_BACKEND for backend in backends.values()):
        raise RuntimeError(f"Qwen attention backend mismatch: {backends}; expected {ATTENTION_BACKEND}")
    layers = [layer for layer in model.modules() if isinstance(layer, modeling.Qwen3_5GatedDeltaNet)]
    expected = text.layer_types.count("linear_attention")
    if not expected or len(layers) != expected:
        raise RuntimeError(f"Qwen Gated DeltaNet layer count mismatch: {len(layers)} vs {expected}")
    for layer in layers:
        kernels = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "recurrent_gated_delta_rule")
        backend_kernels = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
        if any(not callable(getattr(layer, k, None)) or getattr(layer, k) is not getattr(modeling, backend, None)
               for k, backend in zip(kernels, backend_kernels)):
            raise RuntimeError("Qwen Gated DeltaNet layer selected slow fallback kernels")
    return {**acceleration, "verified_loaded_model": True, "actual_attention_backends": backends,
            "accelerated_linear_layers": len(layers), "kv_cache": True}


def smoke_test(torch):
    """Execute small CUDA prefill/decode kernels before a long mapping run."""
    from flash_attn import flash_attn_func
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from fla.modules import FusedRMSNormGated

    with torch.inference_mode():
        kwargs = {"device": "cuda", "dtype": torch.bfloat16}
        q = torch.ones((1, 8, 2, 64), **kwargs)
        a = flash_attn_func(q, q, q, causal=True)
        x = torch.ones((1, 32, 8), **kwargs)
        w = torch.ones((32, 4), **kwargs)
        conv = causal_conv1d_fn(x, w, activation="silu")
        conv_state = torch.zeros((1, 32, 4), **kwargs)
        step = causal_conv1d_update(x[:, :, 0].contiguous(), conv_state, w, activation="silu")
        g = torch.full((1, 8, 2), -.1, device="cuda", dtype=torch.float32)
        beta = torch.full((1, 8, 2), .5, **kwargs)
        out, state = chunk_gated_delta_rule(q, q, q, g=g, beta=beta, output_final_state=True,
                                            use_qk_l2norm_in_kernel=True)
        next_out, _ = fused_recurrent_gated_delta_rule(
            q[:, :1].contiguous(), q[:, :1].contiguous(), q[:, :1].contiguous(),
            g=g[:, :1].contiguous(), beta=beta[:, :1].contiguous(),
            initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
        norm = FusedRMSNormGated(64, **kwargs)(q, q)
        torch.cuda.synchronize()
        if not all(torch.isfinite(t).all().item() for t in (a, conv, step, out, state, next_out, norm)):
            raise RuntimeError("Qwen CUDA acceleration smoke test produced non-finite values")


def main():
    import torch
    meta = require_qwen_acceleration(torch)
    smoke_test(torch)
    print(json.dumps({**meta, "cuda_kernel_smoke_test": "passed"}, indent=2))


if __name__ == "__main__":
    main()
