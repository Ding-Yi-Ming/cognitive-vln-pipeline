"""Exact-request cache shared across offline rebuilds of one frozen capture."""
from pathlib import Path

def review_settings(cfg, capture, *, region=False):
    result=dict(cfg)
    if region and cfg.get("region_model"):
        result.update(model=cfg["region_model"],
                      reasoning_effort=cfg.get("region_reasoning_effort", "medium"))
    # False explicitly disables cross-experiment reuse; capture stays immutable.
    if result.get("shared_cache_dir") is False:
        result.pop("shared_cache_dir")
        return result
    capture=Path(capture).resolve()
    result["shared_cache_dir"]=str(Path(result["shared_cache_dir"]).expanduser().resolve()
        if result.get("shared_cache_dir") else capture.parent/(capture.name+"-gpt-review-cache"))
    return result
