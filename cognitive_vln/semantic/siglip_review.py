"""Multi-view SAM label support. This stage cannot certify masks or rename objects."""
import json
import math
from pathlib import Path
from subprocess import run
import tempfile
from time import perf_counter

import numpy as np

from .local_category_agreement import REVIEW_CLASSES, same_carrier_names

PROTOCOL = "siglip2_multiview_sam_v1"
MODEL = "google/siglip2-so400m-patch14-384"
DEFAULTS = dict(siglip2_model=MODEL, siglip2_batch_size=32, siglip2_temperature=0.01113,
                siglip2_min_probability=0.50, siglip2_min_margin=0.15, siglip2_max_entropy=0.35)


def validate(cfg):
    if not isinstance(cfg["siglip2_model"], str) or not cfg["siglip2_model"].strip():
        raise ValueError("invalid siglip2_model")
    if type(cfg["siglip2_batch_size"]) is not int or cfg["siglip2_batch_size"] < 1:
        raise ValueError("invalid siglip2_batch_size")
    for key in list(DEFAULTS)[2:]:
        x = cfg[key]
        if type(x) not in (float, int) or not 0 < x <= 1:
            raise ValueError(f"invalid {key}")


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("invalid SigLIP feature")
    return x / norms


def assess(features, text, refs, name, cfg, *, risk=False, labels=REVIEW_CLASSES):
    # [views, scales, embedding]. Never average softmax probabilities.
    if len(refs) != len(features):
        raise ValueError("SigLIP view count mismatch")
    views = unit(unit(features).mean(axis=1))
    scores = unit(views.mean(axis=0)) @ text.T
    tops = [labels[i] for i in (views @ text.T).argmax(axis=1)]
    p = np.exp((scores - scores.max()).astype(float) / cfg["siglip2_temperature"])
    p /= p.sum()
    order = np.argsort(-p)
    top = labels[order[0]]
    margin = float(p[order[0]] - p[order[1]])
    entropy = float(-(p @ np.log(p.clip(min=1e-100))) / math.log(len(labels)))
    reasons = []
    if risk:
        reasons.append("geometry_risk")
    if len(refs) < 2:
        reasons.append("single_view")
    if not same_carrier_names(name, top):
        reasons.append("sam_disagreement")
    if not all(same_carrier_names(top, t) for t in tops):
        reasons.append("view_disagreement")
    if (p.max() < cfg["siglip2_min_probability"] or margin < cfg["siglip2_min_margin"]
            or entropy > cfg["siglip2_max_entropy"]):
        reasons.append("weak_semantics")
    return dict(route="qwen" if reasons else "accept", reasons=reasons,
                per_view=dict(zip(refs, tops)), margin=margin, entropy=entropy,
                top=[dict(label=labels[i], score=float(scores[i]), probability=float(p[i]))
                     for i in order[:5]])


def screen(path, frozen, ids, proposals, cfg, risks, output):
    """Run in the model environment and release its GPU memory before Qwen starts."""
    from .mixed_instance_recovery import camera_position, pose_count
    start = perf_counter()
    views, decisions = {}, {}
    for eid in ids:
        rec = frozen["evidence"][eid]
        entries = rec.get("view_images", {})
        if not proposals[eid]["proposed_category"] or not entries:
            decisions[eid] = dict(route="qwen", reasons=["missing_input"])
            continue
        attrs = frozen["instances"][eid]["attributes"]
        if pose_count(camera_position(attrs[e["observation_index"]]) for e in entries.values()
                      if "observation_index" in e) < 2:
            risks.add(eid)
        for e in entries.values():
            crop = (path.parent / e["semantic_crop"]["path"]).resolve()
            if path.parent not in crop.parents or not crop.is_file():
                raise ValueError("invalid frozen SigLIP crop")
        views[eid] = {r: {**e["semantic_crop"],
                          "path": str(path.parent / e["semantic_crop"]["path"])}
                      for r, e in entries.items()}
    report = dict(protocol=PROTOCOL, decisions=decisions, model=cfg["siglip2_model"])
    if views:
        with tempfile.TemporaryDirectory(dir=output) as folder:
            job = Path(folder) / "job.json"
            job.write_text(json.dumps(dict(views=views, labels=REVIEW_CLASSES,
                model=cfg["siglip2_model"], batch=cfg["siglip2_batch_size"])))
            run([cfg["model_python"], str(Path(__file__).with_name("siglip_worker.py")),
                            str(job)], check=True)
            with np.load(job.with_suffix(".npz")) as data:
                text = unit(data["text"])
                features = data["features"]
                report["weights"] = json.loads(str(data["weights"]))
                offset = 0
                for eid, entries in views.items():
                    end = offset + len(entries)
                    decisions[eid] = assess(features[offset:end], text, list(entries),
                        proposals[eid]["proposed_category"], cfg, risk=eid in risks)
                    offset = end
                if offset != len(features):
                    raise ValueError("SigLIP view count mismatch")
                report["crops"] = offset * features.shape[1]
    report["seconds"] = perf_counter() - start
    return report


def accepted(name, decision):
    from .unified_local_review import PROTOCOL as UNIFIED
    refs = list(decision["per_view"])
    return dict(status="confirmed", category=name, proposed_category=name, qwen_category=None,
                corrected_category=None, validation_protocol=UNIFIED, semantic_protocol=PROTOCOL,
                checks=dict(category_correct=True, mask_correct=None, instance_consistent=None),
                category_agreement="siglip2_supported", object_type="independent_object",
                alternative_categories=[], issues=[], suspect_refs=[], invalid_views=[],
                remove_refs={}, judged_refs=refs, evidence_refs=refs,
                evidence_ref_source="siglip2_crops", visual_cues={})
