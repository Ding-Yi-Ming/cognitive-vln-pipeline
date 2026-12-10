"""Text, automatic and hybrid SAM 3.1 mask proposals."""
from collections import Counter
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from .io import digest, file_digest, file_metadata, read_json, write_json
from .worker import ModelWorker, WorkerUnavailable


CHECKPOINT = "sam3.1_multiplex.pt"
IMAGE_SIZE = 1008
PROMPT_BATCH_SIZE = 16
CONFIDENCE = .50
MAX_DETECTIONS = 45
UNLABELED = "__sam_instance__"
SAME_MASK_IOU = .90
SAME_CLASS_MASK_IOU = .70
SAME_CLASS_CONTAINMENT = .90
SAM31_MODES = ("hybrid", "automatic", "text")
HYBRID_PROTOCOL = "sam31_text_priority_auto_supplement_v1"
HYBRID_MASK_IOU = .75
HYBRID_MASK_GRID = 256


def segmentation_mode(settings):
    mode = settings.get("sam31_mode", "text")
    if mode not in SAM31_MODES:
        raise ValueError("mapping.sam31_mode must be hybrid, automatic or text")
    return mode


def detector_mode(meta):
    return meta.get("segmentation_mode", "automatic" if meta.get("prompt_free") else "text")


def independent_labeling(settings):
    return segmentation_mode(settings) != "text"


def prompt_policy(settings):
    mode = segmentation_mode(settings)
    return ("hybrid_instance_masks" if mode == "hybrid" else
            "automatic_instance_masks" if mode == "automatic" else
            "observed_cues" if settings.get("detector_expand_observed_cues", False) else "fixed")


def checkpoint(settings):
    path = Path(settings.get("detector_weights") or f"models/{CHECKPOINT}").resolve()
    if path.name != CHECKPOINT:
        raise ValueError(f"SAM 3.1 requires {CHECKPOINT}")
    return path


def matches_detector_weights(path, meta, recording):
    current = file_metadata(path)
    if "weights_file" in meta:
        return meta["weights_file"] == current
    # Older recordings only stored a content digest. Reuse the recorded path
    # if its local file timestamps predate that recording.
    return (bool(meta.get("weights_sha256")) and bool(meta.get("weights"))
            and Path(meta["weights"]).resolve() == path.resolve()
            and max(current["mtime_ns"], current["ctime_ns"]) <= recording.stat().st_mtime_ns)


class SAM31Worker(ModelWorker):
    def __init__(self, python, weights, log, *, automatic=False):
        self.worker_args = (python, "sam31-auto" if automatic else "sam31-detector", weights, log)
        super().__init__(*self.worker_args, timeout=120)
        if self.meta.get("backend") != "sam31" or self.meta.get("prompt_free") is not automatic:
            self.close()
            raise RuntimeError("SAM 3.1 worker mode does not match request")

    def call(self, request):
        try:
            return super().call(request)
        except (TimeoutError, WorkerUnavailable):
            self.close()
        print("SAM 3.1 worker stopped responding; restarting for one retry", flush=True)
        expected = self.meta
        try:
            super().__init__(*self.worker_args, timeout=120)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            raise WorkerUnavailable("SAM 3.1 worker could not restart; inspect detector.log") from error
        if self.meta != expected:
            self.close()
            raise WorkerUnavailable("SAM 3.1 worker identity changed during restart")
        return super().call(request)


class HybridSAM31Worker:
    """Independent text/auto cache identities; directed mapping uses only text."""
    def __init__(self, python, weights, log, *, directed_only=False):
        self.text = SAM31Worker(python, weights, log, automatic=False)
        try:
            self.auto = None if directed_only else SAM31Worker(python, weights, Path(log).with_name("detector-auto.log"), automatic=True)
        except BaseException:
            self.text.close()
            raise
        self.meta = {**self.text.meta, "segmentation_mode": "hybrid",
                     "hybrid_protocol": HYBRID_PROTOCOL, "cross_mode_iou": HYBRID_MASK_IOU,
                     "components": {"text": self.text.meta, "automatic": self.auto.meta if self.auto is not None else None},
                     "directed_only": directed_only}

    def cached_call(self, request, cache, stats):
        # Discovery-directed mapping only segments categories from Qwen.
        # Do not include scheduling flags in component prediction cache keys.
        request = dict(request)
        policy = request.pop("hybrid_auto_policy", "always")
        if policy not in {"always", "never"}:
            raise ValueError("invalid hybrid automatic supplement policy")
        calls = stats.get("model_calls",0)
        if request["classes"]:
            text = cached_sam_detection(self.text, request, cache, stats)
        else:
            text = {"detections": [], "raw_proposal_count": 0}
            stats["hybrid_text_skipped_views"] += 1
        text_fresh = stats.get("model_calls",0) > calls
        calls = stats.get("model_calls",0)
        if policy == "always":
            if self.auto is None:
                raise ValueError("discovery-directed detector cannot run automatic masks")
            auto = cached_sam_detection(self.auto, {**request, "classes": []}, cache, stats)
            stats["hybrid_auto_views"] += 1
        else:
            auto = {"detections": [], "raw_proposal_count": 0}
            stats["hybrid_auto_skipped_views"] += 1
        auto_fresh = stats.get("model_calls",0) > calls
        merged = hybrid_proposals(text, auto)
        merged["seconds"] = ((text.get("seconds",0.) if text_fresh else 0.)+
                             (auto.get("seconds",0.) if auto_fresh else 0.))
        for k,v in merged["hybrid_counts"].items():
            stats[k] = stats.get(k, 0)+v
        return merged

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self.text.close()
        finally:
            if self.auto is not None:
                self.auto.close()


def open_detector(settings, log, *, automatic=None, directed_only=False):
    weights = checkpoint(settings)
    if not weights.is_file():
        raise FileNotFoundError(f"{weights}; run scripts/download_models.sh --sam31-only")
    mode = segmentation_mode(settings) if automatic is None else ("automatic" if automatic else "text")
    python = settings.get("detector_python", ".sam31/bin/python")
    if mode == "hybrid":
        return HybridSAM31Worker(python, weights, log, directed_only=directed_only)
    return SAM31Worker(python, weights, log, automatic=mode == "automatic")


def _all_masks(response):
    return [*response.get("detections", []),
            *[{**row, "from_detection_cap": True} for row in response.get("max_detections_excluded", [])]]


def _mask_grid(row):
    size = HYBRID_MASK_GRID
    points = [(x*(size-1), y*(size-1)) for x,y in row["polygon"]]
    im = Image.new("1", (size,size))
    ImageDraw.Draw(im).polygon(points, fill=1)
    return np.asarray(im, dtype=bool)


def hybrid_proposals(text, auto):
    """Text masks anchor whole objects; auto masks add distinct discoveries.

    Do not discard small masks contained in a text mask: e.g. a pillow on a
    sofa may be a separate object. Cross-mode suppression requires high IoU,
    never only 2-D containment or proximity. All valid overflow masks retain
    their chance to pass the subsequent metric range filter.
    """
    trows, arows = _all_masks(text), _all_masks(auto)
    if any(r["category"] == UNLABELED for r in trows) or any(r["category"] != UNLABELED for r in arows):
        raise ValueError("SAM hybrid component response does not match its mode")
    anchors = [(r, _mask_grid(r)) for r in trows] if arows else []
    anchors = [(r,m,int(m.sum())) for r,m in anchors]
    # Keep semantic proposals as evidence, never as geometry-fusion class votes.
    kept = [{**{k:v for k,v in r.items() if k != "alternative_categories"},
             "proposal_hint":r["category"],
             "proposal_alternatives":[dict(a) for a in r.get("alternative_categories", [])],
             "category":UNLABELED, "proposal_source":"text"} for r in trows]
    suppressed = []
    for row in arows:
        m = _mask_grid(row)
        area = int(m.sum())
        best = (0., None)
        for anchor, am, aa in anchors:
            if not area or min(area,aa) < HYBRID_MASK_IOU*max(area,aa):
                continue
            overlap = int(np.count_nonzero(m & am))
            iou = overlap/max(1,area+aa-overlap)
            if iou > best[0]:
                best = (iou,anchor)
        if best[0] >= HYBRID_MASK_IOU:
            suppressed.append({**row,"proposal_source":"automatic","retained_proposal_hint":best[1]["category"],
                               "mask_iou":best[0],"suppression_reason":"hybrid_text_priority"})
        else:
            kept.append({**row,"proposal_source":"automatic"})
    return {"detections":kept,"class_agnostic":True,"hybrid_protocol":HYBRID_PROTOCOL,
            "raw_proposal_count":sum(r.get("raw_proposal_count",0) for r in (text,auto)),
            "invalid_masks":sum(r.get("invalid_masks",0) for r in (text,auto)),
            "low_confidence_excluded":sum(r.get("low_confidence_excluded",0) for r in (text,auto)),
            "seconds":sum(r.get("seconds",0.) for r in (text,auto)),
            "same_mask_suppressed":[*text.get("same_mask_suppressed",[]),*auto.get("same_mask_suppressed",[]),*suppressed],
            "max_detections_excluded":[],
            "hybrid_counts":{"hybrid_text_masks":len(trows),"hybrid_auto_masks":len(arows),
                             "hybrid_auto_duplicates":len(suppressed),"hybrid_auto_added":len(arows)-len(suppressed)}}


def sam_cache_entry(detector, request, cache):
    key = digest({"cache_protocol":"sam31_exact_image_v1","detector":detector.meta,
                  "parameters":{k:v for k,v in request.items() if k!="image"},
                  "image_sha256":file_digest(request["image"])})
    return key, cache / (key + ".json")


def cached_sam_detection(detector, request, cache, stats):
    """Reuse a successful response only for the same image, model and request."""
    if isinstance(detector, HybridSAM31Worker):
        return detector.cached_call(request, cache, stats)
    key, path = sam_cache_entry(detector, request, cache)
    try:
        stored = read_json(path)
        raw = stored["response"]
        if stored["key"] == key and stored["response_sha256"] == digest(raw):
            stats["cache_hits"] += 1
            return raw
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError):
        stats["cache_read_errors"] += 1
    stats["model_calls"] += 1
    raw = detector.call(request)
    for k,v in raw.get("inference_metrics",{}).items():
        if type(v) in (int,float):
            stats["sam_"+k]+=v
    try:
        write_json(path, {"key":key, "response_sha256":digest(raw), "response":raw})
    except OSError:
        stats["cache_write_errors"] += 1
    return raw


def prefetch_fixed_sam(detector, settings, paths, classes, cache, log, *, imgsz=IMAGE_SIZE):
    """Independent resident processes precompute exact fixed-image cache entries.

    Preserve the original ordered RGB-D admission and replacement decisions.
    Only pre-rendered selected images are queued; conditional simulator
    fallbacks still run in the original loop. No shared model/pipe per thread.
    """
    workers=settings.get("sam31_workers",1)
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("mapping.sam31_workers must be 1..4")
    if workers==1 or len(paths)<2:
        return {"workers":1,"enabled":False,"wall_seconds":0.0}
    started=perf_counter()
    # Identical image bytes and requests share one cache entry.
    unique={}
    for ref,path in paths.items():
        unique.setdefault(file_digest(path),(ref,str(path)))
    jobs=list(unique.values())
    workers=min(workers,len(jobs))
    def consume(worker, part):
        stats=Counter()
        errors=[]
        for ref,path in part:
            request={"image":path,"classes":list(classes),"imgsz":imgsz,
                     "hybrid_auto_policy":"never"}
            try:
                if isinstance(worker,HybridSAM31Worker):
                    # Same component request as Hybrid.cached_call; do not
                    # polygon-rasterize text-only results twice.
                    request.pop("hybrid_auto_policy")
                    cached_sam_detection(worker.text,request,cache,stats)
                else:
                    cached_sam_detection(worker,request,cache,stats)
                stats["completed"]+=1
            except (RuntimeError,ValueError,OSError,TimeoutError) as error:
                errors.append({"ref":ref,"error":type(error).__name__,"message":str(error)})
                # Leave failed and remaining jobs to ordinary ordered
                # processing; avoid repeated OOM/transport failures.
                break
        return stats,errors
    counts=Counter()
    failures=[]
    with ExitStack() as stack:
        pool=[detector]
        for i in range(1,workers):
            try:
                worker=stack.enter_context(open_detector(settings,
                    Path(log).with_name(f"detector-parallel-{i}.log"),directed_only=True))
            except (RuntimeError,OSError,TimeoutError) as error:
                failures.append({"worker":i,"phase":"startup","error":type(error).__name__,
                                 "message":str(error)})
                print(f"SAM parallel worker {i} unavailable; continuing with {len(pool)} workers",flush=True)
                break
            if worker.meta != detector.meta:
                raise RuntimeError("parallel SAM workers have different inference identities")
            pool.append(worker)
        load_seconds=perf_counter()-started
        # Sequentially warm each lazy text worker using its first real cache
        # miss. A successful warmup is a completed job, not extra inference.
        parts=[list(jobs[i::len(pool)]) for i in range(len(pool))]
        warm_started=perf_counter()
        warmed=0
        ready=[]
        for i,(worker,part) in enumerate(zip(pool,parts)):
            component=worker.text if isinstance(worker,HybridSAM31Worker) else worker
            if component.meta.get("inference_protocol")!="lazy_query_masks_v1":
                ready.append((worker,part))
                continue
            candidate=None
            for j,(ref,path) in enumerate(part):
                request={"image":path,"classes":list(classes),"imgsz":imgsz}
                if not isinstance(worker,HybridSAM31Worker):
                    request["hybrid_auto_policy"]="never"
                key,entry=sam_cache_entry(component,request,cache)
                try:
                    stored=read_json(entry)
                    hit=(stored["key"]==key and stored["response_sha256"]==digest(stored["response"]))
                except (OSError,ValueError,TypeError,KeyError):
                    hit=False
                if not hit:
                    candidate=j
                    break
            if candidate is not None:
                stats,errors=consume(worker,[part[candidate]])
                counts.update(stats)
                failures.extend({**e,"worker":i,"phase":"warmup"} for e in errors)
                if errors:
                    # Ordinary ordered admission retries unfinished jobs.
                    continue
                part.pop(candidate)
                warmed+=1
                try:
                    component.call({"control":"release_cuda_cache"})
                except (RuntimeError,ValueError,OSError,TimeoutError) as error:
                    failures.append({"worker":i,"phase":"warmup_release","error":type(error).__name__,
                                     "message":str(error)})
                    continue
            ready.append((worker,part))
        warm_seconds=perf_counter()-warm_started
        if ready:
            with ThreadPoolExecutor(max_workers=len(ready)) as executor:
                futures=[executor.submit(consume,w,part) for w,part in ready]
                for future in futures:
                    stats,errors=future.result()
                    counts.update(stats); failures.extend(errors)
    return {"workers":len(pool),"requested_workers":workers,"enabled":True,"unique_images":len(jobs),
            "worker_start_seconds":load_seconds,"wall_seconds":perf_counter()-started,
            "warmup_mode":"sequential_cache_miss","warmup_seconds":warm_seconds,
            "warmup_jobs":warmed,"parallel_workers":len(ready),
            "counts":dict(counts),"errors":failures}


def deduplicate(proposals, limit=MAX_DETECTIONS):
    """Keep the highest scoring mask for duplicate prompts or same-class parts.

    Cross-category masks require near-identical IoU; same-category masks can
    also be duplicates when one is contained in the other. Keep suppressed
    proposals for auditing, never merge solely on 2-D bbox proximity.
    """
    kept, suppressed = [], []
    for original, mask in sorted(proposals, key=lambda p: -p[0]["confidence"]):
        row = dict(original)
        area = np.count_nonzero(mask)
        if not area:
            continue
        duplicate = None
        for other, other_mask, other_area in kept:
            same_class = row["category"] == other["category"] and row["category"] != UNLABELED
            threshold = SAME_CLASS_MASK_IOU if same_class else SAME_MASK_IOU
            if not same_class and min(area, other_area) < threshold * max(area, other_area):
                continue
            intersection = np.count_nonzero(mask & other_mask)
            iou = intersection / (area + other_area - intersection)
            containment = intersection / min(area, other_area)
            if iou >= threshold or (same_class and containment >= SAME_CLASS_CONTAINMENT):
                duplicate = other
                reason = ("same_class_containment" if same_class and iou < threshold else
                          "same_class_iou" if same_class else "automatic_mask_iou" if row["category"] == UNLABELED else "cross_prompt_iou")
                break
        if duplicate is not None:
            if row["category"] != duplicate["category"]:
                duplicate.setdefault("alternative_categories", []).append(
                    {"category": row["category"], "confidence": row["confidence"]})
            suppressed.append({**row, "retained_category": duplicate["category"],
                               "suppression_reason": reason, "mask_iou": float(iou),
                               "mask_containment": float(containment)})
        else:
            kept.append((row, mask, area))
    rows = [row for row, _, _ in kept]
    overflow = rows[limit:]
    return rows[:limit], suppressed, overflow


class SAM31Detector:
    def __init__(self, weights):
        path = Path(weights).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{path}; run scripts/download_models.sh --sam31-only")
        if path.name != CHECKPOINT:
            raise ValueError(f"SAM 3.1 requires {CHECKPOINT}, not a SAM 3 or YOLO checkpoint")
        weights_file = file_metadata(path)
        import ultralytics
        if ultralytics.__version__ != "8.4.226":
            raise RuntimeError("lazy SAM masks require the pinned ultralytics==8.4.226")
        from .sam31_lazy import LazySAM3SemanticPredictor

        self.predictor = LazySAM3SemanticPredictor(overrides={
            "model": str(path), "task": "segment", "mode": "predict",
            "imgsz": IMAGE_SIZE, "conf": CONFIDENCE, "device": 0,
            "quantize": 16, "save": False, "verbose": False,
            "agnostic_nms": False,
        })
        # Fail at worker startup if the checkpoint cannot actually be loaded.
        self.predictor.setup_model()
        self.prompt_batch_size=int(os.environ.get("SAM31_PROMPT_BATCH",PROMPT_BATCH_SIZE))
        if self.prompt_batch_size not in (8,16,32):
            raise ValueError("SAM31_PROMPT_BATCH must be 8, 16 or 32")
        # 32 is an explicitly requested memory/throughput experiment; 16 is
        # the upstream limit. One grounding pass per batch is required.
        self.predictor.model.max_text_batch=self.prompt_batch_size
        self.meta = {
            "backend": "sam31", "weights": str(path),
            "weights_file": weights_file, "ultralytics": ultralytics.__version__,
            "prompt_free": False, "imgsz": IMAGE_SIZE, "confidence_threshold": CONFIDENCE,
            "prompt_batch_size": self.prompt_batch_size, "max_detections": MAX_DETECTIONS,
            "cross_prompt_mask_iou": SAME_MASK_IOU,
            "same_class_mask_iou": SAME_CLASS_MASK_IOU,
            "same_class_mask_containment": SAME_CLASS_CONTAINMENT, "precision": "fp16",
            "tracking": False, "interface": "SAM3SemanticPredictor",
            "inference_protocol": "lazy_query_masks_v1",
            "spatial_encoder_attention": "sdpa_without_weights",
        }

    def infer(self, request):
        if request == {"control": "release_cuda_cache"}:
            from torch import cuda
            cuda.empty_cache()
            return {"control": "release_cuda_cache"}
        classes = request.get("classes")
        if (not isinstance(classes, list) or not classes or
                any(not isinstance(c, str) or not c.strip() for c in classes) or
                len(set(classes)) != len(classes)):
            raise ValueError("SAM 3.1 requires explicit unique, nonempty text prompts")
        if request.get("imgsz", IMAGE_SIZE) != IMAGE_SIZE:
            raise ValueError(f"SAM 3.1 uses its native {IMAGE_SIZE}-pixel input")
        proposals = []
        invalid_masks = 0
        low_confidence_excluded = 0
        started = perf_counter()
        metrics = Counter()
        self.predictor.reset_image()
        try:
            t=perf_counter()
            self.predictor.set_image(str(request["image"]))
            metrics["image_setup_seconds"]=perf_counter()-t
            batch_size=getattr(self,"prompt_batch_size",PROMPT_BATCH_SIZE)
            for start in range(0, len(classes), batch_size):
                prompts = classes[start:start + batch_size]
                t=perf_counter()
                results = self.predictor(text=prompts)
                metrics["prompt_wall_seconds"]+=perf_counter()-t
                metrics["prompt_batches"]+=1
                metrics.update(getattr(self.predictor,"batch_stats",{}))
                if len(results) != 1:
                    raise ValueError("expected one SAM result per input image")
                image = results[0]
                if len(image.boxes) == 0:
                    continue
                if image.masks is None:
                    raise ValueError("SAM returned boxes without instance masks")
                # Ultralytics class indices are LOCAL to each batch of text prompts.
                polygons = image.masks.xyn
                masks = image.masks.data.cpu().numpy().astype(bool, copy=False)
                if len(image.boxes) != len(polygons) or len(polygons) != len(masks):
                    raise ValueError("SAM boxes and masks are not aligned")
                for box, poly, mask in zip(image.boxes, polygons, masks):
                    idx = int(box.cls.item())
                    if not 0 <= idx < len(prompts) or image.names[idx] != prompts[idx]:
                        raise ValueError("SAM result class does not match the prompt batch")
                    score = float(box.conf.item())
                    if not isfinite(score):
                        raise ValueError("non-finite SAM confidence")
                    if score < CONFIDENCE:
                        low_confidence_excluded += 1
                        continue
                    if len(poly) < 3 or not np.isfinite(poly).all() or not mask.any():
                        invalid_masks += 1
                        continue
                    proposals.append(({"category": prompts[idx], "confidence": score,
                                       "polygon": np.clip(poly, 0, 1).tolist()}, mask))
        finally:
            self.predictor.reset_image()
        t=perf_counter()
        detections, suppressed, overflow = deduplicate(proposals)
        metrics["deduplicate_seconds"]=perf_counter()-t
        return {"detections": detections, "raw_proposal_count": len(proposals) + invalid_masks + low_confidence_excluded,
                "inference_metrics":dict(metrics),
                "memory_metrics":getattr(self.predictor,"memory_metrics",lambda:{})(),
                "invalid_masks": invalid_masks, "low_confidence_excluded": low_confidence_excluded,
                "seconds": perf_counter() - started,
                "same_mask_suppressed": suppressed, "max_detections_excluded": overflow}


class SAM31AutomaticDetector:
    """Class-agnostic mask proposals via the SAM3 visual predictor's point grid."""
    def __init__(self, weights):
        import ultralytics
        from ultralytics.models.sam.predict import SAM3Predictor

        path = Path(weights).resolve()
        if path.name != CHECKPOINT or not path.is_file():
            raise ValueError(f"expected existing {CHECKPOINT}")
        weights_file = file_metadata(path)
        self.predictor = SAM3Predictor(overrides={
            "model": str(path), "task": "segment", "mode": "predict",
            "imgsz": IMAGE_SIZE, "device": 0, "quantize": 16,
            "save": False, "verbose": False,
        })
        self.predictor.setup_model()
        self.meta = {"backend": "sam31", "prompt_free": True,
                     "interface": "SAM3Predictor.generate", "weights": str(path),
                     "weights_file": weights_file, "ultralytics": ultralytics.__version__,
                     "imgsz": IMAGE_SIZE, "points_stride": 32, "crop_n_layers": 0,
                     "max_detections": MAX_DETECTIONS, "mask_iou": SAME_MASK_IOU}

    def infer(self, request):
        if request.get("classes") or request.get("imgsz", IMAGE_SIZE) != IMAGE_SIZE:
            raise ValueError("automatic SAM 3.1 accepts images, not text classes")
        started = perf_counter()
        self.predictor.reset_image()
        try:
            results = self.predictor(source=str(request["image"]), points_stride=32,
                                     crop_n_layers=0)
            if len(results) != 1:
                raise ValueError("expected one SAM result per input image")
            image = results[0]
            proposals, invalid = [], 0
            if len(image.boxes):
                if image.masks is None:
                    raise ValueError("SAM returned boxes without masks")
                masks = image.masks.data.cpu().numpy().astype(bool, copy=False)
                polygons = image.masks.xyn
                if not len(masks) == len(polygons) == len(image.boxes):
                    raise ValueError("SAM boxes and masks are not aligned")
                for box, poly, mask in zip(image.boxes, polygons, masks):
                    score = float(box.conf.item())
                    if not isfinite(score) or len(poly) < 3 or not np.isfinite(poly).all() or not mask.any():
                        invalid += 1
                        continue
                    proposals.append(({"category": UNLABELED, "confidence": score,
                                       "polygon": np.clip(poly, 0, 1).tolist()}, mask))
        finally:
            self.predictor.reset_image()
        detections, suppressed, overflow = deduplicate(proposals)
        return {"detections": detections, "raw_proposal_count": len(proposals)+invalid,
                "invalid_masks": invalid, "low_confidence_excluded": 0,
                "seconds": perf_counter()-started, "same_mask_suppressed": suppressed,
                "max_detections_excluded": overflow, "class_agnostic": True}
