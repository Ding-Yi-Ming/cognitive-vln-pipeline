"""Opt-in parallel material-risk reconstruction, isolated from measured SAM RGB-D."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..io import append_jsonl, read_json, write_json
from ..worker import ModelWorker

PROTOCOL = "independent_optical_landmarks_v2"
TRIGGER_POLICY = "sam_core_2d_proposal_before_depth_admission_v1"
GEOMETRY_SOURCE = "optical_model_restored_depth"


class OpticalBranchFailure(Exception):
    """Not a SAM per-view error; abort rather than silently skip optical work."""


def enabled(mapping):
    value = mapping.get("optical_branch", {}).get("enabled", False)
    if type(value) is not bool:
        raise ValueError("mapping.optical_branch.enabled must be boolean")
    return value


def validate_config(mapping, config, independent, *, no_detector=False):
    if not enabled(mapping):
        return
    if no_detector or not independent:
        raise ValueError("optical_branch requires independent instance labeling and the SAM mapping pass")
    if config.get("instance_labeling", {}).get("strategy") != "landmark":
        raise ValueError("optical_branch requires the landmark Qwen/GPT review strategy")
    from ..sam31_detector import segmentation_mode
    if segmentation_mode(mapping) != "hybrid":
        raise ValueError("SAM-triggered optical_branch requires hybrid SAM with semantic text proposals")


def sam_core_hints(response):
    """Core hypotheses from valid 2D SAM proposals, not confirmed semantics.

    The mapping response already includes display-cap overflow. Hybrid SAM
    carries category hints on class-agnostic masks, and preserves alternatives
    from same-mask suppression. Do not wait for measured-depth admission:
    a glass/mirror mask may have invalid depth, exactly why this branch exists.
    """
    from ..v2.landmark_tiers import is_core_review_category

    hints = set()
    for row in response.get("detections", []):
        labels = [row.get("category"), row.get("raw_category"), row.get("proposal_hint")]
        for key in ("proposal_alternatives", "alternative_categories"):
            labels.extend(a.get("category") for a in row.get(key, []) if isinstance(a, dict))
        hints.update(label for label in labels if isinstance(label, str) and is_core_review_category(label))
    return sorted(hints)


class OpticalBranch:
    """One pending view, two resident upstream workers, private World.

    No shared mutable geometry or measured sensor file is modified. Fail closed
    on a worker error rather than silently claiming the branch was executed.
    """
    def __init__(self, scene, mapping, sensors, output, *, worker_factory=ModelWorker, world_factory=None):
        if world_factory is None:
            from .world import World
            world_factory = World
        self.world = world_factory(scene, mapping, sensors)
        self.world.entity_id_prefix = "optical_s"
        self.root = Path(output).resolve()/"optical_branch"
        self.root.mkdir(parents=True,exist_ok=True)
        self.log = self.root/"views.jsonl"
        self.log.write_text("",encoding="utf-8")
        self.trigger_log = self.root/"triggers.jsonl"
        self.trigger_log.write_text("",encoding="utf-8")
        self.cfg = mapping["optical_branch"]
        self.factory = worker_factory
        self.stack = ExitStack()
        self.pending = None
        self.images = {}
        self.records = []
        self.refs = set()
        self.considered_refs = set()
        self.started = perf_counter()
        self.models = {}
        self.finished = False

    def __enter__(self):
        try:
            self.workdir = Path(self.stack.enter_context(TemporaryDirectory(prefix="optical-",dir=self.root)))
            for role in ("segmentation","depth"):
                cfg = deepcopy(self.cfg[role])
                python = Path(cfg.pop("python")).resolve()
                for key in ("repo","weights"):
                    cfg[key] = str(Path(cfg[key]).resolve())
                path = self.root/f"{role}-config.json"
                write_json(path,cfg)
                worker = self.stack.enter_context(self.factory(python,
                    f"optical-{role}",path,self.root/f"{role}.log",timeout=self.cfg.get("timeout_s",900)))
                setattr(self,role,worker)
                self.models[role] = worker.meta
            self.executor = self.stack.enter_context(ThreadPoolExecutor(max_workers=1,thread_name_prefix="optical-view"))
            write_json(self.root/"models.json",self.models)
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self,*exc):
        self.stack.__exit__(*exc)

    def submit(self, ref, image, depth, camera, *, sam_response):
        """One decision per SAM view; enqueue the whole RGB-D view if eligible."""
        if self.finished:
            raise RuntimeError("optical geometry already frozen")
        if ref in self.considered_refs:
            raise OpticalBranchFailure(f"repeated optical trigger decision {ref}")
        self.considered_refs.add(ref)
        hints = sam_core_hints(sam_response)
        if not hints:
            append_jsonl(self.trigger_log,{"view":ref,"status":"skipped_no_core",
                                          "core_hints":[],"policy":TRIGGER_POLICY})
            return False
        # Bounded backpressure: a slow optical worker may lag SAM by one view.
        # Skipped views never wait for the optical worker.
        self.drain()
        self.refs.add(ref)
        image = str(Path(image).resolve())
        self.images[ref] = image
        self.pending = (ref,self.executor.submit(self._view,ref,image,depth,camera))
        append_jsonl(self.trigger_log,{"view":ref,"status":"submitted",
                                      "core_hints":hints,"policy":TRIGGER_POLICY})
        return True

    def drain(self):
        if self.pending is None:
            return
        ref,future = self.pending
        self.pending = None
        try:
            row = future.result()
        except Exception as exc:
            append_jsonl(self.log,{"view":ref,"status":"failed","error":str(exc)})
            raise OpticalBranchFailure(f"optical branch failed at {ref}; inspect {self.root}") from exc
        self.records.append(row)
        append_jsonl(self.log,row)

    def _view(self,ref,image,depth,camera):
        from PIL import Image
        from ..sam31_detector import UNLABELED
        t = perf_counter()
        depth = np.asarray(depth() if callable(depth) else depth).squeeze()
        if depth.ndim != 2 or depth.shape != (camera["height"],camera["width"]):
            raise ValueError("unaligned optical depth and camera intrinsics")
        with Image.open(image) as rgb:
            size=rgb.size
        if size[0]*camera["height"] != size[1]*camera["width"]:
            raise ValueError("optical RGB/depth aspect mismatch")
        raw_file = self.workdir/"raw.npy"
        label_file = self.workdir/"labels.npy"
        restored_file = self.workdir/"restored.npy"
        seg = self.segmentation.call({"image":image,"depth_shape":list(depth.shape),
                                      "mask_output":str(label_file)})
        regions = seg["regions"]
        row = {"view":ref,"rgb_path":image,"rgb_size":list(size),"regions":len(regions),"foreground_pixels":seg["foreground_pixels"],
               "segmentation_seconds":seg["seconds"],"depth_calls":0,"accepted":0,"rejected":[]}
        if not regions:
            row.update(status="no_risk_regions",wall_seconds=perf_counter()-t)
            return row
        labels = np.load(label_file,allow_pickle=False)
        if labels.shape != depth.shape:
            raise ValueError("optical mask is not aligned with sensor")
        np.save(raw_file,depth,allow_pickle=False)
        result = self.depth.call({"image":image,"raw_depth":str(raw_file),"camera":camera,
                                  "depth_output":str(restored_file)})
        restored = np.load(restored_file,allow_pickle=False)
        if restored.shape != depth.shape:
            raise ValueError("restored optical depth is not aligned with sensor")
        row.update(depth_calls=1,depth_seconds=result["seconds"])
        # Durable diagnostic data: only restored depth inside learned material
        # regions. No write to original RGB-D and no full-frame predicted map.
        artifact=self.root/"risk_views"/f"{len(self.records):06d}.npz"
        artifact.parent.mkdir(exist_ok=True)
        np.savez_compressed(artifact, labels=labels,
            depth=np.where((labels>0)&np.isfinite(restored),restored,0).astype(np.float32))
        row["artifact"]=str(artifact.relative_to(self.root))
        row["proposals"]=regions
        for region in regions:
            mask = labels == region["component"]
            if not mask.any() or int(mask.sum()) != region["pixels"]:
                raise ValueError("optical component mask disagrees with segmentation manifest")
            # Use the exact learned component, including holes. Nothing outside
            # it is admitted, including D3RoMa predictions for normal surfaces.
            proposal = {"category":UNLABELED,"polygon":region["polygon"],
                "confidence":region["confidence"],"pixel_mask":mask,
                "geometry_source":GEOMETRY_SOURCE,"optical_component":region["component"]}
            report = self.world.detect({"detections":[proposal]},ref,restored,camera,None,rgb_size=size)
            row["accepted"]+=len(report["accepted_categories"])
            row["rejected"].extend(report["rejected"])
        row.update(status="processed",wall_seconds=perf_counter()-t)
        return row

    def freeze(self, config, identity):
        from .mask_graph_fusion import consolidate_mask_graph
        from ..v3.instance_labeler import freeze_instances
        self.drain()
        self.finished = True
        # Exit the resident model environments before Qwen/GPT review.
        self.stack.close()
        audit = consolidate_mask_graph(self.world.entities,self.world.object_policy)
        for row in self.world.entities.values():
            row["geometry_source"] = GEOMETRY_SOURCE
        write_json(self.root/"spatial-merge-audit.json",audit)
        report = {"protocol":PROTOCOL,"enabled":True,"status":"geometry_frozen",
            "models":self.models,"trigger_policy":TRIGGER_POLICY,
            "sam_views_considered":len(self.considered_refs),
            "selected_views":len(self.refs),
            "skipped_no_core_views":len(self.considered_refs-self.refs),
            "risk_views":sum(r["depth_calls"] for r in self.records),
            "components":sum(r["regions"] for r in self.records),
            "admitted":sum(r["accepted"] for r in self.records),
            "fused_instances":len(self.world.entities),"wall_seconds":perf_counter()-self.started}
        write_json(self.root/"summary.json",report)
        # Do not reproject from the raw-depth view catalog: that would undo
        # the correction. The visual sheets use the original RGB only.
        path = freeze_instances(self.world.entities,self.images.__getitem__,
            self.root,config,identity=identity,metadata={"optical_branch":PROTOCOL,
            "geometry_source":GEOMETRY_SOURCE,"object_policy":self.world.object_policy,
            "spatial_audit":audit,"refs":sorted(self.refs),"trigger_policy":TRIGGER_POLICY,
            "sam_refs_considered":sorted(self.considered_refs),"report":report})
        return {"protocol":PROTOCOL,"path":"optical_branch/"+path.name}


def frozen_optical_path(normal_path, manifest, requested):
    entry = manifest.get("metadata",{}).get("optical_branch")
    if requested and not entry:
        raise ValueError("optical branch requested but frozen SAM artifact lacks optical geometry; rerun geometry")
    if not requested:
        return None
    if entry != {"protocol":PROTOCOL,"path":"optical_branch/frozen_instances.json"}:
        raise ValueError("optical frozen artifact predates or differs from the SAM-core trigger policy; rerun geometry")
    return Path(normal_path).resolve().parent/entry["path"]


def publish_candidates(normal, candidates, *, core=None, trusted=None, covered=None):
    """Only append verified missing core objects. Never modify a normal row."""
    if core is None or trusted is None:
        from ..v2.landmark_tiers import is_core_review_category, gpt_visual_confirmation, local_visual_confirmation
        core = core or is_core_review_category
        def confirmed(r):
            # World rows retain sensor status ("observed"); semantic status
            # belongs to the independent annotation until map export.
            ann=r.get("vlm_annotation",{})
            semantic={**r,"status":ann.get("status",r.get("status")),
                      "review_evidence":ann.get("evidence_refs",r.get("review_evidence"))}
            return gpt_visual_confirmation(semantic) or local_visual_confirmation(semantic)
        trusted = trusted or confirmed
    if covered is None:
        from ..v3.cross_category_review import covered_recovery
        covered = covered_recovery
    prior = {eid:(row,row["category"]) for eid,row in normal.items() if trusted(row)}
    report = {"published":[],"non_core":[],"unverified":[],"covered":[]}
    for eid,row in sorted(candidates.items()):
        if eid in normal or not eid.startswith("optical_s"):
            raise ValueError("optical instance ID conflicts with the main branch")
        ann = row.get("vlm_annotation",{})
        if not core(row["category"]):
            report["non_core"].append(eid)
        elif (ann.get("status")!="confirmed" or row.get("gpt_object_review")!="confirmed" or ann.get("review_stage")!="gpt"
              or ann.get("requires_external_review") or ann.get("issues") or ann.get("suspect_refs")
              or not ann.get("evidence_refs") or not set(ann["evidence_refs"]) <= set(row.get("views",[]))):
            report["unverified"].append(eid)
        else:
            matches = covered(eid,row,prior,[row["category"]],set())
            if matches:
                report["covered"].append({"id":eid,"normal_ids":matches})
                continue
            row["geometry_source"] = GEOMETRY_SOURCE
            normal[eid] = row
            report["published"].append(eid)
    return report


def review_and_publish(normal, path, output, config, identity, **worker):
    from types import SimpleNamespace
    from ..v3.instance_labeler import load_frozen, label_world
    frozen = load_frozen(path,identity=identity)
    meta = frozen["metadata"]
    if (meta.get("optical_branch")!=PROTOCOL or meta.get("geometry_source")!=GEOMETRY_SOURCE
            or meta.get("trigger_policy")!=TRIGGER_POLICY or meta.get("object_policy")!=normal.object_policy):
        raise ValueError("invalid or incompatible frozen optical geometry")
    output = Path(output)/"optical_branch"
    output.mkdir(parents=True,exist_ok=True)
    world = SimpleNamespace(entities={})
    # Optical candidates must get independent GPT review, even when the
    # ordinary replay is a local-Qwen-only experiment.
    optical_config = deepcopy(config)
    optical_config.setdefault("instance_labeling",{})["landmark_gpt_review"] = True
    summary = label_world(world,path,output/"instance_labels",optical_config,identity=identity,**worker) if frozen["instances"] else {}
    report = {**meta["report"],"status":summary.get("gpt_status","no_instances"),"frozen_instances":str(path),
              "labeling":summary,**publish_candidates(normal.entities,world.entities)}
    write_json(output/"summary.json",report)
    return report
