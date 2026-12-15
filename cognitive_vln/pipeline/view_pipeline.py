"""Ordered, bounded CPU admission overlapping one resident SAM producer.

The caller owns detector/cache operations and audit publication. The worker
owns one view's World.detect at a time; no concurrent mutation of World and
no early graph fusion. A single pending view bounds depth/mask memory.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter

from PIL import Image


def admit_view(world, response, ref, depth, camera, image, *, calibrated=False, **kwargs):
    """Use the exact existing admission operation, not an approximate filter."""
    if callable(depth):
        depth = depth()
    before = len(world.entities)
    with Image.open(image) as rgb:
        rgb_size = rgb.size
    if calibrated:
        import numpy as np
        # Habitat RGB/depth share pinhole pose and FOV. Native RGB-D is
        # registered at its original resolution. Reject incompatible geometry.
        if np.asarray(depth).squeeze().shape!=(camera["height"],camera["width"]):
            raise ValueError("depth shape differs from camera calibration")
        if rgb_size[0]*camera["height"]!=rgb_size[1]*camera["width"]:
            raise ValueError("RGB/depth aspect ratios differ; explicit registration required")
        if not np.isfinite([camera[k] for k in ("fx","fy","cx","cy")]).all() or min(camera["fx"],camera["fy"])<=0:
            raise ValueError("invalid RGB-D intrinsics")
    seen=getattr(world,"_admitted_raw_masks",None)
    if seen is None:
        seen=world._admitted_raw_masks=set()
    unique=[];keys=set()
    for item in response["detections"]:
        raw=item.get("raw_mask_id")
        if raw:
            key=(ref,raw)
            if key in seen or key in keys:continue
            keys.add(key)
        unique.append(item)
    result = world.detect({**response,"detections":unique}, ref, depth, camera, None, rgb_size=rgb_size, **kwargs)
    seen.update(keys)
    return result, len(world.entities) - before


class OrderedViewPipeline:
    """One CPU future, committed in original view order by the caller.

    The producer may run SAM for the next view while the pending CPU task
    executes. Call drain before submitting the next view, inspecting World,
    or publishing an event that must follow the preceding view's audit.
    """

    def __init__(self, commit, *, on_error=None, enabled=True):
        self.commit = commit
        self.on_error = on_error
        if type(enabled) is not bool:
            raise ValueError("mapping.sam31_pipeline must be a boolean")
        self.enabled = enabled
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd-admission") if enabled else None
        self.pending = None
        self.started = perf_counter()
        self.submitted = self.completed = self.failed = 0
        self.cpu_seconds = self.wait_seconds = self.commit_seconds = 0.

    @property
    def context(self):
        return self.pending[0] if self.pending is not None else None

    def _work(self, fn):
        started = perf_counter()
        try:
            return fn()
        finally:
            self.cpu_seconds += perf_counter() - started

    def submit(self, context, fn):
        if self.pending is not None:
            raise RuntimeError("drain the pending view before submitting another")
        self.submitted += 1
        if self.executor is not None:
            future = self.executor.submit(self._work, fn)
        else:
            future = Future()
            try:
                future.set_result(self._work(fn))
            except BaseException as error:
                future.set_exception(error)
        self.pending = (context, future)
        if self.executor is None:
            self.drain()

    def drain(self):
        if self.pending is None:
            return
        context, future = self.pending
        self.pending = None
        started = perf_counter()
        try:
            try:
                result = future.result()
            finally:
                self.wait_seconds += perf_counter() - started
            started = perf_counter()
            try:
                self.commit(context, result)
            finally:
                self.commit_seconds += perf_counter() - started
        except Exception as error:
            self.failed += 1
            if self.on_error is None:
                raise
            self.on_error(context, error)
        else:
            self.completed += 1

    def report(self):
        if self.pending is not None:
            raise RuntimeError("pipeline report requires drained admission")
        return {"enabled": self.enabled, "submitted": self.submitted,
                "completed": self.completed, "failed": self.failed,
                "max_pending_views": 1, "cpu_admission_seconds": self.cpu_seconds,
                "cpu_wait_seconds": self.wait_seconds if self.enabled else self.cpu_seconds,
                "ordered_commit_seconds": self.commit_seconds,
                "overlapped_cpu_seconds_estimate": max(0., self.cpu_seconds-self.wait_seconds) if self.enabled else 0.,
                "wall_seconds": perf_counter()-self.started}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.drain()
            elif self.pending is not None:
                self.pending[1].cancel()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
