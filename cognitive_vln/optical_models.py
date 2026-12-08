"""Resident adapters to official EBLNet and D3RoMa inference implementations.

No material classification heuristic and no synthesized geometry fallback.
Workers have separate environments because the upstream dependencies differ.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _settings(path):
    cfg = json.loads(Path(path).read_text())
    repo, weights = Path(cfg["repo"]), Path(cfg["weights"])
    if not repo.is_dir() or not weights.exists():
        raise FileNotFoundError(f"Missing official model checkout or checkpoint: {repo}, {weights}")
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    return cfg, weights


class OpticalSegmentation:
    """EBLNet, binary material segmentation, 3DRef-All checkpoint.

    Architecture and input settings must match the supplied trained checkpoint.
    Strict state loading avoids silently evaluating randomly initialized layers.
    """
    def __init__(self, path):
        cfg, weights = _settings(path)
        import torch
        from torchvision import transforms
        from network import EBLNet
        from config import assert_and_infer_cfg
        from types import SimpleNamespace

        if not torch.cuda.is_available():
            raise RuntimeError("optical segmentation requires CUDA")
        # Same single-scale, unflipped whole-image inference as official GDD eval.
        assert_and_infer_cfg(SimpleNamespace(syncbn=False, dist_bn=False, fixed_aspp_pool=False,
                                            apex=False, arch="network.EBLNet.EBLNet_resnext101_os8"), train_mode=False)
        arch = cfg.get("arch","EBLNet_resnext101_os8")
        if arch not in {"EBLNet_resnet50_os8","EBLNet_resnet50_os16",
                        "EBLNet_resnet101_os8","EBLNet_resnext101_os8"}:
            raise ValueError("unsupported official EBLNet architecture")
        model = getattr(EBLNet,arch)(num_classes=2, criterion=None,
            num_cascade=cfg["num_cascade"], num_points=cfg["num_points"], threshold=cfg["threshold"])
        checkpoint = torch.load(str(weights), map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict({k.removeprefix("module."): v for k,v in state.items()}, strict=True)
        self.model = model.cuda().eval()
        self.torch = torch
        self.resize = cfg["image_size"]
        self.transform = transforms.Compose([transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.meta = {"model": "EBLNet", "training_dataset": "3DRef-All",
                     "weights": str(weights), "weight_bytes": weights.stat().st_size,
                     "modified_ns": weights.stat().st_mtime_ns, "image_size": self.resize,
                     "foreground": "transparent_or_reflective_material", "device": "cuda",
                     "arch": arch, "repo": cfg["repo"], "num_cascade":cfg["num_cascade"],
                     "num_points":cfg["num_points"],"threshold":cfg["threshold"]}

    def infer(self, request):
        import cv2
        from time import perf_counter
        t = perf_counter()
        with Image.open(request["image"]) as im:
            rgb = im.convert("RGB").resize((self.resize,self.resize), Image.Resampling.BILINEAR)
        with self.torch.inference_mode():
            logits = self.model(self.transform(rgb).unsqueeze(0).cuda())
            probabilities = logits.softmax(dim=1)[0,1].cpu().numpy()
            foreground = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        h,w = request["depth_shape"]
        # Categorical mask is nearest-neighbor resampled to the actual depth grid.
        fg = cv2.resize(foreground,(w,h),interpolation=cv2.INTER_NEAREST)
        scores = cv2.resize(probabilities,(w,h),interpolation=cv2.INTER_LINEAR)
        count, labels = cv2.connectedComponents(fg, connectivity=8)
        regions = []
        for idx in range(1,count):
            mask = (labels == idx).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours,key=cv2.contourArea).reshape(-1,2)
            if len(contour)<3:
                continue
            regions.append({"component":idx,
                "polygon": (contour / np.array([max(1,w-1),max(1,h-1)])).tolist(),
                "confidence":float(scores[mask.astype(bool)].mean()),
                "pixels": int(mask.sum())})
        np.save(request["mask_output"], labels, allow_pickle=False)
        return {"regions":regions, "seconds":perf_counter()-t, "foreground_pixels":int(fg.sum())}


class OpticalDepth:
    """Official RGB+raw D3RoMa, metric z depth; no stereo fabrication."""
    def __init__(self, path):
        cfg, weights = _settings(path)
        import torch
        from inference import D3RoMa
        from utils.camera import Realsense

        if not torch.cuda.is_available():
            raise RuntimeError("optical depth restoration requires CUDA")
        self.camera = Realsense.default_sim(min_depth=.2,max_depth=5.)
        self.model = D3RoMa(["task=eval_ldm_mixed_rgb+raw",
            f"task.resume_pretrained={weights}", "task.image_size=[360,640]",
            "task.eval_num_batch=1", "task.eval_batch_size=1", "task.num_inference_rounds=1",
            "task.num_inference_timesteps=10", "task.num_intermediate_images=5",
            "task.write_pcd=false"], self.camera, variant="rgb+raw")
        files = [p for p in weights.rglob("*") if p.is_file()]
        self.meta = {"model":"D3RoMa", "variant":"rgb+raw", "weights":str(weights),
            "weight_files":{str(p.relative_to(weights)):{"bytes":p.stat().st_size,
                             "modified_ns":p.stat().st_mtime_ns} for p in files},
            "output":"metric_z_depth_m", "steps":10, "device":"cuda",
            "repo":cfg["repo"],"input_shape":[360,640],
            "virtual_baseline_m":float(self.camera.baseline)}

    def infer(self, request):
        import cv2
        from time import perf_counter
        t = perf_counter()
        raw = np.load(request["raw_depth"],allow_pickle=False).astype(np.float32)
        h,w = raw.shape
        # The project's RGB/depth cameras are aligned; preserve the actual
        # camera's intrinsics under the official input resize.
        camera = request["camera"]
        mh,mw = self.camera.resolution
        intrinsic = np.array([camera["fx"]*mw/w,camera["fy"]*mh/h,
                              camera["cx"]*mw/w,camera["cy"]*mh/h])
        self.camera.intrinsics["depth"] = intrinsic/self.camera.scale
        self.camera.intrinsics["color"] = intrinsic/self.camera.scale
        raw = np.where(np.isfinite(raw)&(raw>0),raw,0).astype(np.float32)
        raw = cv2.resize(raw,(mw,mh),interpolation=cv2.INTER_NEAREST)
        with Image.open(request["image"]) as im:
            rgb = np.asarray(im.convert("RGB").resize((mw,mh),Image.Resampling.BILINEAR))
        restored = np.asarray(self.model.infer_with_rgb_raw(rgb,raw),dtype=np.float32).squeeze()
        if restored.shape != (mh,mw):
            raise ValueError(f"unexpected D3RoMa depth shape {restored.shape}")
        result = cv2.resize(restored,(w,h),interpolation=cv2.INTER_NEAREST)
        np.save(request["depth_output"],result,allow_pickle=False)
        return {"seconds":perf_counter()-t}
