"""Standalone encoder subprocess in the offline model Python environment."""
import json
from pathlib import Path
import sys

from PIL import Image


def crops(item):
    with Image.open(item["path"]) as source:
        im = source.convert("RGB")
    x, y, r, b = item["box"]
    for scale in (0., .1, .2):
        dx, dy = round((r-x)*scale), round((b-y)*scale)
        yield im.crop((max(0, x-dx), max(0, y-dy), min(im.width, r+dx), min(im.height, b+dy)))


def main(job):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoProcessor
    from huggingface_hub import snapshot_download

    args = json.loads(job.read_text())
    model = Path(args["model"])
    if not model.is_dir():
        model = Path(snapshot_download(args["model"], allow_patterns=[
            "*.json", "*.safetensors", "*.model", "*.txt"]))
    weights = {f.name: [f.stat().st_size, f.stat().st_mtime_ns]
               for f in model.glob("*.safetensors")}
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    encoder = AutoModel.from_pretrained(model, local_files_only=True,
                                        dtype=torch.bfloat16).to("cuda").eval()
    def pooled(result):
        return getattr(result, "pooler_output", result).float().cpu().numpy()

    with torch.inference_mode():
        batch = args["batch"]
        labels = ["This is a photo of a " + name + "." for name in args["labels"]]
        embeddings = []
        for i in range(0, len(labels), batch):
            tokens = processor(text=labels[i:i+batch], padding="max_length",
                               truncation=True, max_length=64, return_tensors="pt")
            embeddings.append(pooled(encoder.get_text_features(**tokens.to("cuda"))))
        def encode(images):
            pixels = processor(images=images, return_tensors="pt")["pixel_values"]
            return pooled(encoder.get_image_features(pixel_values=pixels.to("cuda", torch.bfloat16)))

        images, features = [], []
        for views in args["views"].values():
            for item in views.values():
                for image in crops(item):
                    images.append(image)
                    if len(images) == batch:
                        features.append(encode(images))
                        images.clear()
        if images:
            features.append(encode(images))
        text = np.concatenate(embeddings)
        np.savez(job.with_suffix(".npz"), text=text, weights=json.dumps(weights),
                 features=np.concatenate(features).reshape(-1, 3, text.shape[-1]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
