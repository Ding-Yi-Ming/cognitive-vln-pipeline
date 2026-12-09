"""DART-style lazy masks using the pinned Ultralytics SAM3 model.

All text prompts still run the original grounding encoder/decoder. Apply
the original score and box NMS before the mask head, which has independent
prompt and query axes. No presence threshold, class pruning or new weights.
"""
from collections import OrderedDict
from functools import partial
from types import MethodType
from time import perf_counter

import torch
from torchvision.ops import batched_nms
from ultralytics.models.sam import SAM3SemanticPredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops


def selected_queries(out, confidence, iou, agnostic=False):
    # Match SAM3SemanticPredictor.postprocess, including the score dtype and
    # order. Keep source (prompt, query) indices through the same box NMS.
    scores = (out["pred_logits"].sigmoid() *
              out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
    classes = torch.arange(scores.shape[0], dtype=scores.dtype,
                           device=scores.device)[:, None].expand_as(scores)
    boxes = torch.cat([out["pred_boxes"], scores[..., None], classes[..., None]], -1)
    keep = scores > confidence
    pairs = keep.nonzero()
    boxes = boxes[keep]
    boxes[:, :4] = ops.xywh2xyxy(boxes[:, :4])
    if len(boxes):
        indices = batched_nms(boxes[:, :4].float(), boxes[:, 4].float(),
                              boxes[:, 5] * (0 if agnostic else 1), iou)
        pairs, boxes = pairs[indices], boxes[indices]
    return pairs, boxes


def sparse_masks(head, backbone_out, encoder_hidden_states, prompt, prompt_mask, hs, pairs):
    """Batch only surviving prompts and queries; pad queries, not classes.

    The official UniversalSegmentationHead cross-attends prompts, embeds
    pixels per prompt and applies a per-query MLP/dot product. Selecting
    along these axes does not omit input context for a surviving query.
    Return masks in precisely the NMS order, not grouped class order.
    """
    if not len(pairs):
        return None
    if head.no_dec or head.aux_masks or not head.use_encoder_inputs:
        raise RuntimeError("unsupported SAM3 segmentation head for lazy masks")
    grouped = {}
    order = []
    for cls, query in pairs.tolist():
        group = grouped.setdefault(cls, [])
        order.append((cls, len(group)))
        group.append(query)
    active = list(grouped)
    width = max(map(len, grouped.values()))
    # Padded values repeat a valid query; extra masks are not returned.
    padded = [q + [q[-1]] * (width-len(q)) for q in grouped.values()]
    device = hs.device
    active_ids = torch.tensor(active, device=device, dtype=torch.long)
    query_ids = torch.tensor(padded, device=device, dtype=torch.long)
    queries = hs[:, active_ids[:, None], query_ids]
    # Grounding expands one image's FPN along its independent text axis.
    # Avoid copying the large shared visual tensors when selecting prompts.
    features = [f[:1].expand(len(active), -1, -1, -1)
                for f in backbone_out["backbone_fpn"]]
    masks = head(backbone_feats=features, obj_queries=queries,
                 encoder_hidden_states=encoder_hidden_states.index_select(1, active_ids),
                 prompt=prompt.index_select(1, active_ids),
                 prompt_mask=prompt_mask.index_select(0, active_ids))["pred_masks"]
    local = {cls: i for i, cls in enumerate(active)}
    rows = torch.tensor([local[c] for c, _ in order], device=device)
    cols = torch.tensor([q for _, q in order], device=device)
    return masks[rows, cols]


class LazySAM3SemanticPredictor(SAM3SemanticPredictor):
    """Use official grounding and mask head, with DART's lazy scheduling."""

    def setup_model(self, model=None, verbose=True):
        super().setup_model(model=model, verbose=verbose)
        self.text_cache = OrderedDict()
        self.original = None
        self.batch_stats = {}
        self.model._run_segmentation_heads = MethodType(self._lazy_head, self.model)
        # Ultralytics 8.4.226's pre-norm encoder asks for spatial attention
        # weights by default, then discards them. SDPA can compute the same
        # attention output without materializing a prompt-by-head score matrix.
        for layer in self.model.transformer.encoder.layers:
            attention = layer.self_attn
            attention.forward = partial(attention.forward, need_weights=False)

    @torch.inference_mode()
    def set_image(self, image):
        # Same single-image source/preprocess/feature extraction as upstream.
        # Retain the original array so subsequent prompt batches don't reopen
        # the image or repeat the full prediction wrapper.
        if self.model is None:
            self.setup_model()
        if self.device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.setup_source(image)
        assert len(self.dataset) == 1
        for batch in self.dataset:
            self.batch = batch
            self.original = batch[1][0]
            self.image_path = batch[0][0]
            self.features = self.get_im_features(self.preprocess(batch[1]))
            break
        else:
            raise ValueError("SAM image source was empty")

    def reset_image(self):
        super().reset_image()
        self.original = None

    def memory_metrics(self):
        if self.device.type!="cuda":
            return {}
        return {"peak_allocated_mib":torch.cuda.max_memory_allocated(self.device)/2**20,
                "peak_reserved_mib":torch.cuda.max_memory_reserved(self.device)/2**20}

    def _lazy_head(self, model, out, backbone_out, encoder_hidden_states,
                   prompt, prompt_mask, hs):
        pairs, boxes = selected_queries(out, self.args.conf, self.args.iou,
                                       self.args.agnostic_nms)
        self.batch_stats.update(total_queries=int(hs.shape[1]*hs.shape[2]),
                                retained_queries=len(pairs),
                                active_mask_classes=int(pairs[:,0].unique().numel()))
        out["lazy_boxes"] = boxes
        out["lazy_masks"] = sparse_masks(model.segmentation_head, backbone_out,
            encoder_hidden_states, prompt, prompt_mask, hs, pairs)

    @torch.inference_mode()
    def __call__(self, *, text):
        if self.features is None or self.original is None:
            raise RuntimeError("set_image is required")
        key = tuple(text)
        if not key or len(key) > self.model.max_text_batch:
            raise ValueError("prompt batch exceeds official SAM3 grounding limit")
        started = perf_counter()
        hit = key in self.text_cache
        if hit:
            self.model.text_embeddings = self.text_cache[key]
            self.model.names = list(key)
            self.text_cache.move_to_end(key)
        else:
            self.model.set_classes(list(key))
            self.text_cache[key] = self.model.text_embeddings
            if len(self.text_cache) > 64:
                self.text_cache.popitem(last=False)
        self.batch_stats = {"text_cache_hit": int(hit),
                            "text_dispatch_seconds": perf_counter()-started}
        # The official grounding path invokes our lazy head once.
        out = self._inference_features(self.features, text=None)
        boxes, masks = out["lazy_boxes"], out["lazy_masks"]
        if masks is not None:
            h, w = self.original.shape[:2]
            masks = self._upscale_masks(masks, (h,w)).cpu()
            boxes[..., 0:4:2].mul_(w)
            boxes[..., 1:4:2].mul_(h)
        # Both masks and boxes move once; Results.xyn runs on CPU afterward.
        return [Results(self.original, path=self.image_path, names=list(key),
                        boxes=boxes.cpu(), masks=masks)]
