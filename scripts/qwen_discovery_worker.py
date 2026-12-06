"""Opt-in discovery worker that stops legacy arrays of bbox records."""

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from cognitive_vln import instance_label_worker, model_worker


class StopOnDiscoveryArray(StoppingCriteria):
    """Category arrays are valid; only an array of instance records is invalid."""

    def __init__(self, processor, prefix_tokens):
        self.processor = processor
        self.prefix_tokens = prefix_tokens
        self.finished_checking = False
        self.stopped = False

    def __call__(self, input_ids, scores, **kwargs):
        count = input_ids.shape[-1] - self.prefix_tokens
        if not self.finished_checking and (count % 8 == 0 or count >= 64):
            text = self.processor.decode(input_ids[0, self.prefix_tokens:].tolist(),
                                         skip_special_tokens=True).lstrip()
            if text.startswith("```"):
                _, separator, text = text.partition("\n")
                text = text.lstrip() if separator else ""
            if text.startswith("["):
                tail = text[1:].lstrip()
                self.stopped = tail.startswith("{")
                self.finished_checking = bool(tail) or count >= 64
            else:
                self.finished_checking = bool(text) or count >= 64
        return torch.full((input_ids.shape[0],), self.stopped, device=input_ids.device, dtype=torch.bool)


def infer_with_array_stop(worker, infer, request):
    original = worker.model.generate
    criterion = None

    def generate(*args, **kwargs):
        nonlocal criterion
        criterion = StopOnDiscoveryArray(worker.processor, kwargs["input_ids"].shape[-1])
        return original(*args, **kwargs, stopping_criteria=StoppingCriteriaList([criterion]))

    worker.model.generate = generate
    try:
        response = infer(request)
    finally:
        worker.model.generate = original
    if criterion is not None and criterion.stopped:
        response["early_stop_reason"] = "invalid_discovery_instance_array"
    return response


class DiscoveryWorker(instance_label_worker.InstanceLabelWorker):
    def infer(self, request):
        return infer_with_array_stop(self, super().infer, request)


if __name__ == "__main__":
    instance_label_worker.InstanceLabelWorker = DiscoveryWorker
    model_worker.main()
