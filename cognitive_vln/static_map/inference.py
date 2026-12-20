"""Head-free offline encoding from aligned static map records."""

from pathlib import Path

import torch

from .common import file_info, load
from .config import STRICT, VERSION, validate
from .dataset import move
from .evaluation import precision
from .memory import export_memory
from .model import Encoder
from .scoring import reproducible_encoding, strict_matmul
from .views import inputs, visible


class StaticMapEncoder:
    def __init__(self, checkpoint, device='cuda'):
        self.device = torch.device(device)
        self.checkpoint = file_info(checkpoint)
        state = load(Path(checkpoint))
        if (
            state.get('version') != VERSION
            or 'encoder' not in state
            or state['config'].get('version') != VERSION
        ):
            raise ValueError('Expected an H3 encoder_only.pt')
        self.config = state['config']
        self.source = state['source_checkpoint']
        settings = validate(self.config['settings'])
        self.model = Encoder(
            self.config['schema'], self.config['text']['dimension'], settings['architecture']
        )
        self.model.load_state_dict(state['encoder'], strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    @reproducible_encoding()
    def encode_graph(self, graph, text_vectors, text_metadata, *, strict_vectors=None, map_version=None):
        strict_matmul()
        expected = self.config['text']
        for key in ('checkpoint', 'revision', 'dimension', 'pooling', 'normalization', 'frozen'):
            if text_metadata.get(key) != expected.get(key):
                raise ValueError(f'Text feature contract mismatch: {key}')
        if (
            text_vectors.shape != (len(graph['ids']), expected['dimension'])
            or not torch.isfinite(text_vectors).all()
        ):
            raise ValueError('Invalid aligned text matrix')
        batch = inputs(graph, self.config['schema'], text_vectors.cpu().float())
        t = self.config['settings']['training']
        if t['mask_protocol'] == STRICT:
            if (
                strict_vectors is None
                or strict_vectors.shape != text_vectors.shape
                or not torch.isfinite(strict_vectors).all()
            ):
                raise ValueError('Sanitized vectors required')
            batch['strict_text'] = strict_vectors.cpu().float()
        v = visible(move(batch, self.device), protocol=t['mask_protocol'])
        with precision(self.device, t['precision']):
            memory = self.model(v)
        return export_memory(memory, graph, self.config, self.source, map_version or graph.get('source'))
