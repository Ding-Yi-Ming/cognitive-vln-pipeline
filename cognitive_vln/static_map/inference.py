"""Reusable inference API. No reconstruction head is required to obtain Z."""
from pathlib import Path
import torch
from .common import file_info, load
from .evaluation import precision
from .dataset import move
from .model import export_memory, Encoder, inputs, D


class StaticMapEncoder:
    def __init__(self, checkpoint, device='cuda'):
        self.device = torch.device(device)
        self.checkpoint = file_info(checkpoint)
        state = load(Path(checkpoint))
        if state.get('version') != 'static-map-local-region-1' or 'encoder' not in state:
            raise ValueError('Provide a local-region encoder_only.pt')
        self.config = state['config']
        self.model = Encoder(self.config['schema'], self.config['text']['dimension'])
        self.model.load_state_dict(state['encoder'])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode_graph(self, graph, text_vectors, text_metadata):
        expected = self.config['text']
        for key in ('checkpoint', 'revision', 'dimension', 'pooling', 'normalization'):
            if text_metadata.get(key) != expected.get(key):
                raise ValueError(f'Text feature contract mismatch: {key}')
        if text_vectors.shape != (len(graph['ids']), expected['dimension']):
            raise ValueError('Text matrix must be in the exact original node row order')
        if len(set(graph['ids'])) != len(graph['ids']):
            raise ValueError('Duplicate IDs')
        batch = inputs(graph, self.config['schema'], text_vectors.cpu().float())
        with precision(self.device, self.config['settings']['precision']):
            memory = export_memory(self.model(move(batch, self.device), return_memory=True))
            z = memory["embeddings"]
        if z.shape != (len(graph['ids']), D) or not torch.isfinite(z).all():
            raise ValueError('Invalid encoded map')
        return dict(node_ids=graph['ids'], **memory)
