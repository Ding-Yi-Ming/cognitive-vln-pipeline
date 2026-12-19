"""python -m cognitive_vln.static_map <stage>. No navigation modules are imported."""
import argparse
from pathlib import Path
import torch
from . import training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--prepared', type=Path, default=Path('prepared'))
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--name', choices=['neobert', 'edgecoder'], required=True)
    p.add_argument('--config', type=Path, default=Path('configs/static_map.json'))
    p.add_argument('--seed', type=int, default=173)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    p = sub.add_parser('evaluate')
    p.add_argument('--prepared', type=Path, default=Path('prepared'))
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--split', choices=['val_unseen', 'test'], default='test')
    p.add_argument('--device', default='cuda')
    p = sub.add_parser('export')
    p.add_argument('--prepared', type=Path, default=Path('prepared'))
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p = sub.add_parser('select-pair')
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--seed', type=int, default=173)
    p = sub.add_parser('compare')
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--result', type=Path, default=Path('runs/comparison.md'))
    p.add_argument('--seed', type=int, default=173)
    p = sub.add_parser('prepare')
    p.add_argument('--maps', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('cache-text')
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if hasattr(args, 'device'):
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA unavailable; select a working environment or explicitly pass --device cpu')
    if args.command == 'train':
        training.train(args.prepared, args.out, args.name, args.config, args.seed, device, args.resume)
    elif args.command == 'evaluate':
        training.evaluate_checkpoint(args.prepared, args.checkpoint, args.result, device, args.split)
    elif args.command == 'export':
        training.export(args.prepared, args.checkpoint, args.directory, device)
    elif args.command == 'select-pair':
        from .compare import select_pair
        select_pair(args.out, args.seed)
    elif args.command == 'compare':
        from .compare import compare
        compare(args.out, args.result, args.seed)
    elif args.command == 'prepare':
        from .data import prepare
        args.out.mkdir(parents=True, exist_ok=True); prepare(args.maps, args.out)
    elif args.command == 'cache-text':
        from .text import cache
        cache(args.prepared, args.models, device)


if __name__ == '__main__':
    main()
