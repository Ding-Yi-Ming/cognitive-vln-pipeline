"""python -m cognitive_vln.static_map <stage>. No navigation modules are imported."""

import argparse
from pathlib import Path

import torch

from . import training
from .common import dump
from .config import EVAL, FIELD, STRICT, TARGETS, read_config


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
    p.add_argument('--cache-root', type=Path)
    p = sub.add_parser('evaluate')
    p.add_argument('--cache-root', type=Path)
    p.add_argument('--candidate-manifest', type=Path)
    p.add_argument('--mask-protocol', choices=[FIELD, STRICT])
    p.add_argument('--predictions', type=Path)
    p.add_argument('--fusion', action='store_true')
    p.add_argument('--controls', action='store_true')
    p.add_argument('--prepared', type=Path, default=Path('prepared'))
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'val_unseen', 'test'], default='test')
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
    p.add_argument('--strict-only', choices=['neobert', 'edgecoder'])
    for stage in ('validate-data', 'prepare-targets', 'make-candidates'):
        p = sub.add_parser(stage)
        p.add_argument('--prepared', type=Path, required=True)
        p.add_argument('--config', type=Path, default=Path('configs/static_map.json'))
        p.add_argument('--name', choices=['neobert', 'edgecoder'], default='neobert')
        if stage == 'validate-data':
            p.add_argument('--result', type=Path, required=True)
        else:
            p.add_argument('--out', type=Path, required=True)
            version = EVAL if stage == 'make-candidates' else TARGETS
            p.add_argument('--protocol', choices=[version], default=version)
            p.add_argument('--seed', type=int)
    p = sub.add_parser('summarize-h3')
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--table', type=Path, required=True)
    p.add_argument('--name', choices=['neobert', 'edgecoder'], default='neobert')
    p.add_argument('--split', choices=['val_unseen', 'test'], default='test')
    args = parser.parse_args()
    if hasattr(args, 'device'):
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA unavailable; select a working environment or explicitly pass --device cpu')
    if args.command == 'train':
        training.train(
            args.prepared,
            args.out,
            args.name,
            args.config,
            args.seed,
            device,
            args.resume,
            args.cache_root,
        )
    elif args.command == 'evaluate':
        training.evaluate_checkpoint(
            args.prepared,
            args.checkpoint,
            args.result,
            device,
            args.split,
            args.candidate_manifest,
            args.mask_protocol,
            args.predictions,
            args.cache_root,
            args.fusion,
            args.controls,
        )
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

        args.out.mkdir(parents=True, exist_ok=True)
        prepare(args.maps, args.out)
    elif args.command == 'cache-text':
        from .text import cache

        if args.strict_only:
            from .text import cache_strict

            cache_strict(args.prepared, args.models, device, args.strict_only)
        else:
            cache(args.prepared, args.models, device)
    elif args.command == 'summarize-h3':
        from .compare import summarize

        summarize(args.runs, args.result, args.table, args.name, args.split)
    else:
        from .candidates import generate

        cfg = read_config(args.config)
        if getattr(args, 'seed', None) is not None:
            cfg['evaluation']['fixed_candidate_seed'] = args.seed
        if args.command == 'validate-data':
            dump(args.result, generate(args.prepared, args.result.parent, cfg, 'validate', args.name))
        else:
            kind = 'targets' if args.command == 'prepare-targets' else 'candidates'
            generate(args.prepared, args.out, cfg, kind, args.name)


if __name__ == '__main__':
    main()
