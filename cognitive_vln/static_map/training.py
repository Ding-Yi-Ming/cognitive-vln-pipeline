"""Full-map training; clean and masked backwards are sequential to save activation memory."""
from pathlib import Path
import json
import math
import os
import random
import time

import torch
import torch_geometric

from .common import dump, file_info, load, read, save
from .dataset import Dataset, file_version
from .evaluation import evaluate, selection_score, precision
from .model import export_memory, Tasks, D, clean_mask, masks
from .objectives import losses, sample_edges, sample_links


def code_identity():
    return dict(revision=os.environ.get('STATIC_MAP_REVISION'),
                modules={p.name: file_version(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def read_config(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    if cfg['epochs'] <= 0 or not 0 < cfg['pair_budget'] <= 1024 or cfg['link_negatives'] < 1:
        raise ValueError('Invalid training budget')
    if not (0 < cfg['node_mask_rate'] < 1 and 0 < cfg['edge_mask_rate'] < 1):
        raise ValueError('Invalid mask probabilities')
    if cfg['precision'] not in ('fp32', 'bf16') or cfg['val_mask_folds'] not in range(1, 6):
        raise ValueError('Invalid precision or fold count')
    if (cfg['log_every'] < 1 or not 0 < cfg['warmup_fraction'] < 1 or cfg['learning_rate'] <= 0
            or cfg['clip_norm'] <= 0 or cfg['weight_decay'] < 0):
        raise ValueError('Invalid optimizer settings')
    return cfg


def learning_rate(step, total, cfg):
    warmup = max(1, round(total * cfg['warmup_fraction']))
    multiplier = (step / warmup if step <= warmup else
                  .5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1))))
    return cfg['learning_rate'] * multiplier


def train(prepared, out, name, config, seed, device, resume=False):
    cfg = read_config(config)
    destination = Path(out) / f'seed_{seed}' / name
    destination.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    training = Dataset(prepared, 'train', name)
    validation = Dataset(prepared, 'val_unseen', name)
    task = Tasks(training.schema, training.meta['dimension']).to(device)
    state_config = dict(version='static-map-local-region-1', name=name, seed=seed, settings=cfg,
                        schema=training.schema, text=training.meta, code=code_identity(),
                        prepared_inputs=training.versions, validation_inputs=validation.versions,
                        pyg=str(torch_geometric.__version__),
                        train=training.scenes, val=validation.scenes,
                        torch=str(torch.__version__), trainable=sum(p.numel() for p in task.parameters()))
    optimizer = torch.optim.AdamW(task.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    weights = training.class_weights().to(device)
    checkpoint = destination / 'last.pt'
    history = []
    best = -float('inf')
    if checkpoint.exists() and not (destination / 'config.json').exists():
        raise ValueError('Missing config for existing checkpoint')
    if (destination / 'config.json').exists():
        if not resume:
            raise ValueError(f'Output exists: {destination}; use --resume or choose a fresh output path')
        if not checkpoint.exists():
            raise ValueError('No resumable last.pt; use a fresh output directory')
        old = load(checkpoint)
        if old['config'] != state_config:
            raise ValueError('Resume code/data/config differs; do not continue a different experiment')
        task.load_state_dict(old['model'])
        optimizer.load_state_dict(old['optimizer'])
        history, best = old['history'], old['best_score']
        # A shutdown between last.pt and best.pt may leave the new best pending.
        chosen = max(history, key=lambda row: row['selection_score'])
        if old['epoch'] != len(history) or chosen['selection_score'] != best:
            raise ValueError('Inconsistent completed epoch and validation history')
        best_path = destination / 'best.pt'
        previous = load(best_path) if best_path.exists() else None
        if previous is not None and previous['config'] != state_config:
            raise ValueError('Mismatched best checkpoint configuration')
        if previous is None or previous['epoch'] != chosen['epoch'] or previous['score'] != best:
            if chosen['epoch'] != old['epoch'] or old['score'] != best:
                raise ValueError('Missing best weights for an earlier epoch')
            save(best_path, {k: old[k] for k in ('config', 'model', 'epoch', 'score')})
        del previous
        dump(destination / 'history.json', history)
        dump(destination / 'latest_validation.json', old['validation'])
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value) and key != 'step':
                    values[key] = value.to(device)
        del old
    dump(destination / 'config.json', state_config)
    count = len(training.scenes)
    total_steps = cfg['epochs'] * count
    for epoch in range(len(history), cfg['epochs']):
        begin = time.monotonic()
        task.train()
        scenes = training.scenes.copy()
        random.Random(seed + epoch).shuffle(scenes)
        rows = []
        for j, scene in enumerate(scenes):
            step = epoch * count + j + 1
            # Recreate dropout independently at every step, including after resume.
            torch.manual_seed(seed + step)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed + step)
            lr = learning_rate(step, total_steps, cfg)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            g = training.get(scene, device)
            record = {}
            for clean in (True, False):
                view = 'clean' if clean else 'masked'
                m = clean_mask(g) if clean else masks(g, seed + step, None,
                                    cfg['node_mask_rate'], cfg['edge_mask_rate'])
                eligible = torch.ones_like(g['rel'], dtype=torch.bool) if clean else m['held']
                ids = sample_edges(g, eligible, cfg['pair_budget'], seed + step + (0 if clean else 100000))
                links = sample_links(g, ids, cfg['link_negatives'], seed + step + 200000)
                with precision(device, cfg['precision']):
                    z = task.encoder(g, None if clean else m)
                    p = task.predict(z, g['edge'][:, ids])
                    loss, terms = losses(task, z, p, g, m, ids, cfg['loss_weights'], weights, clean, links)
                    contribution = cfg[f'{view}_weight'] * loss
                if not torch.isfinite(contribution):
                    raise FloatingPointError(f'Nonfinite loss {scene} {view}')
                contribution.backward()
                record.update({f'{view}/{key}': float(value.detach()) for key, value in terms.items()})
                record[f'{view}/total'] = float(contribution.detach())
                record[f'{view}/links'] = links['groups']
                del z, p, loss, terms, contribution
            grad = torch.nn.utils.clip_grad_norm_(task.parameters(), cfg['clip_norm'], error_if_nonfinite=True)
            optimizer.step()
            record['grad_norm'] = float(grad)
            rows.append(record)
            if j % cfg['log_every'] == 0:
                print(json.dumps(dict(model=name, epoch=epoch+1, step=step, scene=scene,
                                      lr=lr, losses=record), ensure_ascii=False), flush=True)
        clean = evaluate(task, validation, cfg, device, 'clean')
        masked = evaluate(task, validation, cfg, device, 'masked', cfg['val_mask_folds'])
        score = selection_score(clean, masked)
        summary = dict(epoch=epoch+1, steps=(epoch+1)*count, selection_score=score, lr=lr,
                       seconds=time.monotonic()-begin,
                       train={key: sum(r[key] for r in rows)/len(rows) for key in rows[0]},
                       clean=clean['pooled'], masked=masked['pooled'])
        history.append(summary)
        state = dict(config=state_config, model=task.state_dict(), epoch=epoch+1, score=score)
        improved = score > best
        best = max(score, best)
        save(checkpoint, dict(**state, optimizer=optimizer.state_dict(), history=history, best_score=best,
                              validation=dict(clean=clean, masked=masked)))
        if improved:
            save(destination / 'best.pt', state)
        dump(destination / 'history.json', history)
        dump(destination / 'latest_validation.json', dict(clean=clean, masked=masked))
        print(json.dumps(dict(model=name, epoch=epoch+1, selection_score=score,
                              object_f1=clean['pooled']['object_category']['macro_f1'],
                              clean_coords_mae=clean['pooled']['coords_mae_m']), ensure_ascii=False), flush=True)


def check_best(path, state):
    """Check the full epoch budget and recompute the fixed criterion from validation."""
    history = read(path / "history.json")
    cfg = state["config"]
    if (cfg["version"] != "static-map-local-region-1" or cfg["code"] != code_identity()
            or len(history) != cfg["settings"]["epochs"]):
        raise ValueError(f"Different experiment or incomplete training: {path}")
    for epoch, row in enumerate(history, 1):
        score = selection_score({"pooled": row["clean"]}, {"pooled": row["masked"]})
        if row["epoch"] != epoch or row["selection_score"] != score:
            raise ValueError(f"Inconsistent validation history: {path}")
    selected = max(history, key=lambda r: r["selection_score"])
    if state["epoch"] != selected["epoch"] or state["score"] != selected["selection_score"]:
        raise ValueError(f"Expected validation-best checkpoint: {path}")


def load_task(checkpoint, device):
    info = file_info(checkpoint)
    state = load(Path(checkpoint))
    state['checkpoint'] = info
    cfg = state['config']
    if cfg.get('version') != 'static-map-local-region-1':
        raise ValueError('Expected a local-region checkpoint. Retrain in a fresh directory.')
    if cfg['code'] != code_identity():
        raise ValueError('Source changed since training; use the archived source for this checkpoint')
    task = Tasks(cfg['schema'], cfg['text']['dimension'])
    task.load_state_dict(state['model'])
    return task.to(device).eval(), state


def validate_dataset(dataset, state):
    c = state['config']
    if dataset.schema != c['schema'] or dataset.meta != c['text']:
        raise ValueError('Checkpoint and cached features differ')
    # Compare matching original input files, even when paths move to another machine.
    recorded = {**c['prepared_inputs'], **c['validation_inputs']}
    for path, version in dataset.versions.items():
        if path in recorded and recorded[path] != version:
            raise ValueError(f'Changed experiment input: {path}')


def evaluate_checkpoint(prepared, checkpoint, result, device, split='test'):
    task, state = load_task(checkpoint, device)
    c = state['config']
    if split == 'test':
        check_best(Path(checkpoint).parent, state)
    dataset = Dataset(prepared, split, c['name'])
    validate_dataset(dataset, state)
    cfg = c['settings']
    clean = evaluate(task, dataset, cfg, device, 'clean')
    masked = evaluate(task, dataset, cfg, device, 'masked', 5)
    output = dict(version=c['version'], model=c['name'], seed=c['seed'], epoch=state['epoch'],
                  split=split, checkpoint=state['checkpoint'],
                  inputs=dataset.versions, clean=clean, masked=masked,
                  warning='Not navigation success. Native semantic cosine is not cross-model comparable.')
    result = Path(result)
    result.parent.mkdir(parents=True, exist_ok=True)
    dump(result, output)


@torch.inference_mode()
def export(prepared, checkpoint, directory, device):
    task, state = load_task(checkpoint, device)
    c = state['config']
    check_best(Path(checkpoint).parent, state)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bundle = dict(version='static-map-local-region-1', config=c, encoder=task.encoder.state_dict(),
                  source_checkpoint=state['checkpoint'], epoch=state['epoch'])
    save(directory / 'encoder_only.pt', bundle)
    # Full best.pt remains the authoritative encoder+decoder bundle; explicitly export decoder too.
    save(directory / 'decoder_only.pt', dict(version=c['version'], config=c,
          source_checkpoint=state['checkpoint'], state={k: v for k, v in task.state_dict().items()
          if not k.startswith('encoder.')}, epoch=state['epoch']))
    for split in ('train', 'val_unseen', 'test'):
        dataset = Dataset(prepared, split, c['name'])
        validate_dataset(dataset, state)
        for scene in dataset.scenes:
            g = dataset.get(scene, device)
            with precision(device, c['settings']['precision']):
                memory = export_memory(task.encoder(g, return_memory=True))
                z = memory["embeddings"]
            if z.shape != (len(dataset.ids[scene]), D) or not torch.isfinite(z).all():
                raise ValueError(f'Invalid output {scene}')
            # Structured sidecar is NOT fed to the diagnostic decoders.
            path = Path(prepared) / 'graphs' / f'{scene}.pt'
            raw = load(path)
            if (raw['ids'] != dataset.ids[scene] or
                    file_version(path) != {k: dataset.versions[f'graphs/{scene}.pt'][k]
                                           for k in ('bytes', 'mtime_ns')}):
                raise ValueError(f'Input changed while exporting {scene}')
            save(directory / f'{scene}.pt', dict(**memory, node_ids=dataset.ids[scene], split=split,
                 map_tensor=dataset.versions[f'graphs/{scene}.pt'],
                 checkpoint=bundle['source_checkpoint'],
                 text_checkpoint=c['text']['checkpoint'], text_revision=c['text']['revision'],
                 coordinates=raw['x'][:, :3], coordinate_valid=raw['valid'][:, :3],
                 coordinate_frame='Habitat Y up, metres',
                 edge_index=raw['edge'], relation=raw['rel'], original_source=raw['source']))
        print('exported', c['name'], split, flush=True)
