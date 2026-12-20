"""Full-map training with one optimizer step per building. No test metrics enter training."""

import csv
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import torch_geometric

from .baselines import controls, fit_statistics
from .candidates import attach, generate
from .common import dump, file_info, load, read, save
from .config import EVAL, STRICT, VERSION, identity, read_config, validate
from .dataset import Dataset, file_version
from .evaluation import diagnostics, evaluate, precision
from .model import Tasks, pair_head, region_features
from .objectives import losses, sample_edges, sample_links
from .scoring import reproducible_encoding, strict_matmul
from .selection import check_best, measurements, reference_for, select, winners
from .targets import balanced_pairs, to_device
from .views import clean_mask, masks, visible


def code_identity():
    return dict(
        revision=os.environ.get('STATIC_MAP_REVISION'),
        modules={p.name: file_version(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
    )


def learning_rate(step, total, cfg):
    warmup = max(1, round(total * cfg['warmup_fraction']))
    multiplier = (
        step / warmup
        if step <= warmup
        else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))
    )
    return cfg['learning_rate'] * multiplier


def step_graph(task, training, scene, optimizer, cfg, seed, weights, device):
    t = cfg['training']
    torch.manual_seed(seed)
    optimizer.zero_grad(set_to_none=True)
    cpu = training.graphs[scene]
    g = training.get(scene, device)
    if t['mask_protocol'] == STRICT:
        g['text'] = g['strict_text']
    target = training.targets[scene]
    pairs = balanced_pairs(target['region_pairs']['bucket'], t['region_pair_budget'], seed)
    target = to_device(target, device)
    record, valid = {}, {}
    for clean in (True, False):
        view = 'clean' if clean else 'masked'
        m = clean_mask(cpu) if clean else masks(cpu, seed, None, t['node_mask_rate'], t['edge_mask_rate'])
        ids = sample_edges(
            cpu, ~m['held'] if clean else m['held'], t['pair_budget'], seed + (0 if clean else 100000)
        )
        links = sample_links(cpu, ids, t['link_negatives'], seed + 200000)
        m, ids, links = to_device(m, device), ids.to(device), to_device(links, device)
        with precision(device, t['precision']):
            memory = task.encoder(visible(g, m, protocol=t['mask_protocol']))
            p = task.predict(memory.node_embeddings, g['edge'][:, ids])
            loss, terms, counts = losses(
                task,
                memory,
                p,
                g,
                m,
                ids,
                cfg['loss_weights'],
                weights,
                clean,
                links,
                target,
                pairs.to(device),
            )
            contribution = t[f'{view}_weight'] * loss
        if not torch.isfinite(contribution):
            raise FloatingPointError(f'Nonfinite {view} loss for {scene}')
        contribution.backward()
        record.update({f'{view}/{k}': float(v.detach()) for k, v in terms.items()})
        valid.update({f'{view}/{k}': int(v) for k, v in counts.items()})
        record[view] = float(contribution.detach())
        if clean:
            debug = diagnostics(memory)
        del memory, p, loss, terms, contribution
    grad = torch.nn.utils.clip_grad_norm_(task.parameters(), t['clip_norm'], error_if_nonfinite=True)
    optimizer.step()
    return record, valid, float(grad), debug


def write_epoch(path, state, history):
    choices = winners(history)
    for role, epoch in choices.items():
        output = path / f'best_{role}.pt'
        if epoch == state['epoch']:
            save(
                output,
                dict(
                    **{k: state[k] for k in ('model', 'epoch', 'score', 'config', 'selection_status')},
                    role=role,
                ),
            )
        elif not output.exists():
            raise ValueError('Earlier best weights missing')
    dump(path / 'history.json', history)
    dump(
        path / 'selection.json',
        dict(
            epochs=choices,
            selection_status='qualified'
            if any(x['selection']['qualified'] for x in history)
            else 'not_qualified',
        ),
    )
    tmp = path / 'history.tmp'
    tmp.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in history))
    tmp.replace(path / 'history.jsonl')


def datasets_for_run(prepared, root, cfg, name):
    strict = cfg['training']['mask_protocol'] == STRICT
    training = Dataset(prepared, 'train', name, strict)
    val = Dataset(prepared, 'val_unseen', name, strict, training.vocabulary)
    manifests = {}
    for kind in ('targets', 'candidates'):
        directory = root / kind
        if not directory.exists():
            generate(prepared, directory, cfg, kind, name)
        manifests['test_' + kind] = identity(read(directory / 'test.json'))
        for dataset in (training, val):
            key = f'{dataset.split}_{kind}'
            manifests[key] = attach(dataset, cfg, kind, directory / f'{dataset.split}.json')
    return training, val, manifests


def compact(report):
    return {
        k: {i: v for i, v in value.items() if not isinstance(v, dict)}
        if isinstance(value, dict)
        else value
        for k, value in report['pooled'].items()
        if k not in ('per_kind', 'numeric')
    }


def train(prepared, out, name, config, seed, device, resume=False, cache_root=None):
    cfg = read_config(config)
    t = cfg['training']
    out = Path(out)
    root = Path(cache_root or (out if out.name == 'runs' else out.parent))
    path = out / f'seed_{seed}' / name
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = path / 'last.pt'
    if (path / 'manifest.json').exists() and not resume:
        raise ValueError('Output exists. Use --resume or a fresh directory')
    if resume and not checkpoint.is_file():
        raise ValueError('No resumable last.pt')
    torch.manual_seed(seed)
    random.seed(seed)
    precision_info = strict_matmul()
    training, val, manifests = datasets_for_run(prepared, root, cfg, name)
    task = Tasks(training.schema, training.meta['dimension'], cfg['architecture']).to(device)
    splits = read(prepared / 'audit.json')['splits']
    protocol = dict(
        splits=splits,
        text=identity(training.meta),
        schema=identity(training.schema),
        text_table=training.versions[f'{name}.pt'],
        text_index=training.versions['text_index.pt'],
        manifests=manifests,
        evaluation=cfg['evaluation'],
        selection=cfg['selection'],
        scope=cfg['architecture']['region']['target_scope'],
        precision=t['precision'],
        training={k: v for k, v in t.items() if k not in ('mask_protocol', 'log_every')},
    )
    reference = reference_for(root, cfg, seed, name, protocol)
    diagnostic = training.scenes[:3]
    params = sum(p.numel() for p in task.parameters())
    encoder = sum(p.numel() for p in task.encoder.parameters())
    manifest = dict(
        version=VERSION,
        seed=seed,
        name=name,
        settings=cfg,
        config_id=identity(cfg),
        schema=training.schema,
        text=training.meta,
        code=code_identity(),
        protocol=protocol,
        prepared_inputs=training.versions,
        validation_inputs=val.versions,
        train=training.scenes,
        val=val.scenes,
        train_eval=diagnostic,
        baselines=fit_statistics(training),
        reference=reference,
        trainable=params,
        encoder_parameters=encoder,
        head_parameters=params - encoder,
        scoring=precision_info,
        pyg=str(torch_geometric.__version__),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
    )
    for kind in ('targets', 'candidates'):
        for split in ('train', 'val_unseen', 'test'):
            frozen = read(root / kind / f'{split}.json')
            if identity(frozen) != manifests[f'{split}_{kind}']:
                raise ValueError('Changed manifest during startup')
    if Path('.git').exists():
        changed = subprocess.check_output(
            ['git', 'diff', 'HEAD', '--', 'cognitive_vln/static_map', 'configs/static_map_h3']
        )
        if changed:
            (path / 'source.diff').write_bytes(changed)
        manifest['code']['revision'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True
        ).strip()
    optimizer = torch.optim.AdamW(
        task.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay']
    )
    weights = training.class_weights().to(device)
    count = len(training.scenes)
    steps = t['epochs'] * count
    history = []
    if resume:
        old = load(checkpoint)
        if old['config'] != manifest or read(path / 'manifest.json') != manifest:
            raise ValueError('Resume code, data or configuration differs')
        history = old['history']
        if (
            len(history) != old['epoch']
            or old['step'] != len(history) * count
            or old['scheduler'] != dict(steps=steps, step=old['step'])
            or old['selector'] != winners(history)
        ):
            raise ValueError('Invalid resume state')
        task.load_state_dict(old['model'], strict=True)
        optimizer.load_state_dict(old['optimizer'])
        torch.set_rng_state(old['rng'])
        random.setstate(old['python_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(old['cuda_rng'], device)
        write_epoch(path, old, history)
        del old
    dump(path / 'manifest.json', manifest)
    dump(path / 'config.resolved.json', cfg)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), t['epochs']):
        start = time.monotonic()
        task.train()
        scenes = training.scenes.copy()
        random.Random(seed + epoch).shuffle(scenes)
        records, valid, grads, debug = [], [], [], {}
        for j, scene in enumerate(scenes):
            step = epoch * count + j + 1
            lr = learning_rate(step, steps, t)
            for group in optimizer.param_groups:
                group['lr'] = lr
            row, counts, grad, debug[scene] = step_graph(
                task, training, scene, optimizer, cfg, seed + step, weights, device
            )
            records.append(row)
            valid.append(counts)
            grads.append(grad)
            if j % t['log_every'] == 0:
                print(
                    json.dumps(dict(epoch=epoch + 1, step=step, scene=scene, lr=lr, loss=row)), flush=True
                )
        totals = {k: sum(v[k] for v in valid) for k in valid[0]}
        for k, w in cfg['loss_weights'].items():
            if w and not totals.get('clean/' + k, 0):
                raise ValueError(f'No valid training labels for {k}')
        losses_mean = {}
        for k in records[0]:
            values = [r[k] for r, v in zip(records, valid) if v.get(k, 1)]
            losses_mean[k] = sum(values) / len(values) if values else None
        validation, train_eval = {}, {}
        for view in ('clean', 'masked'):
            val_report = evaluate(task, val, cfg, device, view)
            validation[view] = compact(val_report)
            if cfg['evaluation']['train_eval_enabled']:
                train_eval[view] = compact(evaluate(task, training, cfg, device, view, diagnostic))
        metrics = measurements(**validation)
        selection = select(metrics, cfg['selection'], reference)
        summary = dict(
            epoch=epoch + 1,
            global_step=step,
            lr=lr,
            protocol_id=EVAL,
            losses=losses_mean,
            valid_targets=totals,
            metrics=metrics,
            selection=selection,
            validation=validation,
            train_eval=train_eval,
            seconds=time.monotonic() - start,
            diagnostics=dict(
                max_gradient_norm=max(grads),
                nonfinite_events=0,
                per_map=debug,
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
            ),
        )
        history.append(summary)
        state = dict(
            config=manifest,
            model=task.state_dict(),
            epoch=epoch + 1,
            score=selection['score'],
            selection_status='qualified' if selection['qualified'] else 'not_qualified',
            selector=winners(history),
            history=history,
            step=step,
            optimizer=optimizer.state_dict(),
            scheduler=dict(step=step, steps=steps),
            rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
        )
        save(checkpoint, state)
        write_epoch(path, state, history)
        print(
            json.dumps(
                dict(epoch=epoch + 1, seconds=summary['seconds'], metrics=metrics, selection=selection),
                allow_nan=False,
            ),
            flush=True,
        )
    check_best(path, load(path / 'best_common.pt'))


def load_task(checkpoint, device):
    info = file_info(checkpoint)
    state = load(checkpoint)
    cfg = state.get('config', {})
    if cfg.get('version') != VERSION or 'model' not in state:
        raise ValueError('Expected full H3 checkpoint. Historical weights are incompatible')
    validate(cfg['settings'])
    if cfg['code']['modules'] != code_identity()['modules']:
        raise ValueError('Use the archived training source')
    task = Tasks(cfg['schema'], cfg['text']['dimension'], cfg['settings']['architecture'])
    task.load_state_dict(state['model'], strict=True)
    state['checkpoint'] = info
    return task.to(device).eval(), state


def validate_dataset(dataset, state):
    c = state['config']
    if read(dataset.root / 'audit.json')['splits'] != c['protocol']['splits']:
        raise ValueError('Different train, validation or test buildings')
    if dataset.schema != c['schema'] or dataset.meta != c['text']:
        raise ValueError('Checkpoint and cached features differ')
    recorded = {**c['prepared_inputs'], **c['validation_inputs']}
    for path, version in dataset.versions.items():
        if path in recorded and recorded[path] != version:
            raise ValueError(f'Changed experiment input: {path}')


def paired_dataset(prepared, root, state, split, protocol, manifest=None):
    c = state['config']
    dataset = Dataset(prepared, split, c['name'], protocol == STRICT)
    validate_dataset(dataset, state)
    for kind in ('candidates', 'targets'):
        file = manifest if kind == 'candidates' and manifest else root / kind / f'{split}.json'
        ident = attach(dataset, c['settings'], kind, file)
        expected = c['protocol']['manifests'].get(f'{split}_{kind}')
        if expected and ident != expected:
            raise ValueError('Candidate or target manifest differs from training')
    return dataset


def fit_fusion(task, training, c, device):
    """Use a separate frozen-feature probe. No path back into E3 or E4."""
    cfg = c['settings']
    t = cfg['training']
    torch.manual_seed(c['seed'])
    head = pair_head(cfg['architecture']['memory_dim'], True).to(device)
    data = []
    with torch.no_grad():
        for scene in training.scenes:
            v = visible(training.get(scene, device), protocol=t['mask_protocol'])
            with precision(device, t['precision']):
                m = task.encoder(v)
            p = training.targets[scene]['region_pairs']
            if len(p['bucket']):
                data.append((m.node_embeddings[m.region_rows], m.global_tokens, p))
    opt = torch.optim.AdamW(head.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    for epoch in range(t['epochs']):
        for i, (r, g, p) in enumerate(data):
            ids = balanced_pairs(p['bucket'], t['region_pair_budget'], c['seed'] + epoch * len(data) + i)
            opt.zero_grad(set_to_none=True)
            x = region_features(r, p['pairs'][:, ids].to(device), g)
            loss = torch.nn.functional.cross_entropy(head(x), p['bucket'][ids].to(device))
            loss.backward()
            opt.step()
    return head.eval() if data else None


def evaluate_checkpoint(
    prepared,
    checkpoint,
    result,
    device,
    split='test',
    candidate_manifest=None,
    mask_protocol=None,
    predictions=None,
    cache_root=None,
    fusion=False,
    with_controls=False,
):
    from contextlib import nullcontext

    task, state = load_task(checkpoint, device)
    c = state['config']
    cfg = c['settings']
    base = checkpoint.parents[2]
    root = Path(cache_root or (base if (base / 'candidates').is_dir() else base.parent))
    if split == 'test' or fusion:
        check_best(checkpoint.parent, state)
    result.parent.mkdir(parents=True, exist_ok=True)
    strict_matmul()
    protocol = mask_protocol or cfg['training']['mask_protocol']
    if cfg['training']['mask_protocol'] == STRICT and protocol != STRICT:
        raise ValueError('The no-features model requires sanitized text')
    if split == 'test' and protocol != cfg['training']['mask_protocol']:
        raise ValueError('Test requires the frozen input protocol')
    head = None
    if fusion:
        training = paired_dataset(prepared, root, state, 'train', cfg['training']['mask_protocol'])
        head = fit_fusion(task, training, c, device)
        del training
        if head is not None:
            save(
                result.with_suffix('.fusion.pt'),
                dict(state=head.state_dict(), checkpoint=state['checkpoint']),
            )
    dataset = paired_dataset(prepared, root, state, split, protocol, candidate_manifest)
    baselines = {k: torch.tensor(v, device=device) for k, v in c['baselines'].items()}
    if predictions is None and cfg['evaluation']['export_predictions']:
        predictions = result.with_suffix('.predictions.jsonl')
    if predictions:
        predictions.parent.mkdir(parents=True, exist_ok=True)
    tmp = predictions.with_suffix('.jsonl.tmp') if predictions else None
    with tmp.open('w') if tmp else nullcontext() as writer:
        reports = {
            view: evaluate(
                task,
                dataset,
                cfg,
                device,
                view,
                writer=writer,
                protocol=protocol,
                fused=head,
                baselines=baselines,
            )
            for view in ('clean', 'masked')
        }
    if tmp:
        tmp.replace(predictions)
    output = dict(
        version=VERSION,
        protocol=c['protocol'],
        mask_protocol=protocol,
        model=c['name'],
        seed=c['seed'],
        epoch=state['epoch'],
        selection_status=state['selection_status'],
        split=split,
        checkpoint=state['checkpoint'],
        inputs=dataset.versions,
        **reports,
    )
    if with_controls:
        training = paired_dataset(prepared, root, state, 'train', cfg['training']['mask_protocol'])
        output['controls'] = controls(training, dataset, cfg, c['seed'])
    if split == 'val_unseen' and cfg['training']['precision'] == 'bf16':
        fp = dict(cfg, training=dict(cfg['training'], precision='fp32'))
        scenes = dataset.scenes[:2]
        output['precision_diagnostic'] = dict(
            scenes=scenes,
            **{
                k: compact(evaluate(task, dataset, settings, device, 'clean', scenes, protocol=protocol))
                for k, settings in [('bf16', cfg), ('fp32', fp)]
            },
        )
    dump(result, output)
    with result.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                'building',
                'objects',
                'regions',
                'local_f1',
                'horizontal_m',
                'hard_mrr',
                'region_f1',
                'region_nonzero_mae',
                'pair_f1',
                'global_f1',
                'global_count_mae',
            ]
        )
        for scene, p in reports['clean']['maps'].items():
            masked = reports['masked']['maps'][scene]
            writer.writerow(
                [
                    scene,
                    p['coverage']['objects'],
                    p['coverage']['base_regions'],
                    p['object_category']['macro_f1'],
                    p['horizontal_m'],
                    masked['link/hard_same_region']['mrr_avg_rank'],
                    p['region']['macro_f1'],
                    p['region']['nonzero_mae'],
                    p['region_pair_region_only']['macro_f1'],
                    p.get('global', {}).get('macro_f1'),
                    p.get('global', {}).get('count_mae'),
                ]
            )
    print(split, json.dumps(compact(reports['clean']), ensure_ascii=False), flush=True)


@torch.inference_mode()
@reproducible_encoding()
def export(prepared, checkpoint, directory, device):
    from .inference import StaticMapEncoder
    from .memory import export_memory

    task, state = load_task(checkpoint, device)
    c = state['config']
    check_best(checkpoint.parent, state)
    t = c['settings']['training']
    memory_dir = directory / 'memories'
    memory_dir.mkdir(parents=True, exist_ok=True)
    common = dict(
        deterministic_export=torch.are_deterministic_algorithms_enabled(),
        version=VERSION,
        config=c,
        source_checkpoint=state['checkpoint'],
        epoch=state['epoch'],
        selection_status=state['selection_status'],
    )
    save(directory / 'encoder_only.pt', dict(**common, encoder=task.encoder.state_dict()))
    save(
        directory / 'decoder_only.pt',
        dict(
            **common, state={k: v for k, v in task.state_dict().items() if not k.startswith('encoder.')}
        ),
    )
    api = StaticMapEncoder(directory / 'encoder_only.pt', device)
    maps = {}
    strict_matmul()
    for split in ('train', 'val_unseen', 'test'):
        dataset = Dataset(prepared, split, c['name'], t['mask_protocol'] == STRICT)
        validate_dataset(dataset, state)
        for i, scene in enumerate(dataset.scenes):
            filename = f'graphs/{scene}.pt'
            path = prepared / filename
            raw = load(path)
            version = dataset.versions[filename]
            if raw['ids'] != dataset.ids[scene] or file_version(path) != {
                k: version[k] for k in ('bytes', 'mtime_ns')
            }:
                raise ValueError('Input IDs or file changed')
            g = dataset.graphs[scene]
            v = visible(dataset.get(scene, device), protocol=t['mask_protocol'])
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            with precision(device, t['precision']):
                m = task.encoder(v)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            duration = time.perf_counter() - begin
            data = export_memory(m, raw, c, state['checkpoint'], version)
            data['metadata']['text_table'] = dataset.versions[f"{c['name']}.pt"]
            if t['mask_protocol'] == STRICT:
                data['metadata']['strict_text_table'] = dataset.versions[f"{c['name']}.strict.pt"]
            if i == 0:
                again = api.encode_graph(
                    raw, g['text'], dataset.meta, strict_vectors=g.get('strict_text')
                )
                for key in ('embeddings', 'region_tokens', 'global_tokens', 'region_node_index'):
                    torch.testing.assert_close(again[key], data[key], rtol=0.01, atol=0.01)
            target = memory_dir / f'{scene}.pt'
            save(target, dict(**data, split=split))
            maps[scene] = dict(
                split=split,
                seconds=duration,
                bytes=target.stat().st_size,
                nodes=len(raw['ids']),
                tokens=len(m.region_tokens),
                reencoded=i == 0,
                diagnostics=diagnostics(m),
            )
        for key, version in dataset.versions.items():
            if file_version(prepared / key) != {k: version[k] for k in ('bytes', 'mtime_ns')}:
                raise ValueError(f'Changed during export: {key}')
        print('exported', split, len(dataset.scenes), flush=True)
    if file_info(checkpoint) != state['checkpoint']:
        raise ValueError('Checkpoint changed during export')
    dump(directory / 'export_manifest.json', dict(**common, maps=maps))
