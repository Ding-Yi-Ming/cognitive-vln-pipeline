"""Only validation measurements enter the selector."""

import math

from .common import load, read
from .config import SELECTION, VERSION, identity


def measurements(clean, masked):
    region = clean['region']
    result = dict(
        local=clean['object_category']['macro_f1'],
        horizontal=clean['horizontal_m'],
        hard=masked['link/hard_same_region']['mrr_avg_rank'],
        region_presence_macro_f1=region['macro_f1'],
        region_log_mae=region['log_mae'],
        region_pair_region_only_macro_f1=clean['region_pair_region_only']['macro_f1'],
    )
    if any(v is None or not math.isfinite(v) for v in result.values()):
        raise ValueError('Insufficient common validation coverage')
    result['region_count_quality'] = math.exp(-result['region_log_mae'])
    result['global_f1'] = clean.get('global', {}).get('macro_f1')
    return result


def select(m, cfg, reference):
    if cfg['protocol'] != SELECTION:
        raise ValueError('Wrong selector')
    bad = []
    if reference:
        ref = reference['metrics']
        if m['local'] < ref['local'] - cfg['max_object_macro_f1_drop']:
            bad.append('local')
        tol = max(
            cfg['horizontal_absolute_floor_m'],
            ref['horizontal'] * cfg['max_horizontal_error_relative_increase'],
        )
        if m['horizontal'] > ref['horizontal'] + tol:
            bad.append('horizontal')
        if m['hard'] < ref['hard'] - cfg['max_hard_link_mrr_drop']:
            bad.append('hard')
    score = sum(m[key] * weight for key, weight in cfg['score_weights'].items())
    return dict(protocol=SELECTION, qualified=not bad, violations=bad, score=score)


def winners(history):
    qualified = [x for x in history if x['selection']['qualified']]
    choices = dict(
        common=max(qualified or history, key=lambda x: x['selection']['score']),
        local=max(history, key=lambda x: x['metrics']['local']),
    )
    if history[0]['metrics']['global_f1'] is not None:
        choices['global'] = max(history, key=lambda x: x['metrics']['global_f1'])
    return {k: v['epoch'] for k, v in choices.items()}


def check_best(path, state):
    c = state['config']
    history = read(path / 'history.json')
    if (
        c['version'] != VERSION
        or len(history) != c['settings']['training']['epochs']
        or c != read(path / 'manifest.json')
        or state.get('role') != 'common'
    ):
        raise ValueError('Wrong version or incomplete best checkpoint')
    for epoch, row in enumerate(history, 1):
        metrics = measurements(**row['validation'])
        expected = select(metrics, c['settings']['selection'], c['reference'])
        if epoch != row['epoch'] or metrics != row['metrics'] or expected != row['selection']:
            raise ValueError('Invalid validation history')
    chosen = history[winners(history)['common'] - 1]
    status = 'qualified' if chosen['selection']['qualified'] else 'not_qualified'
    if (
        state['epoch'] != chosen['epoch']
        or state['score'] != chosen['selection']['score']
        or state['selection_status'] != status
    ):
        raise ValueError('Wrong selected epoch or qualification')
    return chosen


def reference_for(root, cfg, seed, name, contract):
    a = cfg['architecture']
    if (
        not a['global']['enabled']
        and a['region']['object_sum_branch']
        and a['hidden_dim'] == a['memory_dim'] == 256
        and a['region_layers'] == 2
        and a['local_layers'] == 2
        and a['local_refine_layers'] == 1
        and cfg['training']['mask_protocol'] == 'field_mask_v1'
    ):
        return None
    path = root / 'E1' / f'seed_{seed}' / name
    state = load(path / 'best_common.pt')
    row = check_best(path, state)
    ref = state['config']
    if (
        ref['seed'] != seed
        or ref['name'] != name
        or ref['protocol'] != contract
        or ref['reference'] is not None
        or ref['settings']['architecture']['global']['enabled']
    ):
        raise ValueError('Need a frozen E1 reference with identical seed, data, text and scoring')
    return dict(epoch=row['epoch'], metrics=row['metrics'], config_id=identity(ref))
