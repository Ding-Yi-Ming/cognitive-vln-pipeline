"""Static H3 has separate weight, target, memory and scoring contracts."""

import json
import math
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

VERSION = 'static-map-local-region-global-1'
MEMORY = 'static-map-memory-h3-v1'
EVAL = 'static-map-evaluation-h3-v1'
TARGETS = 'static-map-targets-h3-v1'
SELECTION = 'common_hierarchical_v1'
FIELD = 'field_mask_v1'
STRICT = 'strict_semantic_mask_v1'
CANDIDATES = ('legacy_5', 'hard_same_region', 'hard_distance', 'all_same_type')
LOSSES = (
    'category semantic numeric validity attributes kind edge_type relative link '
    'region_presence region_count global_presence global_count global_stats '
    'region_pair_region_only object_approach consistency'
).split()


def identity(value):
    """Stable identity for structured protocols / normalized strings, never file checksums."""
    return str(
        uuid5(
            NAMESPACE_URL,
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')),
        )
    )


def validate_architecture(a):
    g, r = a['global'], a['region']
    positive = [a[k] for k in ('hidden_dim', 'memory_dim', 'heads', 'edge_dim', 'ffn_multiplier')]
    positive += [r['max_tokens'], r['references_per_token'], g['num_tokens'], g.get('ffn_multiplier', 2)]
    depths = [a[k] for k in ('local_layers', 'region_layers', 'local_refine_layers')]
    if (
        any(type(v) is not int or v <= 0 for v in positive)
        or any(type(v) is not int or v < 0 for v in depths)
        or a['hidden_dim'] % a['heads']
        or not 0 <= a['dropout'] < 1
    ):
        raise ValueError('Invalid model dimensions, dropout or depth')
    if any(
        type(x) is not bool
        for x in (
            g['enabled'],
            g['feedback_from_exported_memory'],
            g['unassigned_summary'],
            r['object_sum_branch'],
        )
    ):
        raise ValueError('Expected boolean architecture flags')
    if (
        a['name'] != 'local_region_global'
        or r['target_scope'] != 'direct_recorded_members'
        or g['input_regions'] != 'base_regions'
        or not g['unassigned_summary']
        or not g['feedback_from_exported_memory']
        or g['feedback'] not in ('none', 'gated')
        or not g['enabled']
        and g['feedback'] != 'none'
        or g['pool'] not in ('attention_with_sum', 'mean_with_sum')
        or g['pool'] == 'mean_with_sum'
        and g['num_tokens'] != 1
    ):
        raise ValueError('Inconsistent hierarchy or global feedback')


def validate(c):
    if c.get('config_version') != 'static-map-h3-config-v1':
        raise ValueError('Expected H3 configuration')
    if 'historical_revision' in c:
        raise ValueError('E0 is archival only. Run its original config at ' + c['historical_revision'])
    a, t, w, e, s, out = (
        c[k] for k in ('architecture', 'training', 'loss_weights', 'evaluation', 'selection', 'export')
    )
    validate_architecture(a)
    if (
        set(w) != set(LOSSES)
        or any(v < 0 or not math.isfinite(v) for v in w.values())
        or w['consistency']
        or not a['global']['enabled']
        and any(v for k, v in w.items() if k.startswith('global_'))
    ):
        raise ValueError('Invalid loss weights or inactive global branch')
    if (
        any(
            type(t[key]) is not int
            for key in ('pair_budget', 'epochs', 'region_pair_budget', 'log_every')
        )
        or type(e['fixed_candidate_seed']) is not int
        or set(s['score_weights'])
        != {'region_presence_macro_f1', 'region_count_quality', 'region_pair_region_only_macro_f1'}
        or any(x < 0 for x in s['score_weights'].values())
        or any(
            s[k] < 0
            for k in (
                'max_object_macro_f1_drop',
                'horizontal_absolute_floor_m',
                'max_hard_link_mrr_drop',
                'max_horizontal_error_relative_increase',
            )
        )
    ):
        raise ValueError('Invalid budgets, score weights or fidelity limits')
    if (
        t['precision'] not in ('bf16', 'fp32')
        or t['train_text_encoder']
        or t['mask_protocol'] not in (FIELD, STRICT)
        or t['link_negatives'] != 4
        or any(not 0 < t[k] < 1 for k in ('node_mask_rate', 'edge_mask_rate', 'warmup_fraction'))
        or any(
            t[k] <= 0
            for k in (
                'clip_norm',
                'learning_rate',
                'epochs',
                'pair_budget',
                'region_pair_budget',
                'clean_weight',
                'log_every',
            )
        )
        or t['weight_decay'] < 0
        or t['masked_weight'] < 0
    ):
        raise ValueError('Invalid optimization or input protocol')
    if (
        e['protocol'] != EVAL
        or e['semantic_mask_folds'] != 5
        or e['score_dtype'] != 'float32'
        or not e['strict_score_matmul']
        or e['tie_policy'] != 'strict_and_expected'
        or e['edge_mask_protocol'] != 'fixed_group_sampling_v1'
        or not set(CANDIDATES[:3]) <= set(e['candidate_protocols']) <= set(CANDIDATES)
        or s['protocol'] != SELECTION
        or s['reference'] != 'e1_no_global_same_seed'
        or not math.isclose(sum(s['score_weights'].values()), 1)
        or out
        != dict(
            memory_format=MEMORY,
            dtype='float32',
            include_exact_geometry=True,
            include_debug_tensors=False,
        )
    ):
        raise ValueError('Unsupported evaluation, selector or export protocol')
    identity(c)
    return c


def read_config(path):
    c = json.loads(Path(path).read_text())
    c['training'].setdefault('log_every', 10)
    c['architecture']['global'].setdefault('ffn_multiplier', 2)
    c['selection'].setdefault('horizontal_absolute_floor_m', 0.001)
    return validate(c)
