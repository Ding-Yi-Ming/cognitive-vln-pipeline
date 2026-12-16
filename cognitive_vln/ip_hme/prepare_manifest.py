"""Partition the current official MP3D training conversion by building."""
import argparse
import json
import os
import random
from pathlib import Path


def partition(data, counts, seed):
    rng = random.Random(seed)
    names = sorted(data['scenes'])
    sampling = data.get('sampling')
    if not sampling:
        rng.shuffle(names)
        return names
    selected = sampling['selected']
    if (sampling['method'] != 'largest_island_area_rank_bins' or sorted(selected) != names
            or sum(counts) != len(names)):
        raise ValueError('sampled conversion must include exactly the requested buildings')
    areas = sampling['areas_m2']
    names.sort(key=lambda s: (areas[s], s))

    def holdout(count):
        n = len(names)
        chosen = [rng.choice(names[i*n//count:(i+1)*n//count]) for i in range(count)]
        for scene in chosen:
            names.remove(scene)
        return chosen

    val = holdout(counts[1])
    test = holdout(counts[2])
    return names + val + test


def prepare(conversion, output, train_scenes, val_scenes, test_scenes=0, seed=173):
    conversion, output = Path(conversion).resolve(), Path(output).resolve()
    data = json.loads(conversion.read_text(encoding='utf-8'))
    if data.get('protocol') != 'official_mp3d_training_map_v1' or data.get('split') != 'train':
        raise ValueError('expected current official TRAIN conversion manifest')
    counts = (train_scenes, val_scenes, test_scenes)
    if min(train_scenes, val_scenes) < 1 or test_scenes < 0 or sum(counts) > len(data['scenes']):
        raise ValueError('invalid building split counts')
    names = partition(data, counts, seed)
    result = {}; offset = 0
    for split, count in zip(('train','val','test'), counts):
        rows = []
        for scene in sorted(names[offset:offset+count]):
            p = (conversion.parent / data['scenes'][scene]['map']).resolve(strict=True)
            payload = json.loads(p.read_text(encoding='utf-8')); source = payload.get('source', {})
            if payload.get('schema_version') != 7 or Path(source.get('scene','')).stem != scene or source.get('official_training_only') is not True or source.get('uses_reference_geometry') is not True or source.get('dataset_split') != 'train':
                raise ValueError(f'invalid official training map: {scene}')
            if data.get('sampling') and source.get('navigation_map_protocol') != data['navigation_map_protocol']:
                raise ValueError(f'inconsistent navigation format: {scene}')
            rows.append({'scene':scene, 'map':os.path.relpath(p, output.parent)})
        result[split] = rows; offset += count
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--conversion', required=True); p.add_argument('--output', required=True)
    p.add_argument('--train-scenes', type=int, required=True); p.add_argument('--val-scenes', type=int, required=True)
    p.add_argument('--test-scenes', type=int, default=0); p.add_argument('--seed', type=int, default=173)
    a = p.parse_args(); prepare(a.conversion,a.output,a.train_scenes,a.val_scenes,a.test_scenes,a.seed)


if __name__ == '__main__': main()
