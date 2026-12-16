"""Partition the current official MP3D training conversion by building."""
import argparse
import json
import os
import random
from pathlib import Path


def prepare(conversion, output, train_scenes, val_scenes, test_scenes=0, seed=173):
    conversion, output = Path(conversion).resolve(), Path(output).resolve()
    data = json.loads(conversion.read_text(encoding='utf-8'))
    if data.get('protocol') != 'official_mp3d_training_map_v1' or data.get('split') != 'train':
        raise ValueError('expected current official TRAIN conversion manifest')
    counts = (train_scenes, val_scenes, test_scenes)
    if min(train_scenes, val_scenes) < 1 or test_scenes < 0 or sum(counts) > len(data['scenes']):
        raise ValueError('invalid building split counts')
    names = sorted(data['scenes']); random.Random(seed).shuffle(names)
    result = {}; offset = 0
    for split, count in zip(('train','val','test'), counts):
        rows = []
        for scene in sorted(names[offset:offset+count]):
            p = (conversion.parent / data['scenes'][scene]['map']).resolve(strict=True)
            payload = json.loads(p.read_text(encoding='utf-8')); source = payload.get('source', {})
            if payload.get('schema_version') != 7 or Path(source.get('scene','')).stem != scene or source.get('official_training_only') is not True or source.get('uses_reference_geometry') is not True or source.get('dataset_split') != 'train':
                raise ValueError(f'invalid official training map: {scene}')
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
