#!/usr/bin/env python3
"""Download the pinned official CPU ranker (no model code or torch required)."""
import argparse
from pathlib import Path
import sys
from urllib.request import urlretrieve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.reasoning.candidate_ranker import MODEL_ID, REVISION, FILES
from cognitive_vln.reasoning import candidate_supplement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["ettin","blink","potion-2m","potion-4m"],default="ettin")
    parser.add_argument("--output")
    args = parser.parse_args()
    repo, revision, files, output = (candidate_supplement.MODEL_ID,candidate_supplement.REVISION,candidate_supplement.FILES,"models/comparison/blink-8m-int8") if args.model=="blink" else (MODEL_ID,REVISION,FILES,"models/ettin-reranker-17m-v1")
    if args.model.startswith("potion-"):
        repo,revision=candidate_supplement.STATIC_MODELS[args.model]
        files=candidate_supplement.FILES
        output=f"models/comparison/{args.model}"
    for filename in files:
        path = Path(args.output or output) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            temp = path.with_suffix(path.suffix + ".part")
            urlretrieve(f"https://huggingface.co/{repo}/resolve/{revision}/{filename}", temp)
            temp.replace(path)
        print(path)


if __name__ == "__main__":
    main()
