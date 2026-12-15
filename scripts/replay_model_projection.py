"""Compare the actual production projection on a frozen request archive.

Usage: python scripts/replay_model_projection.py archive.zip --output report.json
Optional --tokenizer-dir points to the pinned official Kimi tokenizer used by
the archive's recount.py. No remote model call, image change, or log upload.
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile
from math import ceil
from copy import deepcopy

from cognitive_vln.mapping.model_context import project_prompt_context,compact_json
from cognitive_vln.mapping.token_ledger import context_metrics,text_estimate

def replay_input(context):
    # Offline analysis only: reconstruct the old archive's reference-only scope
    # from its own rows. Never add historical compatibility to production.
    full=deepcopy(context)
    if "local_frontier_candidates" not in full:
        ids=set(full.get("local_frontier_candidates_ids",[]))
        full["local_frontier_candidates"]=[r for r in full.get("frontier_catalog",[]) if r.get("id") in ids]
    return full

def compare(archive,encode=None):
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.startswith("evidence/") or not name.endswith("/input.json"):continue
            record=json.loads(z.read(name))
            old=record["context"]
            full=replay_input(old)
            projected=project_prompt_context(full)
            # Same system prompt and image attachments, isolate context.
            before=record["system"]+"\n"+json.dumps(old,ensure_ascii=False)
            after=record["system"]+"\n"+compact_json(projected)
            def measure(s):return len(encode(s)) if encode else text_estimate(s)
            row={"request":name,"images_unchanged":len(record["images"]),
                 "measurement":"provided tokenizer text only" if encode else "utf8_bytes_divided_by_4_not_tokenizer_text_only",
                 "before_text":measure(before),"after_text":measure(after),
                 "before_context_bytes":len(json.dumps(old,ensure_ascii=False).encode()),
                 "after_context_bytes":len(compact_json(projected).encode()),
                 **{k:v for k,v in context_metrics(full,projected).items() if not k.endswith("_estimates")}}
            row["text_reduction_fraction"]=1-row["after_text"]/max(1,row["before_text"])
            rows.append(row)
    return rows

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tokenizer-dir",type=Path)
    args=p.parse_args()
    encode=None
    if args.tokenizer_dir:
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        import ast
        source=(args.tokenizer_dir/"tokenization_kimi.py").read_text()
        # Reuse the archive's official tokenizer loader, not an approximate
        # unrelated tokenizer. See README of supplied archive for exact files.
        import tempfile,runpy
        with zipfile.ZipFile(args.archive) as z, tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"recount.py";path.write_bytes(z.read("recount.py"))
            namespace=runpy.run_path(str(path),run_name="replay_loader")
            loader=namespace.get("load_encoder") or namespace.get("encoder") or namespace.get("load_tokenizer")
            if not callable(loader):raise ValueError("archive tokenizer loader not found; inspect recount.py")
            enc=loader(args.tokenizer_dir)
            encode=enc.encode_ordinary if hasattr(enc,"encode_ordinary") else enc.encode
    rows=compare(args.archive,encode)
    args.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":main()
