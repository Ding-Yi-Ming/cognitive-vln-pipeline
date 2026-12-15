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
        import ast,base64
        source=(args.tokenizer_dir/"tokenization_kimi.py").read_text()
        # Same official literal pattern and BPE vocabulary as archive recount.py.
        # Never execute code from the archive or downloaded repository.
        pattern=next(n.value.args[0] for n in ast.walk(ast.parse(source))
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="pat_str")
        ranks={base64.b64decode(tok):int(i) for tok,i in
            (row.split() for row in (args.tokenizer_dir/"tiktoken.model").read_bytes().splitlines() if row.strip())}
        enc=tiktoken.Encoding(name="moonshot_k31pro",pat_str="|".join(ast.literal_eval(pattern)),
            mergeable_ranks=ranks,special_tokens={})
        encode=enc.encode_ordinary
    rows=compare(args.archive,encode)
    args.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":main()
