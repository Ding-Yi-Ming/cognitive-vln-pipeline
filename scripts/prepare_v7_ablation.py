"""Prepare matched four-arm configurations. Does not run or invent results."""
import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

ARMS={
    "core45_offline":(False,False,False,False),
    "gpt_landmarks":(True,False,False,True),
    "gpt_room_sufficiency":(True,True,False,True),
    "full_agent":(True,True,True,True),
}
FIELDS=("landmark_discovery","room_sufficiency","active_observation","online_perception")

def prepare(base,output):
    base=Path(base);output=Path(output)
    raw=base.read_bytes();config=json.loads(raw)
    output.mkdir(parents=True,exist_ok=True)
    manifest={"base_sha256":hashlib.sha256(raw).hexdigest(),"arms":{},"status":"configured_not_executed"}
    for arm,flags in ARMS.items():
        cfg=deepcopy(config);cfg["room_exploration"]=dict(zip(FIELDS,flags))
        encoded=(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n").encode()
        path=output/(arm+".json");path.write_bytes(encoded)
        manifest["arms"][arm]={"config":path.name,"sha256":hashlib.sha256(encoded).hexdigest(),"policy":cfg["room_exploration"]}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True);parser.add_argument("--output",required=True)
    args=parser.parse_args();prepare(args.config,args.output)
