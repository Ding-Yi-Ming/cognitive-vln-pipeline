"""Evaluate GPT room completion against independently prepared room-ID labels."""
import argparse
import json
from pathlib import Path
from cognitive_vln.mapping.room_sufficiency_metrics import evaluate_room_sufficiency

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms",required=True,help="room-knowledge.json from frozen map")
    parser.add_argument("--labels",required=True,help="JSON object room ID -> independent sufficiency boolean")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    rooms=json.loads(Path(args.rooms).read_text(encoding="utf-8"))
    labels=json.loads(Path(args.labels).read_text(encoding="utf-8"))
    report=evaluate_room_sufficiency(rooms,labels)
    Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
