"""Freeze a validated schema-7 payload in the run store before atomic export."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4
from .map_knowledge_state import digest,atomic_json
from ..io import file_digest

def freeze_and_export(store,data,output):
    from .evaluate import validate_frozen_map
    output=Path(output)
    from ..mapping.token_ledger import TokenLedger
    atomic_json(store.root/"token_audit.json",TokenLedger(store.root).summary())
    payload=deepcopy(data)
    if payload.get("schema_version")!=7:raise ValueError("formal export requires schema 7")
    validate_frozen_map(payload,"map_only")
    if store.state["phase"]!="freeze":raise ValueError("run not in freeze phase")
    map_hash=digest(payload)
    store.apply_event(event_id=uuid4().hex,base_revision=store.state["revision"],
        source="freeze_validator",operation="freeze_schema7",evidence_refs=[],
        reason="reference-free geometry and semantic gates passed",
        updates={"frozen_map":{"sha256":map_hash,"payload":payload}})
    return export_frozen(store,output)

def export_frozen(store,output):
    output=Path(output)
    frozen=store.state["frozen_map"]
    if frozen is None or digest(frozen["payload"])!=frozen["sha256"]:
        raise ValueError("frozen payload absent or inconsistent")
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/"map.json",frozen["payload"])
    manifest={"run_id":store.state["run_id"],"state_revision":store.state["revision"],
              "schema_version":7,"payload_sha256":frozen["sha256"],
              "file_sha256":file_digest(output/"map.json"),
              "evidence_registry_sha256":digest(store.state["evidence_index"]),
              "unresolved_knowledge_gaps":sorted(k for k,v in store.state["knowledge_gaps"].items() if v.get("status") not in {"resolved","rejected"})}
    atomic_json(output/"freeze_manifest.json",manifest)
    return manifest
