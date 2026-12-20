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
    from ..mapping.processing_ledger import ProcessingLedger
    ledger=ProcessingLedger(store.root)
    processing={"protocol":"processing_ledger_v6","summary":ledger.summary(),"table_hashes":ledger.verify()}
    store.apply_event(event_id=uuid4().hex,base_revision=store.state["revision"],source="mapping_controller",operation="record_processing_manifest",evidence_refs=[],reason="validated immutable processing ledger",updates={"processing_manifest":processing})
    payload=deepcopy(data)
    from .online_semantic_transfer import PROTOCOL
    # Navigation-derived data must already reflect the transferred semantics.
    # Never mutate ownership or relations after the navigation graph is built.
    source=payload.setdefault("source",{})
    transfer_summary=source.get("online_semantic_transfer_summary",{})
    if (store.state.get("working_landmarks") or store.state.get("working_relations")) and (
            source.get("online_semantic_transfer_protocol")!=PROTOCOL or
            not isinstance(transfer_summary,dict) or "relations_added" not in transfer_summary):
        raise ValueError("online semantics must be transferred before navigation graph construction")
    payload.get("semantic",{}).pop("online_relation_audit",None)
    gaps=sorted(k for k,v in store.state["knowledge_gaps"].items() if v.get("status") not in {"resolved","rejected"})
    lineage=payload.get("source",{}).get("instance_lineage_summary",{})
    unresolved_portals=payload.get("semantic",{}).get("unresolved_online_portals",{})
    rooms=deepcopy(store.state.get("room_knowledge",{}))
    unresolved_rooms=sorted(k for k,v in rooms.items() if v.get("status")!="sufficient")
    payload.setdefault("semantic",{})["room_knowledge"]=rooms
    payload.setdefault("source",{})["room_knowledge_sha256"]=digest(rooms)
    payload["source"]["unresolved_room_ids"]=unresolved_rooms
    partial=bool(unresolved_rooms or payload.get("source",{}).get("unresolved_spatial_scopes") or payload.get("exploration_audit",{}).get("coverage_status")=="partial" or gaps or store.state.get("pending_reviews") or unresolved_portals or lineage.get("unresolved",0) or any(n for k,n in processing["summary"]["detection_status"].items() if k not in {"completed","completed_empty"}))
    # Native finalization is not permission to declare incomplete semantics
    # complete. Keep unresolved labels and region ownership explicit.
    if payload.get("source",{}).get("whole_map_review_mode")=="online_gpt_native_finalize":
        partial=bool(partial or transfer_summary.get("unresolved_landmark_records",0)
                     or (payload["source"].get("instance_labeling") or {}).get("unresolved_count",0)
                     or (payload["source"].get("online_finalization") or {}).get("pending_core_region_count",0))
    payload.setdefault("source",{})["processing_manifest"]=processing
    payload["source"]["freeze_status"]="partial" if partial else "complete"
    payload["source"]["unresolved_knowledge_gaps"]=gaps
    if payload.get("schema_version")!=7:raise ValueError("formal export requires schema 7")
    from .compact_map import compact_navigation_map
    payload=compact_navigation_map(payload)
    # Validate the graph that will actually be frozen and keep its connectivity report.
    validate_frozen_map(payload, "map_only", region_audit_path=output / "region_connectivity_audit.json")
    if store.state["phase"]!="freeze":raise ValueError("run not in freeze phase")
    map_hash=digest(payload)
    store.apply_event(event_id=uuid4().hex,base_revision=store.state["revision"],
        source="freeze_validator",operation="freeze_schema7",evidence_refs=[],
        reason="reference-free geometry and semantic gates passed",
        updates={"frozen_map":{"sha256":map_hash,"payload":payload,"freeze_revision":store.state["revision"]+1}})
    return export_frozen(store,output)

def export_frozen(store,output):
    output=Path(output)
    frozen=store.state["frozen_map"]
    if frozen is None or digest(frozen["payload"])!=frozen["sha256"]:
        raise ValueError("frozen payload absent or inconsistent")
    output.mkdir(parents=True,exist_ok=True)
    target=output/"map.json"
    if target.exists():
        import json
        if digest(json.loads(target.read_text(encoding="utf-8")))!=frozen["sha256"]:
            raise ValueError("refusing to overwrite a different frozen map")
    else:atomic_json(target,frozen["payload"])
    manifest={"run_id":store.state["run_id"],"state_revision":frozen.get("freeze_revision",store.state["revision"]),
              "schema_version":7,"payload_sha256":frozen["sha256"],
              "status":frozen["payload"].get("source",{}).get("freeze_status","legacy"),
              "processing_manifest":frozen["payload"].get("source",{}).get("processing_manifest",{}),
              "offline_input_manifest":frozen["payload"].get("source",{}).get("offline_input_manifest",{}),
              "room_knowledge_sha256":frozen["payload"].get("source",{}).get("room_knowledge_sha256"),
              "unresolved_room_ids":frozen["payload"].get("source",{}).get("unresolved_room_ids",[]),
              "file_sha256":file_digest(output/"map.json"),
              "evidence_registry_sha256":digest(store.state["evidence_index"]),
              "unresolved_knowledge_gaps":sorted(k for k,v in store.state["knowledge_gaps"].items() if v.get("status") not in {"resolved","rejected"})}
    atomic_json(output/"freeze_manifest.json",manifest)
    return manifest
