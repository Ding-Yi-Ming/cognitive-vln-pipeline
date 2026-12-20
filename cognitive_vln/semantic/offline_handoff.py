"""Read-only transfer of captured online knowledge into a fresh offline run."""
import fcntl
import json
from pathlib import Path
from .map_knowledge_state import MapKnowledgeState, SECTIONS

# Do not inherit an earlier map, phase, run identity, geometry or review budgets.
ONLINE_SECTIONS = (
    "evidence_index", "working_regions", "working_portals", "working_relations",
    "working_landmarks", "working_entity_assessments", "online_instances",
    "online_instance_history", "room_knowledge", "active_room", "knowledge_gaps",
    "perception_results", "area_bindings", "semantic_cuts", "joint_decisions", "joint_candidates",
    "observation_history", "tasks",
)

def restore_online_semantics(source_root, store):
    source = Path(source_root)
    if source.resolve() == store.root.resolve():
        return False
    journal = source / "knowledge_state_events.jsonl"
    snapshot = source / "knowledge_state.json"
    if not journal.exists():
        if snapshot.exists():
            raise ValueError("captured knowledge journal missing")
        # Old captures without a mapping agent remain usable, but do not
        # pretend that they provide online semantic evidence.
        print("No captured online knowledge journal; offline semantic reuse unavailable.")
        return False
    # The source archive is not modified. A torn record is not a committed
    # capture and must not silently lose its last semantic observation.
    lock_path = source / "knowledge_state.lock"
    with lock_path.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with journal.open("rb") as stream:
            first = stream.readline()
            if not first.endswith(b"\n"):
                raise ValueError("incomplete captured knowledge genesis")
            row = json.loads(first)
            if row.get("kind") != "genesis":
                raise ValueError("invalid captured knowledge genesis")
            state = row["state"]
            # Offline configuration may deliberately change review settings.
            # All other experiment identity fields must still agree.
            if (not SECTIONS <= state.keys() or state.get("revision") != 0
                    or any(state.get(k) != v for k,v in store.identity.items()
                           if k != "config_sha256")):
                raise ValueError("captured online knowledge identity mismatch")
            ids = {}
            for line in stream:
                if not line.endswith(b"\n"):
                    raise ValueError("incomplete captured knowledge journal")
                MapKnowledgeState._apply_row(state, ids, json.loads(line))
        if snapshot.exists():
            saved = json.loads(snapshot.read_text(encoding="utf-8"))
            if (saved.get("run_id") != state["run_id"]
                    or saved.get("revision",-1) > state["revision"]
                    or (saved["revision"] == state["revision"] and saved != state)):
                raise ValueError("captured knowledge snapshot/journal mismatch")
    updates = {key: state[key] for key in ONLINE_SECTIONS}
    # Only seed an empty offline run; never overwrite existing observations.
    if any(store.state[key] and store.state[key] != value
           for key,value in updates.items()):
        raise ValueError("offline run already contains different online knowledge")
    store.program_update(**updates)
    print("Restored captured online semantic evidence at revision",state["revision"])
    return True
