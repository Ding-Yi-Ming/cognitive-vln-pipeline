"""Post-freeze Ground Truth audit. Never imported by mapping or review."""
import argparse
from pathlib import Path
import numpy as np
from ..io import read_json, write_json, file_digest
from .geometry import Floor

def open_pathfinder(path):
    import habitat_sim
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(path)):
        raise ValueError(f"unable to load official navmesh {path}")
    return pf


def audit_map(data,pf,start):
    """Compare a frozen graph raster with GT. No geometry or navigation outputs."""
    if data.get("schema_version") not in {5,6,7} or len(data["floor_maps"])!=1:
        raise ValueError("audit expects a current frozen single-floor evidence map")
    floor=Floor.load(data["floor_maps"][0]); cell=floor.cell
    start=np.asarray(start,dtype=np.float32)
    if not pf.is_navigable(start): raise ValueError("specified mapping start not in reference domain")
    island=int(pf.get_island(start))
    lo,hi=(np.asarray(p) for p in pf.get_bounds())
    origin=np.minimum(floor.origin,np.floor(lo[[0,2]]/cell).astype(int))
    end=np.maximum(floor.origin+floor.nav.shape,np.ceil(hi[[0,2]]/cell).astype(int))
    shape=tuple(end-origin); reference=np.zeros(shape,dtype=bool); other=reference.copy()
    for x,z in np.ndindex(shape):
        xc,zc=(np.asarray([x,z])+origin+.5)*cell
        p=np.asarray([xc,floor.y,zc],dtype=np.float32)
        if not pf.is_navigable(p,.5): continue
        snap=np.asarray(pf.snap_point(p))
        if not np.isfinite(snap).all(): continue
        if np.linalg.norm(snap[[0,2]]-p[[0,2]])>.01001 or abs(snap[1]-p[1])>.5: continue
        if int(pf.get_island(snap))==island:reference[x,z]=True
        else:other[x,z]=True
    if not reference.any():raise ValueError("no reference cells on the observed floor")
    sl=tuple(slice(i,i+n) for i,n in zip(floor.origin-origin,floor.nav.shape))
    nav=np.zeros(shape,dtype=bool); nav[sl]=floor.nav
    free=np.zeros(shape,dtype=bool);free[sl]=floor.free
    occ=np.zeros(shape,dtype=bool);occ[sl]=floor.occupied
    tp=int((nav&reference).sum());fp=int((nav&~reference).sum());fn=int((~nav&reference).sum())
    return {"purpose":"post_freeze_evaluation_only","policy_geometry_mode":data["settings"].get("geometry_mode","sensor_legacy"),
            "cell_m":cell,"reference_main_cells":int(reference.sum()),"reference_other_island_cells":int(other.sum()),
            "true_positive_cells":tp,"false_positive_cells":fp,"false_negative_cells":fn,
            "reference_coverage":tp/int(reference.sum()),"precision":tp/max(1,tp+fp),"iou":tp/max(1,tp+fp+fn),
            "sensor_free_but_not_navigation_cells":int((reference&free&~nav).sum()),
            "unobserved_reference_cells":int((reference&~nav&~free&~occ).sum()),
            "occupied_mismatch_cells":int((reference&~nav&occ).sum()),
            "wrong_island_navigation_cells":int((nav&other).sum())}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map",required=True);p.add_argument("--navmesh",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args(argv); path=Path(args.map).resolve();out=Path(args.output).resolve()
    if path==out:raise ValueError("audit cannot overwrite the frozen map")
    before=file_digest(path); data=read_json(path)
    src=data.get("source",{})
    if src.get("task_mapping_protocol")!="random_task_semantic_local_then_global" or src.get("whole_map_review_mode")!="gpt" or not data.get("exploration_audit",{}).get("ready"):
        raise ValueError("reference audit requires a current GPT-reviewed frozen map")
    start=src["mapping_start_xyz"]
    pf=open_pathfinder(args.navmesh);report=audit_map(data,pf,start)
    report.update(map_sha256=before,navmesh_sha256=file_digest(args.navmesh))
    if file_digest(path)!=before:raise ValueError("frozen map changed during audit")
    write_json(out,report)
