"""Post-freeze Ground Truth audit. Never imported by mapping or review."""
import argparse
from pathlib import Path
import numpy as np
from ..io import read_json, write_json, file_digest
from .geometry import Floor, LAYER_HEIGHT_M

def open_pathfinder(path):
    import habitat_sim
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(path)):
        raise ValueError(f"unable to load official navmesh {path}")
    return pf


def audit_map(data,pf,start):
    """Compare a frozen graph raster with GT. No geometry or navigation outputs."""
    if data.get("schema_version") not in {5,6,7} or not data["floor_maps"]:
        raise ValueError("audit expects a current frozen evidence map")
    if data.get("source",{}).get("mapping_evidence_protocol")in {"height_layers_frontier_v1","height_layers_hazards_v2","range_ground_collision_v3","range_elevation_transitions_v4","range_support_boundaries_v5","range_visible_ground_contours_v6"} or len(data["floor_maps"])>1:
        return audit_layers(data,pf,start)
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


def audit_layers(data,pf,start):
    """Post-freeze only: compare matching world-height bins, including missing layers."""
    floors={f.id:f for f in map(Floor.load,data["floor_maps"])}
    cell=next(iter(floors.values())).cell
    if any(abs(f.cell-cell)>1e-8 for f in floors.values()):
        raise ValueError("inconsistent frozen map cell sizes")
    start=np.asarray(start,dtype=np.float32)
    if not pf.is_navigable(start): raise ValueError("specified mapping start not in reference domain")
    island=int(pf.get_island(start))
    lo,hi=(np.asarray(p) for p in pf.get_bounds())
    origin=np.min([np.floor(lo[[0,2]]/cell).astype(int),*[f.origin for f in floors.values()]],axis=0)
    end=np.max([np.ceil(hi[[0,2]]/cell).astype(int),*[f.origin+f.nav.shape for f in floors.values()]],axis=0)
    shape=tuple(end-origin)
    lower,upper=(int(np.floor(y/LAYER_HEIGHT_M+.5)) for y in (lo[1],hi[1]))
    stats=[]
    for ident in sorted(set(range(lower,upper+1))|floors.keys()):
        reference=np.zeros(shape,dtype=bool);other=reference.copy()
        for x,z in np.ndindex(shape):
            xc,zc=(np.asarray([x,z])+origin+.5)*cell
            p=np.asarray([xc,ident*LAYER_HEIGHT_M,zc],dtype=np.float32)
            if not pf.is_navigable(p,.5): continue
            snap=np.asarray(pf.snap_point(p))
            if not np.isfinite(snap).all(): continue
            if np.linalg.norm(snap[[0,2]]-p[[0,2]])>.01001: continue
            if int(np.floor(snap[1]/LAYER_HEIGHT_M+.5))!=ident: continue
            (reference if int(pf.get_island(snap))==island else other)[x,z]=True
        nav=np.zeros(shape,dtype=bool);free=nav.copy();occ=nav.copy();hazard=nav.copy();boundary=nav.copy()
        if ident in floors:
            f=floors[ident]
            sl=tuple(slice(i,i+n) for i,n in zip(f.origin-origin,f.nav.shape))
            nav[sl]=f.nav;free[sl]=f.free;occ[sl]=f.occupied;hazard[sl]=f.hazard;boundary[sl]=f.support_boundary
        if not (reference.any() or other.any() or ident in floors): continue
        stats.append({"floor_id":ident,"height_m":ident*LAYER_HEIGHT_M,
                      "reference_main_cells":int(reference.sum()),"reference_other_island_cells":int(other.sum()),
                      "true_positive_cells":int((nav&reference).sum()),"false_positive_cells":int((nav&~reference).sum()),
                      "false_negative_cells":int((~nav&reference).sum()),
                      "sensor_free_but_not_navigation_cells":int((reference&free&~nav).sum()),
                      "unobserved_reference_cells":int((reference&~nav&~free&~occ&~hazard&~boundary).sum()),
                      "confirmed_hazard_reference_mismatch_cells":int((reference&hazard).sum()),
                      "support_boundary_cells":int(boundary.sum()),
                      "support_boundary_reference_mismatch_cells":int((reference&boundary).sum()),
                      "occupied_mismatch_cells":int((reference&~nav&occ).sum()),
                      "wrong_island_navigation_cells":int((nav&other).sum())})
    keys=("reference_main_cells","reference_other_island_cells","true_positive_cells","false_positive_cells",
          "false_negative_cells","sensor_free_but_not_navigation_cells","unobserved_reference_cells",
          "occupied_mismatch_cells","wrong_island_navigation_cells","confirmed_hazard_reference_mismatch_cells",
          "support_boundary_cells","support_boundary_reference_mismatch_cells")
    totals={k:sum(row[k] for row in stats) for k in keys}
    if not totals["reference_main_cells"]: raise ValueError("no reference cells in sampled height layers")
    tp,fp,fn=(totals[k] for k in ("true_positive_cells","false_positive_cells","false_negative_cells"))
    return {"purpose":"post_freeze_evaluation_only","policy_geometry_mode":data["settings"].get("geometry_mode","sensor_legacy"),
            "cell_m":cell,"height_bin_m":LAYER_HEIGHT_M,"sampling_scope":"all reference height bins; nearest surface per XZ cell and bin",
            **totals,"reference_coverage":tp/totals["reference_main_cells"],"precision":tp/max(1,tp+fp),
            "iou":tp/max(1,tp+fp+fn),"layer_metrics":stats}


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
