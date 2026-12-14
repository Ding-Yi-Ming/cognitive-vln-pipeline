"""Camera-cell ownership and separately verified sparse geometry anchors."""
from heapq import heappush, heappop
from copy import deepcopy
from .evidence_registry import evidence_registry

class CameraViewIndex(dict):
    def __init__(self, rows):
        super().__init__((r,v["geometry_anchor_node"]) for r,v in rows.items()
                         if v["binding_status"]=="bound")
        self.rows=rows

    def cell(self,ref):
        return tuple(self.rows[ref]["camera_grid_cell"])

    def context(self,ref,nodes):
        row=self.rows[ref]
        return {"node":self[ref],"position":row["camera_pose_world"]["position"],
                "camera_pose_world":row["camera_pose_world"],
                "robot_pose_world":row["robot_pose_world"],
                "camera_grid_cell":row["camera_grid_cell"],
                "camera_floor_id":row["camera_floor_id"],
                "geometry_anchor_position":nodes[self[ref]]["position"]}

def safe_anchor(floor,cell,stations,allowed,maximum):
    costs={cell:0.}; queue=[(0.,cell)]
    while queue:
        d,p=heappop(queue)
        if d!=costs[p]:continue
        if p in stations:return stations[p]
        for q,length in floor.neighbors(p):
            total=d+length
            if q in allowed and total<=maximum and total<costs.get(q,float("inf")):
                costs[q]=total;heappush(queue,(total,q))
    return None

def bind_camera_views(frames,floors,regions,nodes,*,max_anchor_m=.95,registry=None,root=None):
    """Use measured camera XZ, base Y only as the rigid rig's floor-height reference."""
    rows=deepcopy(registry) if registry is not None else evidence_registry(frames,root=root)
    for row in rows.values():
        row.update(camera_floor_id=None,camera_grid_cell=None,camera_region=None,geometry_anchor_node=None)
    owner={}; cells_by_region={}; stations={}
    for rid,region in regions.items():
        cells={tuple(c) for c in region["cells"]}
        cells_by_region[rid]=cells
        for cell in cells:
            key=(region["floor"],cell)
            if key in owner:raise ValueError("overlapping region cells")
            owner[key]=rid
        stations[rid]={}
        for n in sorted(region["nodes"]):
            cell=tuple(nodes[n]["cell"])
            if cell in cells:stations[rid].setdefault(cell,n)
    for row in rows.values():
        row["binding_status"]="missing_camera_pose"
        pose,base=row["camera_pose_world"],row["robot_pose_world"]
        if row.get("source")=="matterport3d_original_rgbd":
            row["binding_status"]="original_photo_not_spatial_evidence";continue
        if row["rgb_role"]=="geometry_only" or not row["rgb_path"]:
            row["binding_status"]="not_semantic_rgb";continue
        if not pose:continue
        if row.get("camera_intrinsics") is None:
            row["binding_status"]="invalid_camera_intrinsics";continue
        if row.get("files_checked") and (not row.get("rgb_sha256") or not row.get("depth_sha256")):
            row["binding_status"]="missing_evidence_file";continue
        if not base:
            row["binding_status"]="missing_floor_height_reference";continue
        p=pose["position"]; candidates=[]
        for floor in floors:
            cell=floor.index(p);rid=owner.get((floor.id,cell))
            if rid is not None and floor.contains(cell) and abs(floor.xyz(cell)[1]-base["position"][1])<=.22:
                candidates.append((floor,cell,rid))
        if len(candidates)!=1:
            row["binding_status"]="ambiguous" if candidates else "outside_verified_cells";continue
        floor,cell,rid=candidates[0]
        row.update(camera_floor_id=int(floor.id),camera_grid_cell=list(map(int,cell)),camera_region=rid)
        for axis in (0,1):
            coord=p[0 if axis==0 else 2]/floor.cell-floor.origin[axis]
            if abs(coord-round(coord))>.02:continue
            neighbor=list(cell)
            neighbor[axis]=int(round(coord))-1 if cell[axis]==round(coord) else int(round(coord))
            other=owner.get((floor.id,tuple(neighbor)))
            if other is not None and other!=rid:
                row.update(binding_status="ambiguous",camera_region=None);break
        else:
            anchor=safe_anchor(floor,cell,stations[rid],cells_by_region[rid],max_anchor_m)
            row.update(geometry_anchor_node=anchor,binding_status="bound" if anchor else "no_safe_anchor")
    return rows
