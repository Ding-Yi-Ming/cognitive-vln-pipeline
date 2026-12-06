"""Export actual measured surfaces for inspection in CloudCompare/Open3D."""
import hashlib
from pathlib import Path
import numpy as np

from ..io import write_json
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers


def write_ply(path, vertices):
    dtype=np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),
                    ("red","u1"),("green","u1"),("blue","u1"),("instance_id","<i4")])
    n=sum(len(p) for p,_,_ in vertices)
    data=np.empty(n,dtype=dtype);start=0
    for xyz,color,index in vertices:
        end=start+len(xyz)
        for j,field in enumerate(("x","y","z")):
            data[field][start:end]=xyz[:,j]
        for j,field in enumerate(("red","green","blue")):
            data[field][start:end]=color[j]
        data["instance_id"][start:end]=index
        start=end
    with Path(path).open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 "comment actual measured voxel centers, not completed object geometry\n"
                 f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int instance_id\nend_header\n").encode())
        f.write(data.tobytes())


def export_instances(path, rows):
    vertices=[];index={}
    for i,(eid,row) in enumerate(sorted(rows.items()),1):
        cells=set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                for o in row["attributes"] if not o["values"].get("possible_reflection")))
        xyz=voxel_centers(cells,GRAPH_VOXEL_M)
        color=tuple(60+n%190 for n in hashlib.sha256(eid.encode()).digest()[:3])
        vertices.append((xyz,color,i))
        index[i]={"id":eid,"category":row["category"],"surface_voxels":len(cells),
                  "mask_ids":[o["values"].get("experiment_mask_id") for o in row["attributes"]]}
    write_ply(path,vertices)
    write_json(Path(path).with_suffix(".index.json"),index)
