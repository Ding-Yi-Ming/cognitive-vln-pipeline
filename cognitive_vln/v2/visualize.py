"""Produce map-layer images and a separately marked simulator reference."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from ..habitat import Habitat
from ..io import read_json, write_json
from ..pipeline.cli import scene
from .build import load_map


def extent(floor):
    a=floor.origin*floor.cell
    b=(floor.origin+floor.free.shape)*floor.cell
    return (a[0],b[0],a[1],b[1])


def base(axis,floor,title, show_traversable=True):
    image=np.full((*floor.free.shape,3),[28,34,45],dtype=np.uint8)
    image[floor.free]=(192,214,232)
    if show_traversable:
        image[floor.nav]=(232,243,248)
    image[floor.occupied]=(145,69,63)
    axis.imshow(image.transpose(1,0,2),origin="lower",extent=extent(floor),interpolation="nearest")
    axis.set(title=title,xlabel="Habitat x (m)",ylabel="Habitat z (m)")
    axis.invert_yaxis()
    axis.set_aspect("equal")


def line(axis,points,**kwargs):
    values=np.asarray(points)
    axis.plot(values[:,0],values[:,2],**kwargs)


def graph(axis,nodes,edges,floor,**kwargs):
    for e in edges.values():
        if e["to"] > e["from"] and nodes[e["from"]]["floor"]==floor.id:
            line(axis,e["path"],**kwargs)


def save(out,name,func):
    fig,axis=plt.subplots(figsize=(11,5),layout="constrained")
    func(axis)
    fig.savefig(out/name,dpi=165)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/v2.json")
    p.add_argument("--map",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--v1")
    args=p.parse_args()
    cfg=read_json(args.config)
    data,floors=load_map(args.map)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    nodes,edges=data["geometry"]["nodes"],data["geometry"]["edges"]
    high=data["decision_graph"]
    for floor in floors:
        suffix=f"-floor{floor.id:02}.png"
        save(out,"occupancy"+suffix,lambda a:base(a,floor,"V2 occupancy • dark unknown / red occupied / white clear"))

        def low(a):
            base(a,floor,"V2 complete geometry • sensor-verified routes")
            graph(a,nodes,edges,floor,color="#538293",lw=.5)
            select=[n["position"] for n in nodes.values() if n["floor"]==floor.id]
            if select:
                xyz=np.asarray(select)
                a.scatter(xyz[:,0],xyz[:,2],c="#0072b5",s=9,zorder=3)

        def upper(a):
            base(a,floor,"V2 semantic decision graph • each arc expands to a verified geometry route")
            for e in high["edges"].values():
                if e["from"]<e["to"] and nodes[e["from"]]["floor"]==floor.id:
                    for k in e["geometry_edges"]:
                        line(a,edges[k]["path"],color="#407e8a",lw=.9)
            points=[nodes[n]["position"] for n in high["nodes"] if nodes[n]["floor"]==floor.id]
            if points:
                xyz=np.asarray(points)
                a.scatter(xyz[:,0],xyz[:,2],c="#ed9635",edgecolor="#784728",s=28,zorder=4)

        def semantics(a):
            base(a,floor,"V2 regions and evidence-bound landmarks")
            color=plt.get_cmap("tab10")
            for i,(rid,room) in enumerate(data["semantic"]["regions"].items()):
                points=np.array([n["position"] for n in nodes.values() if n["floor"]==floor.id and rid in n["regions"]])
                if len(points):
                    a.scatter(points[:,0],points[:,2],c=[color(i%10)],s=31,alpha=.77)
                    x,_,z=np.mean(points,axis=0)
                    a.text(x,z,rid,color="#111826",size=8,backgroundcolor="#f1f4f6")
            for eid,row in data["semantic"]["entities"].items():
                if row["position"] is not None and row["anchor"] and nodes[row["anchor"]]["floor"]==floor.id:
                    x,_,z=row["position"]
                    a.scatter([x],[z],c="#e0a332",s=10)
            for rel in data["semantic"]["relations"].values():
                for k in rel["edges"]:
                    if nodes[edges[k]["from"]]["floor"]==floor.id:
                        line(a,edges[k]["path"],color="#62329a",lw=1.,alpha=.45)

        for name,fun in [("geometry",low),("high",upper),("semantics",semantics)]:
            save(out,name+suffix,fun)
        if args.v1:
            v1=read_json(args.v1)
            fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained",sharex=True,sharey=True)
            base(axes[0],floor,"V1 traversed edges • final V2 occupancy background")
            for e in v1["edges"].values():
                if abs(e["polyline"][0][1]-floor.y)<.48:
                    line(axes[0],e["polyline"],color="#366c93",lw=1.2)
            low(axes[1])
            x0,x1,z0,z1=extent(floor)
            axes[1].set(xlim=(x0,x1),ylim=(z1,z0))
            fig.savefig(out/("v1-v2"+suffix),dpi=165)
            plt.close(fig)
    audit=[]
    # Access to simulator mesh is confined to this optional reference/coverage diagnostic.
    with Habitat(scene(cfg).path,cfg["seed"],cfg["gpu"],sensors=cfg["sensors"]) as sim:
        min_bound,_=sim.pathfinder.get_bounds()
        for floor in floors:
            grid=sim.pathfinder.get_topdown_view(floor.cell,floor.y,.38)
            z,x=np.indices(grid.shape)
            worldx=min_bound[0]+floor.cell*(x+.5)
            worldz=min_bound[2]+floor.cell*(z+.5)
            fx=np.floor(worldx/floor.cell).astype(int)-floor.origin[0]
            fz=np.floor(worldz/floor.cell).astype(int)-floor.origin[1]
            inside=(fx>=0)&(fx<floor.free.shape[0])&(fz>=0)&(fz<floor.free.shape[1])
            match=np.zeros_like(grid)
            match[inside]=floor.free[fx[inside],fz[inside]]
            audit.append({"floor":floor.id,"reference_navigable_m2":float(grid.sum()*floor.cell**2),
                          "observed_reference_fraction":float((match&grid).sum()/max(1,grid.sum())),
                          "source":"evaluation-only Habitat NavMesh reference slice"})
            def reference(a):
                a.imshow(grid,origin="lower",extent=(min_bound[0],min_bound[0]+grid.shape[1]*floor.cell,
                                                       min_bound[2],min_bound[2]+grid.shape[0]*floor.cell),
                         cmap="bone",interpolation="nearest")
                a.invert_yaxis()
                a.set(title="Habitat reference floor • diagnostic only",xlabel="x (m)",ylabel="z (m)")
            save(out,f"reference-floor{floor.id:02}.png",reference)
    write_json(out/"reference_coverage.json",audit)


if __name__=="__main__":
    main()
