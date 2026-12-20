"""Semantic strokes on the full floor raster shown in station review."""
from copy import deepcopy

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from typing import Literal
from ..mapping.map_agent_models import ImagePoint
from ..mapping.semantic_cuts import components, on_floor


class PlanEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scope: str
    op: Literal["add","update","remove"]
    id: str | None = None
    points: list[ImagePoint] = Field(default_factory=list, max_length=6)
    kind: Literal["functional","doorway"] | None = None


def uv(floor, xz):
    return [((x/floor.cell)-origin)/size for x,origin,size in zip(xz,floor.origin,floor.nav.shape)]


def apply_edits(raw, scopes, floors, cuts, turn):
    edits = TypeAdapter(list[PlanEdit]).validate_python(raw)
    if not 1 <= len(edits) <= 12:
        raise ValueError("submit 1-12 edits")
    updated = deepcopy(cuts)
    touched = set()
    changed = set()
    for i,e in enumerate(edits):
        if e.scope not in scopes:
            raise ValueError("unknown scope")
        floor = floors[scopes[e.scope]["floor"]]
        key = e.id
        if e.op == "add":
            if key is not None or not e.kind:
                raise ValueError("add needs kind and no ID")
            key = f"plan_{turn}_{i}"
            if key in updated:
                raise ValueError("duplicate cut")
        elif key in touched or key not in on_floor(cuts,floor) or cuts[key]["confirmed"]:
            raise ValueError("use a displayed unconfirmed boundary once")
        touched.add(key)
        changed.add(e.scope)
        if e.op == "remove":
            if e.points or e.kind:
                raise ValueError("remove needs only scope, op and id")
            del updated[key]
            continue
        if len(e.points)<2 or any(a==b for a,b in zip(e.points,e.points[1:])):
            raise ValueError("use distinct endpoints")
        old=cuts.get(key,{})
        xz=[[float((v*n+o)*floor.cell) for v,n,o in zip(p,floor.nav.shape,floor.origin)] for p in e.points]
        updated[key]=dict(kind=e.kind or old["kind"], sides=old.get("sides",[]),
                          y=floor.y,xz=xz,confirmed=False,source="station_review",
                          scope=e.scope,points=e.points,ref=f"plan:{e.scope}:{turn}")
    for sid,scope in scopes.items():
        f=floors[scope["floor"]]
        cells=set(map(tuple,scope["cells"]))
        before, prior=components(f,cells,cuts)
        after, used=components(f,cells,updated)
        if sid not in changed and before!=after:
            raise ValueError("edit crosses another scope")
        if any(cuts[k]["confirmed"] for k in prior-used):
            raise ValueError("preserve confirmed separations")
        for i,e in enumerate(edits):
            key=e.id or f"plan_{turn}_{i}"
            if e.scope==sid and e.op!="remove" and key not in used:
                raise ValueError(f"stroke {i} did not separate {sid}; span the full opening")
        if sid in changed and before==after:
            raise ValueError("unchanged partition")
    return updated
