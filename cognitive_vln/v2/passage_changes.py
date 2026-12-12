"""World-aligned change records for local elevation-passage searches.

Raw height changes are recorded at insertion; derived raster changes are
recorded at the connected-map boundary (connectivity can change far away).
The fixed-size tile snapshots compare actual detector inputs, not ray counts.
"""
from collections import defaultdict
import numpy as np


class PassageChanges:
    def __init__(self, tile_cells):
        self.n = tile_cells
        self.column_source = None
        self.column_snapshot = {}
        self.height_index = defaultdict(set)
        self.veto_snapshot = {}
        self.raster_snapshot = {}
        self.origins = {}

    def tile(self, key):
        return tuple(int(v) // self.n for v in key)

    def update_columns(self, evidence, *, consume=True):
        # A loaded/replaced column dictionary needs a complete first index.
        source = evidence.columns
        journal = getattr(evidence, '_changed_columns', None)
        if self.column_source is not source or journal is None:
            keys = set(self.column_snapshot) | set(source)
        else:
            keys = set(journal)
        self.column_source = source
        dirty = set()
        for key in keys:
            old = self.column_snapshot.get(key, frozenset())
            new = frozenset(source.get(key, ()))
            if old == new:
                continue
            dirty.add(self.tile(key))
            for h in old - new:
                self.height_index[h].discard(key)
                if not self.height_index[h]:
                    del self.height_index[h]
            for h in new - old:
                self.height_index[h].add(key)
            if new:
                self.column_snapshot[key] = new
            else:
                self.column_snapshot.pop(key, None)
        if consume and journal is not None:
            journal.difference_update(keys)
        return dirty, len(keys)

    def update_vetoes(self, fusion):
        current = {row['id']: (row['collision'] | fusion.hazards.keys(row['id'])) - row['walk']
                   for row in fusion.floors}
        dirty = {self.tile(key) for ident in self.veto_snapshot.keys() | current.keys()
                 for key in self.veto_snapshot.get(ident, set()) ^ current.get(ident, set())}
        self.veto_snapshot = current
        return dirty

    def update_rasters(self, floors):
        # Compare compact, world-aligned NumPy tiles instead of reconstructing
        # a Python dict and f.xyz() for every cell. Include changes in active
        # connectivity, support boundaries and walk offsets, even far from the
        # camera, and handle a shifted or shrunken raster origin exactly.
        n = self.n
        dirty = set()
        seen = set()
        compared = 0
        for f in floors:
            support = defaultdict(dict)
            support_xyz = getattr(f, "support_xyz", f.xyz)
            for key, y in getattr(f, "support_heights", {}).items():
                support[self.tile(key)][key] = y
            lo = np.asarray(f.origin, dtype=int)
            hi = lo + np.asarray(f.nav.shape, dtype=int)
            for x in range(lo[0] // n, (hi[0] - 1) // n + 1):
                for z in range(lo[1] // n, (hi[1] - 1) // n + 1):
                    tile = (x, z)
                    base = np.asarray(tile) * n
                    a = np.maximum(base, lo); b = np.minimum(base + n, hi)
                    src = tuple(slice(int(i), int(j)) for i, j in zip(a-lo, b-lo))
                    dst = tuple(slice(int(i), int(j)) for i, j in zip(a-base, b-base))
                    flag = (f.free[src].astype(np.uint8) | (f.nav[src].astype(np.uint8) << 1)
                            | (f.walk[src].astype(np.uint8) << 2)
                            | (f.support_boundary[src].astype(np.uint8) << 3))
                    if not flag.any():
                        continue
                    key = (f.id, tile)
                    seen.add(key); compared += 1
                    flags = np.zeros((n,n), np.uint8); flags[dst] = flag
                    heights = np.zeros((n,n), float)
                    h = np.where(f.free[src], f.heights[src], f.y) if f.heights is not None else f.y
                    heights[dst] = np.where(flag & 7, h, 0.)
                    offsets = np.zeros((n,n,2), float)
                    if f.offsets is not None:
                        offsets[dst] = np.where(f.nav[src][...,None], f.offsets[src], 0.)
                    measured = heights.copy() if tile in support else heights
                    for (i,j), y in support.get(tile, {}).items():
                        measured[i-base[0], j-base[1]] = y
                    state = (flags, heights, offsets, measured)
                    old = self.raster_snapshot.get(key)
                    if old is not None and all(np.array_equal(a,b) for a,b in zip(old,state)):
                        continue
                    self.raster_snapshot[key] = state
                    dirty.add(tile)
                    cells = np.argwhere(f.nav[src]) + (a-lo)
                    if len(cells):
                        self.origins[key] = [tuple(support_xyz(tuple(c))) for c in cells]
                    else:
                        self.origins.pop(key, None)
        for key in self.raster_snapshot.keys() - seen:
            dirty.add(key[1]); self.origins.pop(key, None)
            del self.raster_snapshot[key]
        return dirty, compared


class _HeightSet(set):
    """Keep direct column edits observable as well as normal batched fusion."""
    def __init__(self, values, notify):
        super().__init__(values)
        self.notify = notify

    def add(self, value):
        if value not in self:
            super().add(value); self.notify()

    def discard(self, value):
        if value in self:
            super().discard(value); self.notify()

    def remove(self, value):
        super().remove(value); self.notify()

    def pop(self):
        value = super().pop(); self.notify(); return value

    def clear(self):
        if self:
            super().clear(); self.notify()

    def _bulk(self, method, *values):
        before = set(self)
        method(*values)
        if self != before:
            self.notify()

    def update(self, *values):
        self._bulk(super().update, *values)

    def difference_update(self, *values):
        self._bulk(super().difference_update, *values)

    def intersection_update(self, *values):
        self._bulk(super().intersection_update, *values)

    def symmetric_difference_update(self, values):
        self._bulk(super().symmetric_difference_update, values)

    def __ior__(self, other):
        self.update(other); return self

    def __isub__(self, other):
        self.difference_update(other); return self

    def __iand__(self, other):
        self.intersection_update(other); return self

    def __ixor__(self, other):
        self.symmetric_difference_update(other); return self


class HeightColumns(dict):
    """Dictionary of sets with change notification; cold loads are reindexed."""
    def __init__(self, notify, values=()):
        super().__init__()
        self.notify = notify
        for key, value in dict(values).items():
            dict.__setitem__(self, key, self._wrap(key, value))

    def _wrap(self, key, value):
        return _HeightSet(value, lambda: self.notify({key}))

    def __missing__(self, key):
        value = self._wrap(key, ())
        dict.__setitem__(self, key, value)
        return value

    def __setitem__(self, key, value):
        if key in self and self[key] is value:
            return
        old = self.get(key, ())
        value = self._wrap(key, value)
        dict.__setitem__(self, key, value)
        if set(old) != value:
            self.notify({key})

    def __delitem__(self, key):
        old = self[key] if key in self else None
        dict.__delitem__(self, key)
        if old:
            self.notify({key})

    def pop(self, key, *default):
        if key not in self:
            return dict.pop(self, key, *default)
        value = self[key]; del self[key]; return value

    def popitem(self):
        key, value = dict.popitem(self)
        if value:
            self.notify({key})
        return key, value

    def clear(self):
        keys = {key for key, value in self.items() if value}
        dict.clear(self)
        self.notify(keys)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = set() if default is None else default
        return self[key]

    def __ior__(self, other):
        self.update(other); return self
