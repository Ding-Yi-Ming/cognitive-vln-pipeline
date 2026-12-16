"""Run-local digest cache for immutable sensor artifacts.

A changed file identity, size, mtime or ctime invalidates the digest. Missing
files and modifications are still rejected by the existing provenance checks.
"""
from pathlib import Path
from ..io import file_digest

def verified_digest(path,cache):
    path=Path(path)
    key=str(path.resolve())
    def signature():
        st=path.stat()
        return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns
    before=signature()
    prior=cache.get(key)
    if prior is not None and prior[0]==before:return prior[1]
    value=file_digest(path)
    if signature()!=before:raise ValueError("artifact changed during digest")
    cache[key]=(before,value)
    return value
