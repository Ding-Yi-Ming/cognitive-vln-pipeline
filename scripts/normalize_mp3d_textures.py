#!/usr/bin/env python3
"""Decode MP3D legacy Basis textures to standard PNG glTF images, without mesh edits.

Requires Pillow and the official Basis Universal 'basisu' CLI in PATH (or --basisu).
Input and output must be different files. Retain the matching original NavMesh.
The conversion decodes already-compressed texels; it does not restore original
JPEGs or fill holes in the scene. Use only for controlled rendering A/B tests.

Example:
    python scripts/normalize_mp3d_textures.py original/scene.glb test/scene.glb

"""
import argparse
import hashlib
import json
from io import BytesIO
import re
from pathlib import Path
import struct
import subprocess
import tempfile

from PIL import Image, ImageOps

BASIS_EXT = "GOOGLE_texture_basis"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read_glb(path):
    raw = Path(path).read_bytes()
    if len(raw) < 28 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError("Expected a valid GLB v2 file")
    jsize, jtype = struct.unpack_from("<I4s", raw, 12)
    if jtype != b"JSON":
        raise ValueError("Missing JSON chunk")
    bsize, btype = struct.unpack_from("<I4s", raw, 20 + jsize)
    off = 28 + jsize
    if btype != b"BIN\0" or off + bsize != len(raw):
        raise ValueError("Expected a single embedded BIN chunk")
    doc = json.loads(raw[20:20+jsize])
    if len(doc.get("buffers", [])) != 1 or doc["buffers"][0].get("uri"):
        raise ValueError("Only self-contained MP3D GLB buffers are supported")
    return raw, doc, raw[off:]

def payload(doc, buf, i):
    v = doc["bufferViews"][i]
    if v["buffer"] != 0:
        raise ValueError("Unsupported external buffer")
    start = v.get("byteOffset", 0)
    end = start + v["byteLength"]
    if start < 0 or end > len(buf):
        raise ValueError("Invalid buffer view extent")
    return buf[start:end]

def pack(doc, buf):
    j = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    j += b" " * (-len(j) % 4)
    buf += b"\0" * (-len(buf) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28+len(j)+len(buf)) +
            struct.pack("<I4s", len(j), b"JSON") + j +
            struct.pack("<I4s", len(buf), b"BIN\0") + buf)

def normalize(source, output, decoder):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.exists():
        raise ValueError("Refusing to overwrite an asset; choose a new output file")
    original, doc, buf = read_glb(source)
    images = doc.get("images", [])
    basis_ids = [i for i, im in enumerate(images) if im.get("mimeType") == "image/x-basis"]
    if not basis_ids:
        raise ValueError("No legacy Basis textures found")
    if any(m.get("alphaMode", "OPAQUE") != "OPAQUE" for m in doc.get("materials", [])):
        raise ValueError("This MP3D converter only supports opaque texture materials")
    views = [images[i]["bufferView"] for i in basis_ids]
    image_views = set(views)
    if len(views) != len(image_views):
        raise ValueError("Shared compressed image buffer views are unsupported")
    # Ensure image data and geometry cannot share or overlap a buffer view.
    if any(a.get("bufferView") in image_views or "sparse" in a for a in doc.get("accessors", [])):
        raise ValueError("Unexpected shared/sparse geometry buffers")
    ranges = []
    for v in doc["bufferViews"]:
        start = v.get("byteOffset", 0)
        ranges.append((start, start + v["byteLength"]))
    for i in image_views:
        a, b = ranges[i]
        if any(i != k and max(a, c) < min(b, d) for k, (c, d) in enumerate(ranges)):
            raise ValueError("Image buffer overlaps another buffer view")
    # Keep original mesh/material/UV definitions and all non-image bytes unchanged.
    geometry_hashes = {i: sha(payload(doc, buf, i)) for i in range(len(ranges)) if i not in image_views}
    original_struct = {k: json.dumps(doc.get(k), sort_keys=True) for k in ("accessors", "meshes", "nodes", "materials", "scenes", "samplers")}
    with tempfile.TemporaryDirectory(prefix="mp3d-basis-") as tmp:
        root = Path(tmp)
        source_names = []
        for i in basis_ids:
            name = f"tex{i:03d}.basis"
            (root/name).write_bytes(payload(doc, buf, images[i]["bufferView"]))
            source_names.extend(["-file", name])
        run = subprocess.run([*decoder, "-unpack", "-no_ktx", "-etc1_only", *source_names],
                             cwd=root, check=True, stdout=subprocess.PIPE, text=True)
        # Legacy MP3D Basis files use OpenGL texture orientation. Restore standard
        # glTF image orientation according to the source decoder's header flag.
        reports = {}
        for segment in re.split(r'(?=Input file ")', run.stdout):
            name = re.search(r'Input file "tex(\d+)\.basis"', segment)
            info = re.search(r'Y Flipped:\s*([01]), Has alpha slices:\s*([01])', segment)
            count = re.search(r'Total images:\s*(\d+)', segment)
            if name and info and count:
                if info[2] != "0" or count[1] != "1":
                    raise ValueError("Only opaque single-image Basis textures are supported")
                reports[int(name[1])] = info[1] == "1"
        if set(reports) != set(basis_ids):
            raise RuntimeError("Decoder did not report orientation of all input textures")
        decoded = {}
        for i in basis_ids:
            candidates = list(root.glob(f"tex{i:03d}_unpacked_rgb_*_0_0000.png"))
            if len(candidates) != 1:
                raise RuntimeError(f"Expected exactly one top-level RGB PNG for texture {i}")
            data = candidates[0].read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) < 33:
                raise RuntimeError(f"Invalid decoded PNG for texture {i}")
            with Image.open(BytesIO(data)) as image:
                image.load()
                if image.mode not in ("RGB", "RGBA"):
                    raise ValueError("Expected RGB decoded texture")
                rgb = image.convert("RGB")
                if reports[i]:
                    rgb = ImageOps.flip(rgb)
                encoded = BytesIO()
                rgb.save(encoded, format="PNG")
            decoded[images[i]["bufferView"]] = encoded.getvalue()
            images[i]["mimeType"] = "image/png"
        for tex in doc.get("textures", []):
            ext = tex.get("extensions", {})
            old = ext.pop(BASIS_EXT, None)
            if old is not None:
                idx = old["source"]
                if idx not in basis_ids:
                    raise ValueError("Legacy texture extension references a non-Basis image")
                tex["source"] = idx
            if not ext:
                tex.pop("extensions", None)
        for key in ("extensionsUsed", "extensionsRequired"):
            if key in doc:
                doc[key] = [x for x in doc[key] if x != BASIS_EXT]
                if not doc[key]:
                    doc.pop(key)
        # Preserve every unknown/geometry byte in the original BIN chunk; append only PNGs.
        # The old Basis payload bytes become unreferenced so source data is recoverable.
        newbuf = bytearray(buf)
        for i, data in decoded.items():
            newbuf.extend(b"\0" * (-len(newbuf) % 4))
            view = doc["bufferViews"][i]
            view["byteOffset"], view["byteLength"] = len(newbuf), len(data)
            newbuf.extend(data)
        doc["buffers"][0]["byteLength"] = len(newbuf)
        out = pack(doc, bytes(newbuf))
        if (not all(sha(payload(doc, newbuf, i)) == h for i, h in geometry_hashes.items()) or
                not all(json.dumps(doc.get(k), sort_keys=True) == v for k, v in original_struct.items())):
            raise RuntimeError("Mesh/geometry definitions were modified")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as f:
            f.write(out)
    # Re-read serialized output and verify geometry buffers a second time.
    _, final, final_buf = read_glb(output)
    if not all(sha(payload(final, final_buf, i)) == h for i, h in geometry_hashes.items()):
        raise RuntimeError("Geometry verification failed")
    return {"source": str(source), "source_sha256": sha(original), "output": str(output),
            "output_sha256": sha(out), "converted_textures": len(basis_ids), "vertically_restored_textures": sum(reports.values()),
            "non_texture_buffer_views_verified": len(geometry_hashes),
            "triangles": sum(final["accessors"][p["indices"]]["count"]//3 for m in final["meshes"] for p in m["primitives"]),
            "source_bytes": len(original), "output_bytes": len(out)}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--basisu", default="basisu", help="Path to official Basis Universal decoder")
    p.add_argument("--decoder-arg", action="append", default=[], help="Additional decoder launcher argument")
    a = p.parse_args()
    print(json.dumps(normalize(a.source, a.output, [a.basisu,*a.decoder_arg]), indent=2))
