"""Real size after the scan from a ruler measurement or the label's volume, with no new run.

Run as  python -m recon.rescale outputs/models/<name> --height-mm 120 ; every model file is scaled to millimetres.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

from .export import yup_to_zup
from .measure import given_scale, size_text


def main_model(folder):
    """The result's name and its model, turned z up."""
    import trimesh
    folder = Path(folder)
    name = folder.name
    obj = folder / f"{name}.obj"
    if not obj.exists():
        raise SystemExit(f"{obj} not found: give a result folder, e.g. outputs/models/{name}")
    mesh = trimesh.load(obj, force="mesh", process=False)
    return name, trimesh.Trimesh(yup_to_zup(mesh.vertices), mesh.faces, process=False)


def scale_obj(path, factor):
    """Scale only the point lines of an OBJ; everything else stays as it is."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    out = []
    for line in lines:
        if line.startswith("v "):
            end = line[len(line.rstrip("\r\n")):]              # keep the file's own line endings
            parts = line.split()
            xyz = " ".join(f"{float(x) * factor:.6f}" for x in parts[1:4])
            rest = " ".join(parts[4:])                     # vertex colours, if any
            line = f"v {xyz}{' ' + rest if rest else ''}{end}"
        out.append(line)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("".join(out))


def scale_stl(path, factor):
    """Scale an STL file."""
    import trimesh
    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.apply_scale(factor)
    mesh.export(path)


def scale_glb(path, factor):
    """Scale a GLB through its top nodes, so meshes, textures and materials stay untouched."""
    data = Path(path).read_bytes()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:                                  # 'glTF'
        raise ValueError(f"{path} is not a GLB file")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20:20 + json_len])
    rest = data[20 + json_len:]                              # the binary chunk, unchanged
    scene = gltf.get("scenes", [{}])[gltf.get("scene", 0)]
    roots = scene.get("nodes", [])
    for i in roots:
        node = gltf["nodes"][i]
        if "matrix" in node:                                 # a 4 by 4 matrix stored by columns: scale the first 3 rows
            node["matrix"] = [v * factor if k % 4 < 3 else v for k, v in enumerate(node["matrix"])]
        else:                                                # scaling the shift and the scale gives the same world scale
            node["scale"] = [s * factor for s in node.get("scale", [1.0, 1.0, 1.0])]
            if "translation" in node:
                node["translation"] = [t * factor for t in node["translation"]]
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)                          # chunks are 4-byte aligned
    body = struct.pack("<II", len(text), json_type) + text + rest
    Path(path).write_bytes(struct.pack("<III", magic, version, 12 + len(body)) + body)


def rescale(folder, height_mm=None, width_mm=None, volume_ml=None, log=print):
    """Scale every model file of a result so the object has the given real size; gives the new size line."""
    # it can be run again with another measurement, since the scale comes from the model's current size
    folder = Path(folder)
    name, model = main_model(folder)
    found = given_scale(model, height_mm, width_mm, volume_ml)
    if found is None:
        raise SystemExit("give the real size: --height-mm, --width-mm or --volume-ml")
    factor, how = found
    if not np.isfinite(factor) or factor <= 0:
        raise SystemExit(f"cannot scale this model (factor {factor})")
    stl = folder / f"{name}.stl"
    if not stl.exists():                                     # a result made before STL was always written
        upright = model.copy()
        upright.vertices[:, 2] -= upright.vertices[:, 2].min()   # bottom on the build plate
        upright.export(stl)
        log(f"made {stl.name} (z-up, for slicers) from {name}.obj")
    done = []
    for f in (f"{name}.obj", f"{name}_textured.obj"):
        if (folder / f).exists():
            scale_obj(folder / f, factor)
            done.append(f)
    if (folder / f"{name}.stl").exists():
        scale_stl(folder / f"{name}.stl", factor)
        done.append(f"{name}.stl")
    for f in (f"{name}.glb", f"{name}_textured.glb"):
        if (folder / f).exists():
            scale_glb(folder / f, factor)
            done.append(f)
    model.apply_scale(factor)
    ml = model.volume / 1000 if model.is_watertight else None
    size = size_text(model.extents, ml, how)
    (folder / f"{name}_size.txt").write_text(size + "\n", encoding="utf-8")
    log(f"scaled x{factor:.4g}: " + ", ".join(done))
    log(f"size: {size}")
    return size


def main(argv=None):
    """The command line."""
    p = argparse.ArgumentParser(description="Scale a finished result to its real size (millimetres).")
    p.add_argument("folder", help="result folder, e.g. outputs/models/v7")
    p.add_argument("--height-mm", type=float, help="real height of the object")
    p.add_argument("--width-mm", type=float, help="real width: largest size seen from above (a can's diameter)")
    p.add_argument("--volume-ml", type=float, help="volume on the label of a closed container")
    args = p.parse_args(argv)
    rescale(args.folder, args.height_mm, args.width_mm, args.volume_ml)


if __name__ == "__main__":
    main()
