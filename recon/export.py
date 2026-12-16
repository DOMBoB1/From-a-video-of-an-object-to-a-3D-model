"""Write the results: the model files, the coloured model, the seen and guessed picture, and SfM's points and cameras."""
import json
from pathlib import Path

import numpy as np

ZUP_TO_YUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])   # x y z becomes x z minus y


def zup_to_yup(mesh):
    """A copy turned from z up (STL, printers) to y up (OBJ, GLB, viewers), colours kept."""
    m = mesh.copy()
    m.apply_transform(ZUP_TO_YUP)
    return m


def yup_to_zup(points):
    """Points of a y up model turned z up."""
    return np.asarray(points) @ ZUP_TO_YUP[:3, :3]


_PLY_RECORD = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])


def write_ply(path, points, colors):
    """Save coloured points as a binary PLY file."""
    points = np.asarray(points, np.float32)
    colors = np.asarray(colors, np.uint8)
    header = "\n".join([
        "ply", "format binary_little_endian 1.0",
        f"element vertex {len(points)}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue",
        "end_header", ""])
    data = np.empty(len(points), _PLY_RECORD)
    data["xyz"] = points
    data["rgb"] = colors
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def read_ply(path):
    """Read back a PLY written by write_ply."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        count_line = [line for line in header.decode().splitlines() if line.startswith("element vertex")][0]
        n = int(count_line.split()[-1])
        data = np.frombuffer(f.read(n * _PLY_RECORD.itemsize), _PLY_RECORD)
    return data["xyz"].copy(), data["rgb"].copy()


def write_cameras_json(path, poses, K, frame_names):
    """Save the cameras and K as cameras.json, each camera's position too."""
    cameras = []
    for index in sorted(poses):
        R, t = poses[index]
        R = np.asarray(R)
        t = np.asarray(t)
        cameras.append({
            "frame": int(index),
            "name": frame_names[index],
            "R": R.tolist(),
            "t": t.tolist(),
            "center": (-R.T @ t).tolist(),
        })
    with open(path, "w") as f:
        json.dump({"K": np.asarray(K).tolist(), "cameras": cameras}, f, indent=1)


def load_sfm_poses(path):
    """The cameras and K from cameras.json."""
    with open(path) as f:
        data = json.load(f)
    poses = {c["frame"]: (np.array(c["R"]), np.array(c["t"])) for c in data["cameras"]}
    return poses, np.array(data["K"])


def make_upright(mesh, up):
    """Turn the model so up is z, centred, with its bottom at zero."""
    from scipy.spatial.transform import Rotation
    rot = Rotation.align_vectors([[0, 0, 1]], [up])[0].as_matrix()
    m = mesh.copy()
    m.vertices = (np.asarray(m.vertices) - m.bounding_box.centroid) @ rot.T
    m.vertices[:, 2] -= m.vertices[:, 2].min()
    return m


def export_model(mesh_zup, stem, formats=("obj",), scale=None):
    """Save OBJ and GLB y up for viewers and STL z up for printing, in millimetres when the scale is known."""
    model = mesh_zup.copy()
    if scale:
        model.apply_scale(scale)
    yup = zup_to_yup(model)
    if "obj" in formats:
        yup.export(f"{stem}.obj")
    if "glb" in formats:
        yup.export(f"{stem}.glb")
    if "stl" in formats:
        model.export(f"{stem}.stl")
    return model.extents


GLASS_ALPHA = 0.35          # --glass: how much of the colour a see-through model keeps


def export_textured(textured, stem, formats=("obj",), scale=1.0, glass=False):
    """Save the coloured model as _textured.glb and _textured.obj with its .mtl and .png; glass makes it see through."""
    from trimesh.exchange.obj import export_obj
    from trimesh.visual.material import PBRMaterial
    m = textured.copy()
    m.apply_scale(scale)
    if glass:
        m.visual.material = PBRMaterial(baseColorTexture=m.visual.material.image,
                                        baseColorFactor=[255, 255, 255, round(255 * GLASS_ALPHA)],
                                        alphaMode="BLEND", metallicFactor=0.0, roughnessFactor=0.05,
                                        doubleSided=True)
    else:                                # full brightness and matt, since the default shows the colours at 40 %
        m.visual.material = PBRMaterial(baseColorTexture=m.visual.material.image, baseColorFactor=[255] * 4,
                                        metallicFactor=0.0, roughnessFactor=0.9)
    m.apply_transform(ZUP_TO_YUP)
    stem = Path(f"{stem}_textured")
    ext = lambda e: stem.with_name(stem.name + e)   # noqa: E731  (not with_suffix, since a name like at_12.55.10 has dots)
    m.export(ext(".glb"))
    if "obj" in formats:
        text, files = export_obj(m, include_texture=True, return_texture=True, mtl_name=f"{stem.name}.mtl")
        ext(".obj").write_text(text)
        images = [k for k in files if not k.endswith(".mtl")]
        rename = {k: f"{stem.name}{'' if i == 0 else f'_{i}'}{Path(k).suffix}" for i, k in enumerate(images)}
        for fname, data in files.items():
            if fname in rename:                  # the texture image, named after the model
                (stem.parent / rename[fname]).write_bytes(data)
            else:                                # the material file: point it at the renamed image
                for old, new in rename.items():
                    data = data.replace(old.encode(), new.encode())
                if glass:                        # OBJ viewers read see through from d and Tr
                    data += f"\nd {GLASS_ALPHA}\nTr {1 - GLASS_ALPHA:.2f}\n".encode()
                (stem.parent / fname).write_bytes(data)
    return ext(".glb")


SEEN_COLOUR, GUESSED_COLOUR = (205, 205, 205), (225, 50, 50)        # grey and red


def save_coverage(model, face_seen, path, image, name, log=print):
    """Save _coverage.png: grey where the video saw the model, red where it is only guessed."""
    from .preview import save_preview
    seen = np.asarray(face_seen) >= 0.5
    area = np.asarray(model.area_faces)
    guessed = float(area[~seen].sum() / max(area.sum(), 1e-12))
    colours = np.where(seen[:, None], SEEN_COLOUR, GUESSED_COLOUR)
    save_preview(zup_to_yup(model), path, image=image,
                 title=f"{name}: grey = seen in the video, red = guessed ({guessed:.0%} of the surface)",
                 face_colors=colours)
    log(f"seen and guessed parts: {path} ({guessed:.0%} of the surface guessed)")
    return guessed
