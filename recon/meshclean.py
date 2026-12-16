"""A closed, low-poly mesh without rounding anything off: biggest piece, MeshFix repair, fewer triangles, print checks."""
import numpy as np


def largest_piece(mesh):
    """The biggest connected piece; floating bits are dropped."""
    parts = mesh.split(only_watertight=False)
    return max(parts, key=lambda m: len(m.faces)) if len(parts) > 1 else mesh


def largest_component(vertices, faces):
    """The biggest piece, without flat or repeated triangles."""
    import trimesh
    m = trimesh.Trimesh(vertices, faces, process=True)          # merges duplicate vertices
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    m = largest_piece(m)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def repair(vertices, faces):
    """MeshFix: removes self-intersections and closes holes, giving one closed solid."""
    import pymeshfix
    v, f = pymeshfix.clean_from_arrays(vertices, faces)
    return np.asarray(v, float), np.asarray(f, np.int64)


def repair_checked(vertices, faces):
    """MeshFix, unless it destroys the shape, and whether it was used."""
    # on thin double walls, like a glass, MeshFix can delete almost everything
    v, f = repair(vertices, faces)
    # kept only if at least half the triangles and 90 % of the size survive
    kept = len(f) >= 0.5 * len(faces) and len(v) > 0 and \
        np.ptp(v, axis=0).max() >= 0.9 * np.ptp(vertices, axis=0).max()
    return (v, f, True) if kept else (vertices, faces, False)


def validate(vertices, faces):
    """The checks that matter for printing: closed, triangles facing the same way, a real volume."""
    import trimesh
    tm = trimesh.Trimesh(vertices, faces, process=True)
    trimesh.repair.fix_normals(tm)
    checks = {
        "triangles": len(tm.faces),
        "watertight": bool(tm.is_watertight),
        "winding_consistent": bool(tm.is_winding_consistent),
        "is_volume": bool(tm.is_volume),
    }
    return tm, checks


def reduce_keep_detail(vertices, faces, target_faces, log=print):
    """Fewer triangles without rounding anything off, closed and checked."""
    # only quadric edge collapse, no smoothing, so sharp parts like a can's rim keep their triangles
    import pymeshlab as ml
    vertices, faces = largest_component(vertices, faces)
    full = vertices, faces
    if len(faces) > 4 * target_faces:                 # repair is slow on huge meshes: reduce first
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(vertices, faces))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(2 * target_faces), preservetopology=True,
                                                    preservenormal=True, qualitythr=0.3)
        m = ms.current_mesh()
        vertices, faces = np.asarray(m.vertex_matrix(), float), np.asarray(m.face_matrix(), np.int64)
    vertices, faces, ok = repair_checked(vertices, faces)
    if not ok and len(full[1]) > len(faces):
        log("repair destroyed the reduced mesh; repairing the full mesh first (slower)")
        vertices, faces, ok = repair_checked(*full)
    if not ok:
        log("repair would destroy this mesh; kept unrepaired (it may not be closed)")
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertices, faces))
    for _ in range(4):                    # one pass can stop early on a big mesh: repeat while it helps
        before = ms.current_mesh().face_number()
        if before <= 1.05 * target_faces:
            break
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces), preservetopology=True,
                                                    preservenormal=True, qualitythr=0.3)
        if ms.current_mesh().face_number() >= 0.98 * before:
            break
    ms.meshing_re_orient_faces_coherently()
    m = ms.current_mesh()
    tm, checks = validate(np.asarray(m.vertex_matrix(), float), np.asarray(m.face_matrix(), np.int64))
    if not checks["is_volume"]:
        v, f, ok = repair_checked(np.asarray(tm.vertices), np.asarray(tm.faces))
        if ok:
            tm, checks = validate(v, f)
    return np.asarray(tm.vertices, float), np.asarray(tm.faces, np.int64), checks


