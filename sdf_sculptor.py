"""Vectorized 3D Signed Distance Field (SDF) Sculptor & Watertight STL Exporter.

Converts structured smooth-blended SDF sculpt operations (ellipsoids, tapered capsules,
rounded boxes, cones, tori, smooth unions, boolean subtractions, X-mirroring) into
smooth, watertight, manifold triangle meshes via Marching Cubes — ready for both
holographic WebGL display and 3D printing (.STL export).
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from skimage.measure import marching_cubes


def _euler_to_mat(rot: List[float]) -> np.ndarray:
    rx, ry, rz = float(rot[0]), float(rot[1]), float(rot[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _transform_pts(P: np.ndarray, center: List[float], rot: Optional[List[float]] = None) -> np.ndarray:
    q = P - np.array(center, dtype=np.float32)
    if rot and (rot[0] != 0 or rot[1] != 0 or rot[2] != 0):
        R = _euler_to_mat(rot)
        q = q @ R  # inverse rotation for row-vector points
    return q


def _sdf_ellipsoid(P: np.ndarray, center: List[float], radii: List[float], rot: List[float]) -> np.ndarray:
    q = _transform_pts(P, center, rot)
    r = np.maximum(np.array(radii, dtype=np.float32), 0.02)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def _sdf_round_box(P: np.ndarray, center: List[float], size: List[float], radius: float, rot: List[float]) -> np.ndarray:
    q = _transform_pts(P, center, rot)
    b = np.maximum(np.array(size, dtype=np.float32) * 0.5 - radius, 0.01)
    d = np.abs(q) - b
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=-1)
    inside = np.minimum(np.maximum(d[..., 0], np.maximum(d[..., 1], d[..., 2])), 0.0)
    return outside + inside - radius


def _sdf_tapered_capsule(P: np.ndarray, a: List[float], b: List[float], r1: float, r2: float) -> np.ndarray:
    pa = P - np.array(a, dtype=np.float32)
    ba = np.array(b, dtype=np.float32) - np.array(a, dtype=np.float32)
    baba = float(np.dot(ba, ba))
    if baba < 1e-6:
        return np.linalg.norm(pa, axis=-1) - max(r1, r2, 0.02)
    h = np.clip(np.sum(pa * ba, axis=-1) / baba, 0.0, 1.0)
    closest = pa - h[..., None] * ba
    r = r1 + (r2 - r1) * h
    return np.linalg.norm(closest, axis=-1) - np.maximum(r, 0.015)


def _sdf_torus(P: np.ndarray, center: List[float], major_r: float, minor_r: float, rot: List[float]) -> np.ndarray:
    q = _transform_pts(P, center, rot)
    qx = np.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2) - max(major_r, 0.02)
    return np.sqrt(qx ** 2 + q[..., 1] ** 2) - max(minor_r, 0.015)


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 1e-4:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -_smin(-a, -b, k)


def sanitize_sdf_op(obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    allowed_shapes = {"ellipsoid", "capsule", "round_box", "torus", "cone"}
    shape = str(obj.get("shape") or obj.get("type") or "ellipsoid").lower().strip()
    if shape == "sphere":
        shape = "ellipsoid"
    elif shape in ("box", "cube"):
        shape = "round_box"
    elif shape == "cylinder":
        shape = "capsule"
    if shape not in allowed_shapes:
        shape = "ellipsoid"

    op = str(obj.get("op", "smooth_union")).lower().strip()
    if op not in ("smooth_union", "union", "subtract", "smooth_subtract"):
        op = "smooth_union"

    def vec3(v, default):
        if not isinstance(v, (list, tuple)) or len(v) < 3:
            return list(default)
        out = []
        for i in range(3):
            try:
                x = float(v[i])
                out.append(max(-2.5, min(2.5, x)))
            except Exception:
                out.append(float(default[i]))
        return out

    def fnum(v, default, lo=0.0, hi=2.5):
        try:
            return max(lo, min(hi, float(v)))
        except Exception:
            return default

    clean: Dict[str, Any] = {
        "part": str(obj.get("part", "Sculpt"))[:40],
        "shape": shape,
        "op": op,
        "k": fnum(obj.get("k", 0.12), 0.12, 0.0, 0.5),
        "mirror_x": bool(obj.get("mirror_x", False)),
        "rot": vec3(obj.get("rot"), [0.0, 0.0, 0.0]),
    }

    if shape == "ellipsoid":
        clean["pos"] = vec3(obj.get("pos") or obj.get("center"), [0.0, 0.0, 0.0])
        r = obj.get("radii") or obj.get("size") or obj.get("r")
        if isinstance(r, (int, float)):
            rv = fnum(r, 0.3, 0.02, 1.8)
            clean["radii"] = [rv, rv, rv]
        else:
            clean["radii"] = [max(0.02, abs(x)) for x in vec3(r, [0.3, 0.3, 0.3])]
    elif shape == "round_box":
        clean["pos"] = vec3(obj.get("pos") or obj.get("center"), [0.0, 0.0, 0.0])
        clean["size"] = [max(0.04, abs(x)) for x in vec3(obj.get("size") or obj.get("radii"), [0.5, 0.5, 0.5])]
        clean["radius"] = fnum(obj.get("radius", 0.06), 0.06, 0.01, 0.4)
    elif shape in ("capsule", "cone"):
        clean["a"] = vec3(obj.get("a"), [0.0, -0.3, 0.0])
        clean["b"] = vec3(obj.get("b"), [0.0, 0.3, 0.0])
        clean["r1"] = fnum(obj.get("r1", obj.get("r", 0.15)), 0.15, 0.02, 1.2)
        clean["r2"] = fnum(obj.get("r2", clean["r1"]), clean["r1"], 0.015, 1.2)
    elif shape == "torus":
        clean["pos"] = vec3(obj.get("pos") or obj.get("center"), [0.0, 0.0, 0.0])
        clean["major_r"] = fnum(obj.get("major_r", 0.45), 0.45, 0.04, 1.6)
        clean["minor_r"] = fnum(obj.get("minor_r", 0.1), 0.1, 0.02, 0.6)

    return clean


def _eval_single_shape(P: np.ndarray, spec: Dict[str, Any], flip_x: bool = False) -> np.ndarray:
    s = spec["shape"]
    sx = -1.0 if flip_x else 1.0
    rot = list(spec.get("rot", [0.0, 0.0, 0.0]))
    if flip_x:
        rot = [rot[0], -rot[1], -rot[2]]

    if s == "ellipsoid":
        c = list(spec["pos"])
        c[0] *= sx
        return _sdf_ellipsoid(P, c, spec["radii"], rot)
    elif s == "round_box":
        c = list(spec["pos"])
        c[0] *= sx
        return _sdf_round_box(P, c, spec["size"], spec.get("radius", 0.06), rot)
    elif s in ("capsule", "cone"):
        a = list(spec["a"])
        b = list(spec["b"])
        a[0] *= sx
        b[0] *= sx
        return _sdf_tapered_capsule(P, a, b, spec["r1"], spec["r2"])
    elif s == "torus":
        c = list(spec["pos"])
        c[0] *= sx
        return _sdf_torus(P, c, spec["major_r"], spec["minor_r"], rot)
    return np.full(P.shape[:-1], 10.0, dtype=np.float32)


def evaluate_sdf_grid(ops: List[Dict[str, Any]], resolution: int = 72, pad: float = 0.25) -> Tuple[np.ndarray, float, np.ndarray]:
    """Evaluate all SDF operations on a tight 3D grid around the model."""
    if not ops:
        raise ValueError("No SDF operations provided")

    # Estimate bounding box from op parameters
    mins = np.array([1e9, 1e9, 1e9], dtype=np.float32)
    maxs = np.array([-1e9, -1e9, -1e9], dtype=np.float32)

    def include_pt(pt, r):
        nonlocal mins, maxs
        p = np.array(pt, dtype=np.float32)
        mins = np.minimum(mins, p - r)
        maxs = np.maximum(maxs, p + r)

    for op in ops:
        if op["op"] in ("subtract", "smooth_subtract"):
            continue
        sh = op["shape"]
        flips = (False, True) if op.get("mirror_x") else (False,)
        for fl in flips:
            sx = -1.0 if fl else 1.0
            if sh == "ellipsoid":
                c = [op["pos"][0] * sx, op["pos"][1], op["pos"][2]]
                include_pt(c, max(op["radii"]) + 0.1)
            elif sh == "round_box":
                c = [op["pos"][0] * sx, op["pos"][1], op["pos"][2]]
                include_pt(c, max(op["size"]) * 0.75 + 0.1)
            elif sh in ("capsule", "cone"):
                a = [op["a"][0] * sx, op["a"][1], op["a"][2]]
                b = [op["b"][0] * sx, op["b"][1], op["b"][2]]
                include_pt(a, op["r1"] + 0.1)
                include_pt(b, op["r2"] + 0.1)
            elif sh == "torus":
                c = [op["pos"][0] * sx, op["pos"][1], op["pos"][2]]
                include_pt(c, op["major_r"] + op["minor_r"] + 0.1)

    if mins[0] > 1e8:
        mins = np.array([-1.2, -1.2, -1.2], dtype=np.float32)
        maxs = np.array([1.2, 1.2, 1.2], dtype=np.float32)

    mins -= pad
    maxs += pad
    span = float(np.max(maxs - mins))
    center = (mins + maxs) * 0.5
    half = span * 0.5
    origin = center - half

    lin = np.linspace(-half, half, resolution, dtype=np.float32)
    X, Y, Z = np.meshgrid(lin + center[0], lin + center[1], lin + center[2], indexing="ij")
    P = np.stack([X, Y, Z], axis=-1)

    field = np.full((resolution, resolution, resolution), 10.0, dtype=np.float32)

    for spec in ops:
        d = _eval_single_shape(P, spec, flip_x=False)
        if spec.get("mirror_x"):
            d2 = _eval_single_shape(P, spec, flip_x=True)
            d = np.minimum(d, d2)

        kind = spec["op"]
        k = spec.get("k", 0.12)
        if kind == "union":
            field = np.minimum(field, d)
        elif kind == "smooth_union":
            field = _smin(field, d, k)
        elif kind == "subtract":
            field = np.maximum(field, -d)
        elif kind == "smooth_subtract":
            field = _smax(field, -d, k)

    # Guarantee closed watertight boundary at the edges of the voxel grid
    field[0, :, :] = np.maximum(field[0, :, :], 0.05)
    field[-1, :, :] = np.maximum(field[-1, :, :], 0.05)
    field[:, 0, :] = np.maximum(field[:, 0, :], 0.05)
    field[:, -1, :] = np.maximum(field[:, -1, :], 0.05)
    field[:, :, 0] = np.maximum(field[:, :, 0], 0.05)
    field[:, :, -1] = np.maximum(field[:, :, -1], 0.05)

    voxel_size = span / (resolution - 1)
    return field, voxel_size, origin


def build_mesh_from_ops(ops: List[Dict[str, Any]], resolution: int = 72, flat_base: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (verts [N,3], faces [M,3], normals [N,3]) normalized to ~2.3 units tall, centered at origin."""
    field, voxel_size, origin = evaluate_sdf_grid(ops, resolution=resolution)
    if float(np.min(field)) >= 0.0 or float(np.max(field)) <= 0.0:
        raise ValueError("Empty SDF surface")

    verts, faces, normals, _ = marching_cubes(field, level=0.0, spacing=(voxel_size, voxel_size, voxel_size))
    verts = verts.astype(np.float32) + origin.astype(np.float32)
    faces = faces.astype(np.int32)
    normals = normals.astype(np.float32)

    # Normalize to fit nicely in hologram stage (max dimension = 2.35 units, centered at 0)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = (vmin + vmax) * 0.5
    max_dim = float(np.max(vmax - vmin)) or 1.0
    scale = 2.35 / max_dim
    verts = (verts - center) * scale

    if flat_base:
        # Subtle flat print-bed bottom (flatten bottom 2% so it stands stably on a 3D printer)
        ymin = float(verts[:, 1].min())
        verts[:, 1] = np.maximum(verts[:, 1], ymin + 0.025)

    return verts, faces, normals


def export_binary_stl(verts: np.ndarray, faces: np.ndarray, target_height_mm: float = 100.0) -> bytes:
    """Export watertight triangle mesh to binary .STL scaled to target_height_mm for 3D printing (Z-up)."""
    # Convert from Three.js Y-up to 3D-printer Z-up: (x, y, z) -> (x, -z, y)
    v = np.empty_like(verts)
    v[:, 0] = verts[:, 0]
    v[:, 1] = -verts[:, 2]
    v[:, 2] = verts[:, 1]

    # Scale so Z height = target_height_mm and bottom sits at Z = 0
    zmin, zmax = float(v[:, 2].min()), float(v[:, 2].max())
    h = max(zmax - zmin, 1e-4)
    scale = target_height_mm / h
    v = v * scale
    v[:, 2] -= float(v[:, 2].min())

    tris = v[faces]  # (M, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    fn = np.cross(e1, e2)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(lens, 1e-8))

    n_tris = len(faces)
    header = b"Stark Hologram Forge Watertight 3D Print STL".ljust(80, b"\x00")
    out = bytearray(84 + n_tris * 50)
    out[0:80] = header
    struct.pack_into("<I", out, 80, n_tris)

    # Pack triangles efficiently via structured numpy array
    stl_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    arr = np.empty(n_tris, dtype=stl_dtype)
    arr["normal"] = fn.astype(np.float32)
    arr["v0"] = tris[:, 0].astype(np.float32)
    arr["v1"] = tris[:, 1].astype(np.float32)
    arr["v2"] = tris[:, 2].astype(np.float32)
    arr["attr"] = 0
    out[84:] = arr.tobytes()
    return bytes(out)
