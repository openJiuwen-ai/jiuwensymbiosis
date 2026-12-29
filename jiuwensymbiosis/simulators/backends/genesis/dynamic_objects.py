"""Generic extraction of authored OpenUSD movable rigid bodies for Genesis."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

__all__ = ["add_objects", "extract_objects"]

_WRAPPERS = frozenset({"entity", "visual", "body", "model", "root", "world"})


def _pos_attr(prim: Any, name: str) -> float | None:
    from pxr import Usd

    for sub in Usd.PrimRange(prim):
        attr = sub.GetAttribute(name)
        val = attr.Get() if attr and attr.IsValid() else None
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        if math.isfinite(val) and val > 0:
            return float(val)
    return None


def _display_name(prim: Any, default_prim: Any, used: set[str]) -> str:
    node = prim
    while node.GetName().lower() in _WRAPPERS:
        parent = node.GetParent()
        if not parent or parent.IsPseudoRoot() or parent == default_prim:
            break
        node = parent
    base = node.GetName() or "object"
    label, n = base, 2
    while label in used:
        label, n = f"{base}_{n}", n + 1
    used.add(label)
    return label


def _build_mesh(parts: list[tuple[Any, Any, Any]], center: Any) -> Any:
    import numpy as np
    import trimesh
    from PIL import Image
    from pxr import Usd, UsdGeom, UsdShade

    from ._usd_stage import triangulate_faces

    if len(parts) == 1:
        prim, verts, faces = parts[0]
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        tex = None
        if st and st.HasValue() and mat:
            for p in Usd.PrimRange(mat.GetPrim()):
                for a in p.GetAttributes():
                    if a.GetName() not in ("inputs:diffuse_texture", "inputs:file"):
                        continue
                    resolved = getattr(a.Get(), "resolvedPath", None)
                    if resolved and Path(str(resolved)).is_file():
                        tex = Path(str(resolved))
                        break
        if tex is not None:
            uv = np.asarray(st.ComputeFlattened(), dtype=np.float64)
            tri_uv = None
            if uv.ndim == 2 and uv.shape[1] == 2 and np.isfinite(uv).all():
                if st.GetInterpolation() == "vertex" and len(uv) == len(verts):
                    tri_uv = uv[faces.ravel()]
                elif st.GetInterpolation() == "faceVarying":
                    m = UsdGeom.Mesh(prim)
                    counts, indices = m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
                    if counts and indices and len(uv) == len(indices):
                        holes = set(m.GetHoleIndicesAttr().Get() or [])
                        corners = triangulate_faces(
                            counts, np.arange(len(indices), dtype=np.int64), holes=holes
                        ).ravel()
                        if len(corners) == faces.size:
                            tri_uv = uv[corners]
            if tri_uv is not None:
                with Image.open(tex) as pic:
                    mesh = trimesh.Trimesh(
                        verts[faces.ravel()] - center,
                        np.arange(faces.size).reshape(-1, 3),
                        process=False,
                        visual=trimesh.visual.TextureVisuals(uv=tri_uv, image=pic.copy()),
                    )
                mesh.merge_vertices()
                return mesh
    return trimesh.util.concatenate([trimesh.Trimesh(v - center, f, process=False) for _, v, f in parts])


def extract_objects(
    source: Path, overlay: Path
) -> dict[str, tuple[Path, tuple[float, float, float], float, float, float]]:
    """Extract authored non-kinematic USD rigid bodies from ``source`` and deactivate them in ``overlay``."""
    from pxr import Usd, UsdPhysics

    src = Usd.Stage.Open(str(source))
    if not src:
        return {}
    src.Reload()
    candidates: list[tuple[str, float]] = []
    prefixes: list[str] = []
    for prim in Usd.PrimRange.Stage(src):
        if prim.IsPseudoRoot() or not prim.IsActive() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        p = str(prim.GetPath())
        if any(p.startswith(pre) for pre in prefixes):
            continue
        rb = UsdPhysics.RigidBodyAPI(prim)
        if rb.GetRigidBodyEnabledAttr().Get() is False or rb.GetKinematicEnabledAttr().Get() is True:
            continue
        mass = _pos_attr(prim, "physics:mass")
        if mass is not None:
            candidates.append((p, mass))
            prefixes.append(p + "/")
    if not candidates:
        return {}

    import numpy as np
    from pxr import UsdGeom

    from ._usd_stage import deinstance_ancestors, is_visible_prim, read_mesh_world_zup, stage_metrics

    stage = Usd.Stage.Open(str(overlay))
    if not stage:
        return {}
    stage.Reload()
    scale, up_axis = stage_metrics(stage)
    y_up, xform, default_prim = up_axis == "Y", UsdGeom.XformCache(Usd.TimeCode.Default()), stage.GetDefaultPrim()
    result: dict[str, tuple[Path, tuple[float, float, float], float, float, float]] = {}
    used: set[str] = set()

    for idx, (prim_path, mass) in enumerate(candidates):
        root = stage.GetPrimAtPath(prim_path)
        if not root or not root.IsActive() or not is_visible_prim(root):
            continue
        parts = []
        for mesh in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not mesh.IsA(UsdGeom.Mesh) or not is_visible_prim(mesh):
                continue
            vertices, faces = read_mesh_world_zup(mesh, scale=scale, y_up=y_up, xform_cache=xform)
            if len(vertices) and len(faces):
                parts.append((mesh, vertices, faces))
        if not parts:
            continue
        all_v = np.concatenate([v for _, v, _ in parts], axis=0)
        if not np.isfinite(all_v).all():
            continue
        center = (all_v.max(axis=0) + all_v.min(axis=0)) * 0.5
        mesh = _build_mesh(parts, center)
        volume = abs(float(mesh.convex_hull.volume))
        if not math.isfinite(volume) or volume <= 1e-12:
            continue
        label = _display_name(root, default_prim, used)
        glb = overlay.parent / f"dynamic_{idx:03d}_{re.sub(r'[^a-zA-Z0-9_.-]+', '_', label).strip('_') or 'object'}.glb"
        mesh.export(glb)
        friction = _pos_attr(root, "physics:staticFriction") or 1.0
        deinstance_ancestors(stage, root.GetPath())
        stage.GetPrimAtPath(prim_path).SetActive(False)
        result[label] = (glb, (float(center[0]), float(center[1]), float(center[2])), mass, mass / volume, friction)

    if result:
        stage.GetRootLayer().Save()
    return result


def add_objects(runtime: Any, gs: Any) -> None:
    """Spawn extracted dynamic rigid bodies into ``runtime.dynamic_bodies``."""
    for label, (path, center, _, density, friction) in runtime.authored_objects.items():
        runtime.dynamic_bodies[label] = runtime.scene.add_entity(
            morph=gs.morphs.Mesh(file=str(path), file_meshes_are_zup=True, decimate=False, pos=center, fixed=False),
            material=gs.materials.Rigid(rho=density, friction=friction),
        )
