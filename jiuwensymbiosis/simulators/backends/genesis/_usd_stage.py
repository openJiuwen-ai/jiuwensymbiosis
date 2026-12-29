"""Shared OpenUSD visibility, unit/up-axis, transform, overlay, and shader helpers (lazy pxr/numpy)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

RENDER_PURPOSES = frozenset({"default", "render"})


def stage_metrics(stage: Any) -> tuple[float, str]:
    """Return ``(meters_per_unit, up_axis)`` for an open USD stage."""
    from pxr import UsdGeom

    return float(UsdGeom.GetStageMetersPerUnit(stage)), str(UsdGeom.GetStageUpAxis(stage))


def is_visible_prim(prim: Any, *, render_only: bool = True) -> bool:
    """Return True iff a USD imageable prim is visible (and default/render purpose when ``render_only``)."""
    from pxr import UsdGeom

    imageable = UsdGeom.Imageable(prim)
    return imageable.ComputeVisibility() != "invisible" and (
        not render_only or imageable.ComputePurpose() in RENDER_PURPOSES
    )


def iter_visible_meshes(stage: Any, *, render_only: bool = True) -> Iterator[Any]:
    """Yield visible ``UsdGeom.Mesh`` prims across the composed stage, including instance proxies."""
    from pxr import Usd, UsdGeom

    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh) and is_visible_prim(prim, render_only=render_only):
            yield prim


def range_to_zup_bounds_m(box: Any, *, scale: float, y_up: bool) -> list[list[float]]:
    """Convert an aligned ``Gf.Range3d`` in stage units into Z-up world metre ``[[min...], [max...]]``."""
    low, high = list(box.GetMin()), list(box.GetMax())
    if y_up:
        low, high = [low[0], -high[2], low[1]], [high[0], -low[2], high[1]]
    return [[float(v) * scale for v in row] for row in (low, high)]


def stage_visible_mesh_bounds_m(stage: Any) -> list[list[float]] | None:
    """Compute Z-up metre AABB of visible render meshes via ``BBoxCache`` without reading mesh vertices."""
    from pxr import Gf, Usd, UsdGeom

    scale, up_axis = stage_metrics(stage)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    box = Gf.Range3d()
    for prim in iter_visible_meshes(stage):
        box.UnionWith(cache.ComputeWorldBound(prim).ComputeAlignedRange())
    return None if box.IsEmpty() else range_to_zup_bounds_m(box, scale=scale, y_up=up_axis == "Y")


def vec_to_zup(vec: Any, *, y_up: bool) -> Any:
    """Convert a 3-vector from stage up-axis into Z-up coordinates."""
    import numpy as np

    x, y, z = map(float, vec)
    return np.array((x, -z, y) if y_up else (x, y, z), dtype=np.float64)


def triangulate_faces(counts: Any, indices: Any, *, holes: set[int] | None = None) -> Any:
    """Fan-triangulate USD polygon faces into an ``(N, 3)`` int64 vertex-index array."""
    import numpy as np

    counts_np, indices_np = np.asarray(counts, dtype=np.int64), np.asarray(indices, dtype=np.int64)
    if counts_np.size == 0 or indices_np.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    if np.all(counts_np == 3) and not holes:
        return indices_np.reshape(-1, 3)
    hole_set, start = holes or set(), 0
    face_indices: list[tuple[int, int, int]] = []
    for face, count in enumerate(counts_np.tolist()):
        if face not in hole_set:
            face_indices.extend(
                (int(indices_np[start]), int(indices_np[start + j]), int(indices_np[start + j + 1]))
                for j in range(1, count - 1)
            )
        start += count
    return np.asarray(face_indices, dtype=np.int64).reshape(-1, 3)


def read_mesh_world_zup(
    prim: Any, *, scale: float, y_up: bool, xform_cache: Any = None, respect_holes: bool = True
) -> tuple[Any, Any]:
    """Read one ``UsdGeom.Mesh`` into Z-up world-metre vertices and triangulated face indices."""
    import numpy as np
    from pxr import Usd, UsdGeom

    mesh = UsdGeom.Mesh(prim)
    raw_points = mesh.GetPointsAttr().Get()
    if not raw_points:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    transform = (
        xform_cache.GetLocalToWorldTransform(prim)
        if xform_cache is not None
        else UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    matrix = np.asarray(transform, dtype=np.float64)
    vertices = (np.asarray(raw_points, dtype=np.float64) @ matrix[:3, :3] + matrix[3, :3]) * scale
    if y_up:
        vertices = vertices[:, [0, 2, 1]] * [1.0, -1.0, 1.0]
    raw_counts, raw_indices = mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
    if not raw_counts or not raw_indices:
        return vertices, np.empty((0, 3), dtype=np.int64)
    holes = set(mesh.GetHoleIndicesAttr().Get() or []) if respect_holes else None
    return vertices, triangulate_faces(raw_counts, raw_indices, holes=holes)


def create_overlay_stage(source: Path, original: Any = None) -> Any:
    """Create a disposable in-memory overlay stage referencing ``source`` with its stage metadata."""
    from pxr import Usd, UsdGeom

    ref = original if original is not None else Usd.Stage.Open(str(source))
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths = [str(source)]
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(ref))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(ref))
    if ref.GetDefaultPrim():
        stage.SetDefaultPrim(stage.GetPrimAtPath(ref.GetDefaultPrim().GetPath()))
    return stage


def deinstance_ancestors(stage: Any, path: Any) -> None:
    """Clear ``instanceable`` on ancestor prims in ``stage`` so an overlay can author overrides below them."""
    from pxr import Sdf

    sdf_path = path if isinstance(path, Sdf.Path) else Sdf.Path(str(path))
    for prefix in sdf_path.GetPrefixes()[:-1]:
        ancestor = stage.GetPrimAtPath(prefix)
        if ancestor and ancestor.IsInstance():
            stage.OverridePrim(prefix).SetInstanceable(False)


def resolve_surface_shader(material: Any) -> Any:
    """Resolve the active surface shader for a ``UsdShade.Material``, falling back to ``mdl``."""
    if not material:
        return None
    return material.ComputeSurfaceSource()[0] or material.ComputeSurfaceSource("mdl")[0] or None


def bound_surface_shader(prim: Any) -> Any:
    """Resolve the surface shader bound to a USD prim (including ``mdl`` fallback), or ``None``."""
    from pxr import UsdShade

    return resolve_surface_shader(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0])


def shader_family(shader: Any) -> str:
    """Return the canonical shader identifier (USD shader ID or MDL sub-identifier)."""
    return str(shader.GetShaderId() or shader.GetSourceAssetSubIdentifier("mdl"))


def model_owner(prim: Any) -> tuple[Any, str]:
    """Resolve the enclosing semantic USD model prim and display name for a geometry prim."""
    model, ancestor = prim, prim.GetParent()
    while ancestor and not ancestor.IsPseudoRoot():
        if (
            ancestor.GetMetadata("kind") in {"component", "subcomponent", "assembly"}
            or ancestor.HasAuthoredReferences()
        ):
            model = ancestor
            break
        ancestor = ancestor.GetParent()
    name = model.GetName()
    return model, model.GetParent().GetName() if name in {"entity", "visual", "body"} else name
