"""USD inspection and a static preview layer. SDKs are loaded only by the worker.

Keep the source stage and texture FILES untouched. A small override layer disables
authored rigid bodies/joints; Nyx consumes the composed stage as a static visual.
Roots that declare material_rules additionally get a non-destructive conversion of
unsupported shader families (see material_repair.py); the authored USD itself stays
as-is, and no conversion claims equivalence to the source renderer.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

MAX_PREVIEW_TRIANGLES = 5_000_000


def inspect_stage(source: Path) -> dict[str, Any]:
    """Measure visible geometry and resolved assets without importing Genesis."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(source))
    if stage:
        stage.Reload()
    if not stage or not stage.GetDefaultPrim():
        raise ValueError("USD 缺少有效的 defaultPrim。")
    shaders: Counter[str] = Counter()
    missing: set[str] = set()
    mdl: set[str] = set()
    meshes = triangles = 0
    max_light = 0.0
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    # Lights and environment domes can be hundreds of metres wide. Use only
    # visible render meshes, or a room camera may spawn outside the building.
    box = Gf.Range3d()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        intensity = prim.GetAttribute("inputs:intensity")
        if intensity and intensity.Get() is not None:
            max_light = max(max_light, float(intensity.Get()))
        if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != "invisible":
            if UsdGeom.Imageable(prim).ComputePurpose() not in {"default", "render"}:
                continue
            counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
            if counts is not None:
                triangles += sum(max(0, int(n) - 2) for n in counts)
                meshes += 1
                box.UnionWith(bounds.ComputeWorldBound(prim).ComputeAlignedRange())
        if prim.IsA(UsdShade.Shader):
            shader = UsdShade.Shader(prim)
            shaders[str(shader.GetShaderId() or shader.GetSourceAssetSubIdentifier("mdl"))] += 1
        for attribute in prim.GetAttributes():
            if attribute.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attribute.Get()
            if value and value.path and not value.resolvedPath:
                (mdl if value.path.lower().endswith(".mdl") else missing).add(value.path)
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    low, high = list(box.GetMin()), list(box.GetMax())
    if up_axis == "Y":
        low, high = [low[0], -high[2], low[1]], [high[0], -low[2], high[1]]
    return {
        "visible_meshes": meshes,
        "visible_triangles": triangles,
        "source_up_axis": up_axis,
        "source_meters_per_unit": scale,
        "bounds_m": [[float(v) * scale for v in xyz] for xyz in (low, high)],
        "shaders": dict(shaders),
        "missing_assets": sorted(missing),
        "mdl_modules": sorted(mdl),
        "preview_exposure_ev": -min(8.0, max(0.0, math.log2(max(max_light, 300) / 300))),
        "lighting": "preview environment + fixed inspection light; source UsdLux rig not reproduced",
    }


def _apply_scene_mutations(stage: Any, config: Path) -> str:
    """Author static object edits in the composed stage's strongest layer, in Z-up world metres."""
    from pxr import UsdGeom

    raw = config.read_bytes()
    try:
        mutations = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"场景编辑文件 {config} 无法解析：{exc}") from exc
    if not isinstance(mutations, list) or not mutations:
        raise ValueError("场景编辑文件必须包含非空 JSON 数组")
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("场景单位必须为有限正数")
    paths: set[str] = set()
    for mutation in mutations:
        prim = _mutation_target(stage, mutation, paths)
        if mutation["op"] == "deactivate":
            prim.SetActive(False)
        else:
            _translate_prim(stage, prim, mutation["delta_m"], scale)
    return hashlib.sha256(raw).hexdigest()


def _mutation_target(stage, mutation, paths):
    from pxr import Sdf

    if not isinstance(mutation, dict):
        raise ValueError("每项场景编辑都必须是 JSON 对象")
    op, name = mutation.get("op"), mutation.get("prim_path")
    keys = {"op", "prim_path", "delta_m"} if op == "translate_delta" else {"op", "prim_path"}
    if op not in ("deactivate", "translate_delta") or set(mutation) != keys:
        raise ValueError(f"编辑操作或字段无效：{op!r}，收到字段 {sorted(mutation)}")
    if not isinstance(name, str) or not Sdf.Path.IsValidPathString(name):
        raise ValueError(f"场景编辑 prim_path 无效： {name!r}")
    path = Sdf.Path(name)
    if not path.IsAbsolutePath() or not path.IsPrimPath() or not path.HasPrefix(stage.GetDefaultPrim().GetPath()):
        raise ValueError(f"需要场景根节点下的绝对 prim 路径： {name!r}")
    if any(name == other or name.startswith(other + "/") or other.startswith(name + "/") for other in paths):
        raise ValueError(f"场景编辑路径重叠： {name}")
    paths.add(name)
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsActive():
        raise ValueError(f"目标 prim 不存在或未激活： {name}")
    if prim.IsInstanceProxy() or prim.IsInPrototype():
        raise ValueError(f"不能编辑实例代理或原型中的 prim： {name}")
    return prim


def _translate_prim(stage, prim, xyz, scale):
    from pxr import Gf, Usd, UsdGeom

    name = str(prim.GetPath())
    if (
        not isinstance(xyz, list)
        or len(xyz) != 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in xyz)
    ):
        raise ValueError("delta_m 需要三个有限数值，单位为米，使用 Z 向上的世界坐标")
    xform = UsdGeom.Xformable(prim)
    if not xform:
        raise ValueError(f"目标 prim 不支持平移： {name}")
    x, y, z = xyz
    direction = Gf.Vec3d(x, z, -y) if UsdGeom.GetStageUpAxis(stage) == "Y" else Gf.Vec3d(x, y, z)
    local = direction / scale
    reset = xform.GetResetXformStack()
    if not reset:
        parent = UsdGeom.XformCache(Usd.TimeCode.Default()).GetParentToWorldTransform(prim)
        row_scale = math.prod(math.hypot(*parent[row][:3]) for row in range(3))
        if abs(parent.GetDeterminant()) <= 1e-15 * row_scale:
            raise ValueError(f"父节点变换不可逆： {name}")
        local = parent.GetInverse().TransformDir(local)
    if not all(math.isfinite(value) for value in local):
        raise ValueError(f"局部位移超出有限数值范围：{name}")
    ops = xform.GetOrderedXformOps()
    suffix = "sceneMutation"
    if prim.HasAttribute(f"xformOp:translate:{suffix}"):
        raise ValueError(f"场景平移操作已存在： {name}")
    translate = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, suffix)
    translate.Set(local)
    xform.SetXformOpOrder([translate, *ops], resetXformStack=reset)


def prepare_static_stage(source: Path, output: Path, *, scene_mutations_json: Path | None = None) -> dict[str, Any]:
    """Create an override layer for a bounded, collision-disabled background preview."""
    from pxr import Usd, UsdGeom, UsdPhysics

    source, output = source.resolve(), output.resolve()
    if source == output:
        raise ValueError("预览缓存不能覆盖源 USD。")
    report = inspect_stage(source)
    if not report["visible_meshes"] or not report["visible_triangles"]:
        raise ValueError("该 USD 没有可见网格，仅有隐藏碰撞体或空场景。")
    if report["visible_triangles"] > MAX_PREVIEW_TRIANGLES:
        raise ValueError(
            f"场景有 {report['visible_triangles']:,} 个可见三角形，超过首版预览的 "
            f"{MAX_PREVIEW_TRIANGLES:,} 上限；请先制作 LOD。"
        )
    original = Usd.Stage.Open(str(source))
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths = [str(source)]
    stage.SetDefaultPrim(stage.GetPrimAtPath(original.GetDefaultPrim().GetPath()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    # Remove rigid-body discovery rather than just disabling simulation: the USD
    # importer splits links by the applied schema, including disabled rigid bodies.
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    if scene_mutations_json is not None:
        digest = _apply_scene_mutations(stage, scene_mutations_json)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        stage.GetRootLayer().Export(str(staged))
        if scene_mutations_json is not None:
            report = inspect_stage(staged)
            if not report["visible_triangles"]:
                raise ValueError("编辑后场景没有可见几何体")
            if not all(math.isfinite(v) for point in report["bounds_m"] for v in point):
                raise ValueError("编辑后场景的包围盒无效。")
            report["scene_override"] = {
                "mutations_sha256": digest,
                "layer_sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
            }
        staged.replace(output)
    return report


def initial_camera(scene_id: str, bounds: list[list[float]]) -> dict[str, Any]:
    """An interior room view, or a full view of small open workcells, in metres."""
    low, high = bounds
    if any(not math.isfinite(v) or abs(v) > 10_000 for xyz in bounds for v in xyz):
        raise ValueError("USD 场景包围盒无效。")
    center = [(a + b) / 2 for a, b in zip(low, high, strict=True)]
    span = [b - a for a, b in zip(low, high, strict=True)]
    if scene_id.startswith("kitchen/"):
        pos, target = (-0.6, 0.4, 1.6), (0.9, -0.7, 1.1)
    elif scene_id.startswith("warehouse/"):
        pos, target = (2.8, -3.2, 2.2), (0.5, 0, 0.7)
    else:
        z = low[2] + min(1.6, max(0.6, span[2] * 0.6))
        pos = (center[0] + span[0] * 0.30, center[1] - span[1] * 0.30, z)
        target = (center[0] - span[0] * 0.20, center[1] + span[1] * 0.20, z - 0.25)
    offset = [a - b for a, b in zip(pos, target, strict=True)]
    distance = math.sqrt(sum(v * v for v in offset))
    return {
        "yaw": math.atan2(offset[1], offset[0]),
        "pitch": math.asin(offset[2] / distance),
        "distance": distance,
        "target": target,
        "center": (center[0], center[1], low[2]),
        "scene_scale": max(1.01, max(span) / 3),
    }


def publish_stage_audit(audit: dict, destination: Path) -> dict:
    """Retain complete diagnostics on disk; bound asset paths sent over worker IPC."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2))
    public = {**audit, "asset_audit_path": str(destination)}
    for field in ("missing_assets", "mdl_modules"):
        paths = audit.get(field, [])
        sample = [path[:512] for path in paths[:8]]
        while len(json.dumps(sample, ensure_ascii=False).encode()) > 1024:
            sample.pop()
        public[field] = sample
        public[f"{field}_count"] = len(paths)
        public[f"{field}_truncated"] = len(paths) > len(sample) or sample != paths
    shaders = audit.get("shaders", {})
    public["shaders_count"] = len(shaders)
    public["shaders_truncated"] = len(json.dumps(shaders, ensure_ascii=False).encode()) > 1024
    if public["shaders_truncated"]:
        public["shaders"] = {}
    return public
