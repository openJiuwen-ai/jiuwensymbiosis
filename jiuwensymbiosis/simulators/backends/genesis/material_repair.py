"""Only explicitly supplied material rules convert USD shaders.

Declare ``material_rules: omniglass`` to enable the portable glass rule.
Undeclared shader families are reported in ``remaining``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, TypedDict

logger = logging.getLogger("jiuwensymbiosis.simulators.backends.genesis.material_repair")
SUPPORTED = {"UsdPreviewSurface", "OmniPBR"}


class MaterialReport(TypedDict):
    """What one ``prepare_materials`` run established; converters append to it."""

    source: str
    passthrough: dict[str, int]
    native_glass: bool
    converted: int
    textures: int
    materials: list[dict[str, str]]
    remaining: list[dict[str, str]]
    issues: list[dict[str, str]]
    baked_textures: list[dict[str, str]]
    texture_directory: str


class MaterialConverter(Protocol):
    """Author the preview shader for one unsupported family.

    Returns False when the family cannot be converted, recording missing inputs
    and approximation details in ``report["issues"]``. Raising is allowed: the
    caller isolates the failure to this one material instead of the whole scene.
    """

    def __call__(
        self, stage: Any, preview: Any, shader: Any, family: str, report: MaterialReport, directory: Path
    ) -> bool:
        """Convert ``shader`` into ``preview``; see the class docstring for the contract."""


MaterialRules = Mapping[str, MaterialConverter]


def prepare_materials(
    source: Path, directory: Path, *, rules: MaterialRules | None = None
) -> tuple[Path, MaterialReport]:
    """Repair unsupported surface families before Nyx substitutes default gray.

    Supported materials and original files stay unchanged. Unknown graphs remain
    visible in the report and are NOT counted as repaired. The returned layer
    carries only material overrides; source transforms/geometry are referenced.
    """
    from pxr import Sdf, Usd, UsdShade

    from ._usd_stage import create_overlay_stage, deinstance_ancestors, resolve_surface_shader, shader_family

    source = Path(source).resolve(strict=True)
    original = Usd.Stage.Open(str(source))
    if original is None:
        raise ValueError(f"Cannot inspect USD materials: {source}")
    report: MaterialReport = {
        "source": str(source),
        "passthrough": {},
        "native_glass": False,
        "converted": 0,
        "textures": 0,
        "materials": [],
        "remaining": [],
        "issues": [],
        "baked_textures": [],
        "texture_directory": str(Path(directory).resolve() / "textures"),
    }
    # Inspect the immutable source. Native-only stages need no second composition.
    stage = None
    for prim in Usd.PrimRange.Stage(original, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        path = prim.GetPath()
        material = UsdShade.Material(prim)
        shader = resolve_surface_shader(material)
        if not shader:
            continue
        family = shader_family(shader)
        if shader.GetPrim().GetCustomDataByKey("symbiosis:nativeGlass"):
            report["native_glass"] = True
        if family in SUPPORTED:
            counts = report["passthrough"]
            counts[family] = counts.get(family, 0) + 1
            continue
        convert = (rules or {}).get(family)
        if convert is None:
            report["remaining"].append({"path": str(path), "family": family})
            continue
        shader_path = shader.GetPath()
        if stage is None:
            stage = create_overlay_stage(source, original)
        deinstance_ancestors(stage, path)
        # Deinstancing invalidates handles to the old instance proxies.
        material = UsdShade.Material(stage.GetPrimAtPath(path))
        shader = UsdShade.Shader(stage.GetPrimAtPath(shader_path))
        preview = UsdShade.Shader.Define(stage, path.AppendChild("__NyxPreviewSurface"))
        preview.CreateIdAttr("UsdPreviewSurface")
        # One unreadable texture or template must not sink the whole scene: the
        # failure is isolated to this material and reported, never propagated.
        textures_before, baked_before = report["textures"], len(report["baked_textures"])
        try:
            converted = convert(stage, preview, shader, family, report, Path(directory).resolve())
        except Exception as exc:  # noqa: BLE001 - best-effort repair, not a hard scene failure
            converted = False
            report["issues"].append(
                {"kind": "conversion_error", "shader": str(shader_path), "detail": f"{type(exc).__name__}: {exc}"}
            )
        if not converted:
            stage.RemovePrim(preview.GetPath())
            report["textures"] = textures_before
            del report["baked_textures"][baked_before:]
            report["remaining"].append({"path": str(path), "family": family, "reason": "conversion_unavailable"})
            continue
        material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
        preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        if preview.GetPrim().GetCustomDataByKey("symbiosis:nativeGlass"):
            report["native_glass"] = True
        report["converted"] += 1
        report["materials"].append({"path": str(path), "from": family, "to": "UsdPreviewSurface"})
    from ._usd_stage import resolve_surface_shader

    if report["remaining"]:
        logger.warning(
            "Nyx material repair: %d unknown surface shaders remain unsupported; see material report",
            len(report["remaining"]),
        )
    if report["converted"] and stage is not None:
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / "nyx-materials.usda"
        if destination == source:
            raise ValueError("Material repair cannot overwrite its source")
        stage.GetRootLayer().Export(str(destination))
        (directory / "material-repair.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        logger.info(
            "Nyx material repair: %d converted, %d textures, %d unsupported",
            report["converted"],
            report["textures"],
            len(report["remaining"]),
        )
        return destination, report
    return source, report


def require_supported_materials(source: Path, report: Mapping[str, Any]) -> dict:
    """Fail closed for SceneGen consumption; never replace unsupported optics."""
    from pxr import Usd, UsdShade

    from ._usd_stage import resolve_surface_shader

    if report["remaining"]:
        raise ValueError(f"Unsupported Nyx materials: {report['remaining']}")
    stage = Usd.Stage.Open(str(source))
    if stage is None:
        raise ValueError(f"Cannot inspect material optics: {source}")
    optical_count = 0
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        binding = prim.GetRelationship("material:binding")
        if binding and binding.HasAuthoredTargets():
            targets = binding.GetTargets()
            if not targets or any(
                not stage.GetPrimAtPath(path) or not stage.GetPrimAtPath(path).IsA(UsdShade.Material)
                for path in targets
            ):
                raise ValueError(f"Invalid material binding at {prim.GetPath()}")
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if material and not resolve_surface_shader(material):
                raise ValueError(f"Missing material surface at {material.GetPath()}")
        if not prim.IsA(UsdShade.Material):
            continue
        value = prim.GetCustomDataByKey("scene_gen:optics")
        if not value:
            continue
        info = json.loads(value)
        optical_count += 1
        if info.get("transmission", 0) or info.get("diffuse_transmission", 0) or info.get("emission_scale", 1) > 1:
            raise ValueError(f"Unsupported Nyx optical metadata at {prim.GetPath()}: {info}")
    return {"status": "passed", "optical_materials": optical_count, "fallback": False}
