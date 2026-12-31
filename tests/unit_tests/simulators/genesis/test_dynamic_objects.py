"""Generic OpenUSD movable rigid-body extraction, truth support resolution, and simulator hygiene guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from jiuwensymbiosis.simulators.backends.genesis.scene_runtime import RuntimeScene, _extract_and_audit
from jiuwensymbiosis.simulators.backends.genesis.usd_scene import prepare_static_stage

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("pxr")

ROOT = Path(__file__).resolve().parents[4]


def _box_mesh(stage, path: str, low: tuple[float, float, float], high: tuple[float, float, float]):
    from pxr import UsdGeom

    box = trimesh.creation.box(extents=np.subtract(high, low))
    pts = box.vertices + (np.asarray(low) + np.asarray(high)) * 0.5
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([tuple(map(float, p)) for p in pts])
    mesh.CreateFaceVertexCountsAttr([3] * len(box.faces))
    mesh.CreateFaceVertexIndicesAttr(box.faces.ravel().tolist())
    return mesh


def test_extract_objects_discovers_authored_rigid_bodies_generically(tmp_path: Path):
    pytest.importorskip("pxr")
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    source = tmp_path / "room.usda"
    stage = Usd.Stage.CreateNew(str(source))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    _box_mesh(stage, "/World/table_0001", (-1.0, -1.0, 0.0), (1.0, 1.0, 0.7))

    # Untextured rigid body under a wrapper prim.
    UsdGeom.Xform.Define(stage, "/World/Props/cup")
    cup = UsdGeom.Xform.Define(stage, "/World/Props/cup/entity").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(cup)
    UsdPhysics.MassAPI.Apply(cup).CreateMassAttr(0.15)
    cup.CreateAttribute("physics:staticFriction", Sdf.ValueTypeNames.Float).Set(0.6)
    _box_mesh(stage, "/World/Props/cup/entity/visual", (0.0, 0.0, 0.7), (0.08, 0.08, 0.8))

    # Textured rigid body with vertex UVs + bound diffuse texture.
    tex = tmp_path / "box.png"
    Image.new("RGB", (8, 8), (20, 120, 220)).save(tex)
    box = UsdGeom.Xform.Define(stage, "/World/Props/parcel_box").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(box)
    UsdPhysics.MassAPI.Apply(box).CreateMassAttr(0.25)
    box_mesh = _box_mesh(stage, "/World/Props/parcel_box/mesh", (0.2, 0.0, 0.7), (0.3, 0.2, 0.78))
    UsdGeom.PrimvarsAPI(box_mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        [(0.0, 0.0)] * 8
    )
    mat = UsdShade.Material.Define(stage, "/World/Mat")
    sh = UsdShade.Shader.Define(stage, "/World/Mat/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex)))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(box_mesh.GetPrim()).Bind(mat)

    # Kinematic and massless rigid bodies must be skipped.
    kin = UsdGeom.Xform.Define(stage, "/World/Props/kinematic_tray").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(kin).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(kin).CreateMassAttr(0.5)
    _box_mesh(stage, "/World/Props/kinematic_tray/mesh", (-0.4, 0.0, 0.7), (-0.2, 0.2, 0.72))

    massless = UsdGeom.Xform.Define(stage, "/World/Props/massless_decor").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(massless)
    _box_mesh(stage, "/World/Props/massless_decor/mesh", (-0.6, 0.0, 0.7), (-0.5, 0.1, 0.8))
    stage.GetRootLayer().Save()

    mut = tmp_path / "mut.json"
    mut.write_text(
        json.dumps([{"op": "translate_delta", "prim_path": "/World/Props/cup", "delta_m": [0.1, -0.2, 0.0]}])
    )
    overlay = tmp_path / "out/background.usda"
    audit = prepare_static_stage(source, overlay, scene_mutations_json=mut)
    extracted = _extract_and_audit(source, overlay, audit)
    assert audit["scene_override"]["layer_sha256"] == hashlib.sha256(overlay.read_bytes()).hexdigest()
    assert set(extracted) == {"cup", "parcel_box"}
    cup_glb, cup_center, cup_mass, cup_rho, cup_mu = extracted["cup"]
    assert cup_glb.is_file() and cup_mass == pytest.approx(0.15) and cup_rho > 0 and cup_mu == pytest.approx(0.6)
    np.testing.assert_allclose(cup_center, [0.14, -0.16, 0.75], atol=1e-6)
    assert extracted["parcel_box"][0].is_file() and extracted["parcel_box"][2] == pytest.approx(0.25)

    updated = Usd.Stage.Open(str(overlay))
    assert updated.GetPrimAtPath("/World/table_0001").IsActive()
    assert updated.GetPrimAtPath("/World/Props/kinematic_tray").IsActive()
    assert updated.GetPrimAtPath("/World/Props/massless_decor").IsActive()
    assert not updated.GetPrimAtPath("/World/Props/cup/entity").IsActive()
    assert not updated.GetPrimAtPath("/World/Props/parcel_box").IsActive()


def test_dynamic_pick_tracks_current_body_instead_of_static_overlay(tmp_path):
    from unittest.mock import Mock

    runtime = RuntimeScene.__new__(RuntimeScene)
    runtime.robot = None
    runtime.source = tmp_path / "unused.usda"
    runtime.info = {"instance_id": "example"}
    runtime.renderer = Mock()
    body = Mock()
    bounds = Mock()
    bounds.cpu.return_value.tolist.side_effect = [[[0, 0, 0], [1, 1, 1]], [[1, 0, 0], [2, 1, 1]]]
    body.get_AABB.return_value = [bounds]
    runtime.dynamic_bodies = {"cup": body}
    runtime.renderer.pick.return_value = (body, None, [0, 0, 1])
    picked = runtime.pick(0.3, 0.2)
    assert picked["path"] == "authored:cup" and picked["scene_instance_id"] == "example"
    assert runtime.selection_snapshot()["bounds_m"][0] == [1, 0, 0]
    runtime.renderer.pick.return_value = None
    assert runtime.pick(0.3, 0.2) is None and runtime.selected_entity is None


@pytest.mark.parametrize("has_objects", [True, False])
def test_extraction_does_not_add_an_override_or_rehash_an_unchanged_layer(tmp_path, monkeypatch, has_objects):
    from jiuwensymbiosis.simulators.backends.genesis import dynamic_objects

    objects = {"box": ()} if has_objects else {}
    monkeypatch.setattr(dynamic_objects, "extract_objects", lambda *_: objects)
    audit = {} if has_objects else {"scene_override": {"layer_sha256": "unchanged"}}
    _extract_and_audit(tmp_path / "input", tmp_path / "unused", audit)
    if has_objects:
        assert "scene_override" not in audit
    else:
        assert audit["scene_override"]["layer_sha256"] == "unchanged"
