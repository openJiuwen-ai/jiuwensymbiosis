"""Fixture and source lighting, coordinate systems, intensity and area normalization."""

import math

import numpy as np
import pytest

from jiuwensymbiosis.simulators.genesis import source_lighting
from jiuwensymbiosis.simulators.genesis.fixture_lighting import Diffuser, fit_rectangles, read_diffusers
from jiuwensymbiosis.simulators.genesis.source_lighting import RectangleEmitter, SourceLighting


def sample():
    corners = ((-0.2, -0.5, 2.48), (-0.2, 0.5, 2.48), (0.2, 0.5, 2.48), (0.2, -0.5, 2.48))
    rect = RectangleEmitter("/Lamp", corners, (100, 90, 80), 0.4)
    rig = SourceLighting("original.hdr", -2, 4924, (1, 1, 1), (rect,), -8)
    diffuser = Diffuser(
        "/Fixture",
        np.array([[-0.195, -0.275, 2.505], [-0.195, 0.275, 2.505], [0.195, 0.275, 2.505], [0.195, -0.275, 2.505]]),
    )
    return rig, diffuser


def test_fit_is_inside_diffuser_with_submillimetre_gap_and_conserves_flux():
    rig, diffuser = sample()
    fitted = fit_rectangles(rig, [diffuser])
    rect = fitted.rectangles[0]
    corners = np.array(rect.corners_m)
    assert corners[:, 2] == pytest.approx([2.5048] * 4)
    assert np.all(corners[:, :2].min(axis=0) > diffuser.vertices[:, :2].min(axis=0))
    assert np.all(corners[:, :2].max(axis=0) < diffuser.vertices[:, :2].max(axis=0))
    assert np.cross(corners[1] - corners[0], corners[3] - corners[0])[2] < 0
    assert np.array(rect.radiance) * rect.area_m2 == pytest.approx(np.array(rig.rectangles[0].radiance) * 0.4)
    assert fitted.hdr == rig.hdr and fitted.multiplier == rig.multiplier and fitted.exposure_ev == rig.exposure_ev
    assert fitted.summary()["fitted_rectangle_count"] == 1
    assert rig.rectangles[0].fixture_path is None


def test_missing_ambiguous_and_duplicate_matches_fail():
    from dataclasses import replace

    rig, diffuser = sample()
    with pytest.raises(ValueError, match="找不到"):
        fit_rectangles(rig, [])
    with pytest.raises(ValueError, match="不唯一"):
        fit_rectangles(rig, [diffuser, Diffuser("/Other", diffuser.vertices + [0.001, 0, 0])])
    with pytest.raises(ValueError, match="重复"):
        fit_rectangles(replace(rig, rectangles=rig.rectangles * 2), [diffuser])


def test_bright_fitted_emitters_share_audited_attenuation_without_changing_hdr():
    from dataclasses import replace

    rig, diffuser = sample()
    rig = replace(rig, rectangles=(replace(rig.rectangles[0], radiance=(80000, 60000, 40000)),))
    fitted = fit_rectangles(rig, [diffuser])
    rect = fitted.rectangles[0]
    assert max(rect.radiance) == pytest.approx(60000)
    assert 0 < fitted.emitter_gain < 1
    assert np.asarray(rect.radiance) * rect.area_m2 == pytest.approx(
        np.asarray(rig.rectangles[0].radiance) * 0.4 * fitted.emitter_gain
    )
    assert fitted.hdr == rig.hdr and fitted.multiplier == rig.multiplier and fitted.exposure_ev == rig.exposure_ev


def test_fitted_corners_do_not_cover_bevelled_fixture_frame():
    from scipy.spatial import ConvexHull

    rig, _ = sample()
    xy = np.array(
        [
            [-0.195, -0.24],
            [-0.16, -0.275],
            [0.16, -0.275],
            [0.195, -0.24],
            [0.195, 0.24],
            [0.16, 0.275],
            [-0.16, 0.275],
            [-0.195, 0.24],
        ]
    )
    diffuser = Diffuser("/Bevelled", np.c_[xy, np.full(8, 2.505)])
    fitted = fit_rectangles(rig, [diffuser]).rectangles[0]
    hull = ConvexHull(xy).equations
    corners = np.asarray(fitted.corners_m)
    assert np.all(corners[:, :2] @ hull[:, :2].T + hull[:, 2] < 0)
    assert fitted.area_m2 < (0.39 - 0.002) * (0.55 - 0.002)
    assert np.asarray(fitted.radiance) * fitted.area_m2 == pytest.approx([40, 36, 32])


def test_diffuser_reads_composed_units_and_ignores_nonemissive_meshes(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    p = tmp_path / "fixture.usda"
    s = Usd.Stage.CreateNew(str(p))
    UsdGeom.SetStageUpAxis(s, "Z")
    UsdGeom.SetStageMetersPerUnit(s, 0.01)
    parent = UsdGeom.Xform.Define(s, "/Fixture")
    parent.AddTranslateOp().Set((0, 0, 250))
    material = UsdShade.Material.Define(s, "/Material")
    shader = UsdShade.Shader.Define(s, "/Material/Shader")
    shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    for name in ["Light", "Plain"]:
        m = UsdGeom.Mesh.Define(s, "/Fixture/" + name)
        m.CreatePointsAttr([(-20, -30, 0), (-20, 30, 0), (20, 30, 0), (20, -30, 0)])
        m.CreateFaceVertexCountsAttr([4])
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        if name == "Light":
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    s.GetRootLayer().Save()
    ds = read_diffusers(p)
    assert len(ds) == 1
    assert ds[0].vertices.min(axis=0) == pytest.approx([-0.2, -0.3, 2.5])
    assert ds[0].vertices.max(axis=0) == pytest.approx([0.2, 0.3, 2.5])


@pytest.fixture
def rig_source(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdLux

    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    hdr = tmp_path / "sky.hdr"
    hdr.touch()
    dome = UsdLux.DomeLight.Define(stage, "/Dome")
    dome.CreateTextureFileAttr(Sdf.AssetPath("sky.hdr"))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(10)
    dome.CreateExposureAttr(2)
    dome.AddRotateZOp().Set(90)
    parent = UsdGeom.Xform.Define(stage, "/Room")
    parent.AddTranslateOp().Set((100, 200, 300))
    parent.AddRotateZOp().Set(90)
    rect = UsdLux.RectLight.Define(stage, "/Room/Lamp")
    rect.CreateWidthAttr(200)
    rect.CreateHeightAttr(100)
    rect.CreateIntensityAttr(100)
    rect.CreateExposureAttr(1)
    rect.CreateColorAttr((0.5, 0.25, 1))
    stage.GetRootLayer().Save()
    return source


def test_world_transform_units_radiance_and_emission_direction(rig_source):
    rig = source_lighting.read_source_lighting(rig_source, exposure_ev=-10)
    assert rig.multiplier == 40
    assert rig.rotation_rad == pytest.approx(math.pi / 2)
    assert rig.hdr == str(rig_source.parent / "sky.hdr")
    rect = rig.rectangles[0]
    corners = np.array(rect.corners_m)
    assert corners.mean(axis=0) == pytest.approx([1, 2, 3])
    assert np.ptp(corners, axis=0) == pytest.approx([1, 2, 0])
    assert rect.area_m2 == pytest.approx(2)
    assert rect.radiance == pytest.approx([100, 50, 200])
    assert np.cross(corners[1] - corners[0], corners[2] - corners[0])[2] < 0
    assert rig.audit()["collision_geometry_added"] == 0
    assert rig.audit()["inspection_light"] is False
    assert "hdr" not in rig.summary()
    assert "rectangles" not in rig.summary()
    assert rig.summary()["rectangle_count"] == 1


def test_missing_hdr_and_unsupported_light_fail_explicitly(rig_source):
    from pxr import Usd, UsdLux

    stage = Usd.Stage.Open(str(rig_source))
    UsdLux.SphereLight.Define(stage, "/Unsupported")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="SphereLight"):
        source_lighting.read_source_lighting(rig_source, exposure_ev=-10)
    stage.RemovePrim("/Unsupported")
    stage.GetRootLayer().Save()
    (rig_source.parent / "sky.hdr").unlink()
    with pytest.raises(ValueError, match="HDR"):
        source_lighting.read_source_lighting(rig_source, exposure_ev=-10)


def test_tilt_cannot_be_silently_lost(rig_source):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(rig_source))
    UsdGeom.Xformable(stage.GetPrimAtPath("/Dome")).AddRotateXOp().Set(30)
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="倾斜"):
        source_lighting.read_source_lighting(rig_source, exposure_ev=-10)


def test_profile_is_opt_in_and_has_no_asset_path(tmp_path, monkeypatch):
    config = tmp_path / "profile.yaml"
    config.write_text("scenes: {}\n")
    monkeypatch.setattr(source_lighting, "PROFILE_PATH", config)
    assert source_lighting.load_source_lighting(tmp_path / "missing.usda", "other") is None


def test_y_up_converts_to_genesis_z_up_and_hidden_lights_are_ignored(rig_source):
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.Open(str(rig_source))
    UsdGeom.SetStageUpAxis(stage, "Y")
    dome = UsdGeom.Xformable(stage.GetPrimAtPath("/Dome"))
    dome.ClearXformOpOrder()
    dome.AddRotateYOp().Set(90)
    hidden = UsdLux.SphereLight.Define(stage, "/Hidden")
    UsdGeom.Imageable(hidden.GetPrim()).MakeInvisible()
    stage.GetRootLayer().Save()
    rig = source_lighting.read_source_lighting(rig_source, exposure_ev=-8)
    assert rig.rotation_rad == pytest.approx(math.pi / 2)
    assert np.mean(rig.rectangles[0].corners_m, axis=0) == pytest.approx([1, -3, 2])
    assert len(rig.rectangles) == 1


@pytest.mark.parametrize(
    ("scale_x", "area", "normalize"),
    [(0.1, 0.2, True), (3.0, 6.0, True), (0.1, 0.2, False), (3.0, 6.0, None)],
)
def test_normalization_uses_world_area_only_when_enabled(rig_source, normalize, scale_x, area):
    # OpenUSD 25.11 LightAPI: sizeFactor is 1 when normalize is off.
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.Open(str(rig_source))
    prim = stage.GetPrimAtPath("/Room/Lamp")
    UsdGeom.Xformable(prim).AddScaleOp().Set((scale_x, 1, 1))
    light = UsdLux.LightAPI(prim)
    if normalize is not None:
        light.CreateNormalizeAttr(normalize)
    stage.GetRootLayer().Save()
    original = rig_source.read_bytes()
    rectangle = source_lighting.read_source_lighting(rig_source, exposure_ev=-10).rectangles[0]
    assert rectangle.area_m2 == pytest.approx(area)
    base = np.array([100, 50, 200])
    expected = base / area if normalize else base
    assert rectangle.radiance == pytest.approx(expected)
    assert rig_source.read_bytes() == original
