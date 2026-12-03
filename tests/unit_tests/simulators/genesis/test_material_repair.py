"""Composed USD materials, non-destructive repair and InteriorAgent translation rules."""

from pathlib import Path

import pytest

from jiuwensymbiosis.simulators.genesis.material_repair import prepare_materials
from jiuwensymbiosis.simulators.genesis.material_rules.interioragent import RULES

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdShade


def fixture(tmp_path, family="M_BaseMaterial", **inputs):
    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    material = UsdShade.Material.Define(stage, "/World/Material")
    shader = UsdShade.Shader.Define(stage, "/World/Material/Original")
    shader.SetSourceAsset(Sdf.AssetPath("missing.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier(family, "mdl")
    for name, (kind, value) in inputs.items():
        shader.CreateInput(name, getattr(Sdf.ValueTypeNames, kind)).Set(value)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "out")
    stage.GetRootLayer().Save()
    return source


def converted(path):
    stage = Usd.Stage.Open(str(path))
    material = UsdShade.Material(stage.GetPrimAtPath("/World/Material"))
    shader, _, _ = material.ComputeSurfaceSource()
    return stage, shader


def test_unknown_shader_is_reported_instead_of_claimed_repaired(tmp_path):
    source = fixture(tmp_path, family="UnknownCustomMaterial")
    path, report = prepare_materials(source, tmp_path / "cache")
    assert path == source
    assert report["converted"] == 0
    assert report["remaining"][0]["family"] == "UnknownCustomMaterial"


def test_supported_shader_is_not_rewritten_or_copied(tmp_path):
    source = fixture(tmp_path)
    stage = Usd.Stage.Open(str(source))
    shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Material/Original"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.SetShaderId("UsdPreviewSurface")
    stage.GetRootLayer().Save()
    original = source.read_bytes()
    path, report = prepare_materials(source, tmp_path / "cache")
    assert path == source
    assert report["converted"] == 0
    assert source.read_bytes() == original
    assert not (tmp_path / "cache").exists()


def test_instanced_material_can_be_overridden_without_changing_source(tmp_path):
    source = fixture(tmp_path, BaseColor_Color=("Float4", (0.8, 0.1, 0.2, 1)))
    original = source.read_bytes()
    wrapper = tmp_path / "instance.usda"
    stage = Usd.Stage.CreateNew(str(wrapper))
    prim = stage.DefinePrim("/Instance", "Xform")
    prim.GetReferences().AddReference(str(source), "/World")
    prim.SetInstanceable(True)
    stage.SetDefaultPrim(prim)
    stage.GetRootLayer().Save()
    path, report = prepare_materials(wrapper, tmp_path / "baked", rules={"M_BaseMaterial": simple_rule})
    assert report["converted"] == 1
    repaired = Usd.Stage.Open(str(path))
    assert not repaired.GetPrimAtPath("/Instance").IsInstance()
    material = UsdShade.Material(repaired.GetPrimAtPath("/Instance/Material"))
    assert material.ComputeSurfaceSource()[0].GetShaderId() == "UsdPreviewSurface"
    assert source.read_bytes() == original


def simple_rule(stage, preview, shader, family, report, directory):
    from jiuwensymbiosis.simulators.genesis.material_surface import constant

    constant(preview, "diffuseColor", (0.2, 0.3, 0.4))
    return True


def test_no_rules_preserves_even_a_known_template(tmp_path):
    source = fixture(tmp_path)
    original = source.read_bytes()
    path, report = prepare_materials(source, tmp_path / "cache")
    assert path == source and source.read_bytes() == original
    assert report["converted"] == 0
    assert report["remaining"] == [{"path": "/World/Material", "family": "M_BaseMaterial"}]
    assert not (tmp_path / "cache").exists()


def test_caller_rule_preserves_metadata_and_records_overlay(tmp_path):
    import json

    source = fixture(tmp_path, family="SyntheticMaterial")
    original = source.read_bytes()
    path, report = prepare_materials(source, tmp_path / "cache", rules={"SyntheticMaterial": simple_rule})
    stage, shader = converted(path)
    assert path != source and source.read_bytes() == original
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert stage.GetDefaultPrim().GetPath() == "/World"
    assert shader.GetShaderId() == "UsdPreviewSurface"
    assert tuple(shader.GetInput("diffuseColor").Get()) == pytest.approx((0.2, 0.3, 0.4))
    assert json.loads((path.parent / "material-repair.json").read_text()) == report


@pytest.mark.parametrize(
    "material_rules, expected",
    [("interioragent", 1), ("geniesim", 0), (None, 0), ("no-such-key", 0)],
)
def test_rules_follow_the_declared_key_not_the_root_id(tmp_path, material_rules, expected):
    from types import SimpleNamespace

    from jiuwensymbiosis.simulators.genesis.scene_catalog import material_rules_for_asset

    source = fixture(tmp_path)
    # The root id is deliberately unrelated to the declared key.
    asset = SimpleNamespace(asset=SimpleNamespace(root_id="custom", material_rules=material_rules))
    _, report = prepare_materials(source, tmp_path / "cache", rules=material_rules_for_asset(asset))
    assert report["converted"] == expected
    assert material_rules_for_asset(None) is None


def test_an_unknown_declared_key_warns_and_converts_nothing(tmp_path, caplog):
    from types import SimpleNamespace

    from jiuwensymbiosis.simulators.genesis.material_rules import rules_for
    from jiuwensymbiosis.simulators.genesis.scene_catalog import material_rules_for_asset

    asset = SimpleNamespace(asset=SimpleNamespace(root_id="custom", material_rules="typo-key"))
    with caplog.at_level("WARNING", logger="jiuwensymbiosis.simulators.genesis.material_rules"):
        assert material_rules_for_asset(asset) is None
    assert "Unknown material_rules key 'typo-key'" in caplog.text
    assert rules_for("interioragent") is not None


def test_one_failing_material_is_isolated_and_rolls_back_its_textures(tmp_path):
    from PIL import Image

    from jiuwensymbiosis.simulators.genesis.material_surface import texture

    texture_path = tmp_path / "tiny.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(texture_path)
    source = fixture(tmp_path, family="BoomMaterial")

    def boom_after_recording(stage, preview, shader, family, report, directory):
        # A non-identity UV forces a real bake, so the counters move before the crash.
        texture(stage, preview, texture_path, "diffuseColor", report, uv=((2.0, 1.0), 0.0, (0.0, 0.0)))
        raise RuntimeError("template blew up")

    path, report = prepare_materials(source, tmp_path / "cache", rules={"BoomMaterial": boom_after_recording})
    assert path == source
    assert report["converted"] == 0
    assert report["remaining"] == [
        {"path": "/World/Material", "family": "BoomMaterial", "reason": "conversion_unavailable"}
    ]
    assert report["textures"] == 0, "a failed conversion must not count as processed textures"
    assert report["baked_textures"] == []
    assert [issue["kind"] for issue in report["issues"]] == ["conversion_error"]


def test_color_gloss_opacity_and_source_are_preserved(tmp_path):
    source = fixture(
        tmp_path,
        family="M_TranslucentMaterial",
        BaseColor_Color=("Float4", (0.8, 0.1, 0.2, 1)),
        Gloss_Color=("Float4", (0.7, 0.7, 0.7, 1)),
        Metallic_Color=("Float4", (0.3, 0.3, 0.3, 1)),
        Opacity=("Float", 0.0),
    )
    original = source.read_bytes()
    path, report = prepare_materials(source, tmp_path / "cache", rules=RULES)
    stage, shader = converted(path)
    assert shader.GetShaderId() == "UsdPreviewSurface"
    assert tuple(shader.GetInput("diffuseColor").Get()) == pytest.approx((0.8, 0.1, 0.2))
    assert shader.GetInput("roughness").Get() == pytest.approx(0.3)
    assert shader.GetInput("metallic").Get() == pytest.approx(0.3)
    assert shader.GetInput("opacity").Get() == 0
    assert source.read_bytes() == original
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert stage.GetDefaultPrim().GetPath() == "/World"
    assert report["converted"] == 1 and report["remaining"] == []


def test_v2_texture_relative_to_authoring_layer_and_color_space(tmp_path):
    from PIL import Image

    Image.new("RGB", (4, 4), (150, 70, 20)).save(tmp_path / "wood.png")
    source = fixture(
        tmp_path,
        family="M_BaseMaterial_v2",
        ColorIsTexType=("Float", 1),
        ColorTex=("Asset", Sdf.AssetPath("wood.png")),
        ColorUVW=("Float4", (2, 3, 0.25, 1)),
        ColorOffset=("Float4", (0.1, 0.2, 0, 1)),
        RoughnessFloat=("Float", 0.4),
    )
    # Wrap the material in another layer: relative paths must retain their owner.
    wrapper = tmp_path / "cache" / "wrapper.usda"
    wrapper.parent.mkdir()
    stage = Usd.Stage.CreateNew(str(wrapper))
    stage.GetRootLayer().subLayerPaths = [str(source)]
    stage.GetRootLayer().Save()
    path, report = prepare_materials(wrapper, tmp_path / "cache" / "render", rules=RULES)
    stage, shader = converted(path)
    connection = shader.GetInput("diffuseColor").GetConnectedSource()
    texture = UsdShade.Shader(connection[0].GetPrim())
    assert texture.GetShaderId() == "UsdUVTexture"
    assert Path(texture.GetInput("file").Get().resolvedPath).is_file()
    assert report["baked_textures"][0]["source"] == str(tmp_path / "wood.png")
    assert texture.GetInput("sourceColorSpace").Get() == "sRGB"
    assert shader.GetInput("roughness").Get() == pytest.approx(0.4)
    assert report["textures"] == 1


def test_missing_active_texture_is_reported_and_constant_fallback_is_explicit(tmp_path):
    source = fixture(
        tmp_path,
        IsBaseColorTex=("Float", 1),
        BaseColor_Tex=("Asset", Sdf.AssetPath("absent.png")),
        BaseColor_Color=("Float4", (0.2, 0.3, 0.4, 1)),
    )
    path, report = prepare_materials(source, tmp_path / "cache", rules=RULES)
    stage, shader = converted(path)
    assert tuple(shader.GetInput("diffuseColor").Get()) == pytest.approx((0.2, 0.3, 0.4))
    assert report["issues"][0]["kind"] == "missing_texture"


def test_disabled_texture_is_not_loaded(tmp_path):
    source = fixture(tmp_path, IsNormalTex=("Float", 0), Normal_Tex=("Asset", Sdf.AssetPath("absent.png")))
    _, report = prepare_materials(source, tmp_path / "cache", rules=RULES)
    assert not report["issues"]


def test_active_texture_can_use_the_authored_mdl_default(tmp_path):
    from PIL import Image

    source = fixture(tmp_path, IsBaseColorTex=("Float", 1))
    Image.new("RGB", (4, 4), (50, 100, 150)).save(tmp_path / "default.png")
    (tmp_path / "missing.mdl").write_text(
        'uniform texture_2d BaseColor_Tex = texture_2d("default.png",::tex::gamma_srgb)'
    )
    _, report = prepare_materials(source, tmp_path / "cache", rules=RULES)
    assert report["textures"] == 1
    assert not report["issues"]


def test_malformed_module_path_is_repaired_at_its_authoring_layer(tmp_path):
    from PIL import Image

    meshes = tmp_path / "Meshes"
    meshes.mkdir()
    materials = tmp_path / "Materials"
    materials.mkdir()
    (materials / "template.mdl").write_text(
        'uniform texture_2d BaseColor_Tex = texture_2d("wood.png",::tex::gamma_srgb)'
    )
    Image.new("RGB", (4, 4), (150, 80, 20)).save(materials / "wood.png")
    source = fixture(meshes, IsBaseColorTex=("Float", 1))
    stage = Usd.Stage.Open(str(source))
    shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Material/Original"))
    shader.SetSourceAsset(Sdf.AssetPath(".../Materials/template.mdl"), "mdl")
    stage.GetRootLayer().Save()
    _, report = prepare_materials(source, tmp_path / "cache", rules=RULES)
    assert report["textures"] == 1
    assert report["issues"][0]["kind"] == "repaired_material_module_path"


def test_missing_procedural_texture_is_not_counted_as_success(tmp_path):
    source = fixture(tmp_path, family="WorldGridMaterial")
    path, report = prepare_materials(source, tmp_path / "cache", rules=RULES)
    assert path == source and report["converted"] == 0
    assert report["remaining"][0]["reason"] == "conversion_unavailable"
