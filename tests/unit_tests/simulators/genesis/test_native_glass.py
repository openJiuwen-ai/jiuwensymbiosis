"""Native glass must keep source geometry and render both sides of its shell."""

import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdShade
from test_material_repair import converted, fixture

from jiuwensymbiosis.simulators.backends.genesis.material_repair import prepare_materials
from jiuwensymbiosis.simulators.backends.genesis.material_rules.interioragent import RULES


def test_glass_conversion_requests_native_shell_rendering(tmp_path):
    source = fixture(tmp_path, family="OmniGlass")
    path, _ = prepare_materials(source, tmp_path / "materials", rules=RULES)
    stage, shader = converted(path)
    assert shader.GetPrim().GetCustomDataByKey("symbiosis:nativeGlass") is True


def test_partition_preserves_geometry_and_source_and_leaves_other_materials_alone(tmp_path):
    from jiuwensymbiosis.simulators.backends.genesis.native_glass import prepare_glass_layers

    source = fixture(tmp_path, family="OmniGlass")
    stage = Usd.Stage.Open(str(source))
    mat = UsdShade.Material(stage.GetPrimAtPath("/World/Material"))
    for name in ["Glass", "Wall"]:
        mesh = UsdGeom.Mesh.Define(stage, "/World/" + name)
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        if name == "Glass":
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    original = source.read_bytes()
    prepared, _ = prepare_materials(source, tmp_path / "materials", rules=RULES)
    base, groups, audit = prepare_glass_layers(prepared, tmp_path / "native")
    assert len(groups) == 1 and audit["mesh_count"] == 1
    body = Usd.Stage.Open(str(base))
    glass = Usd.Stage.Open(str(groups[0]["path"]))
    assert not body.GetPrimAtPath("/World/Glass").IsActive()
    assert UsdGeom.Imageable(body.GetPrimAtPath("/World/Wall")).ComputeVisibility() == "inherited"
    assert UsdGeom.Imageable(glass.GetPrimAtPath("/World/Glass")).ComputeVisibility() == "inherited"
    assert not glass.GetPrimAtPath("/World/Wall").IsActive()
    assert (
        UsdGeom.Mesh(glass.GetPrimAtPath("/World/Glass")).GetPointsAttr().Get()
        == UsdGeom.Mesh(stage.GetPrimAtPath("/World/Glass")).GetPointsAttr().Get()
    )
    assert source.read_bytes() == original


def test_no_glass_does_not_create_layers(tmp_path):
    from jiuwensymbiosis.simulators.backends.genesis.native_glass import prepare_glass_layers

    source = fixture(tmp_path, family="OmniPBR")
    path, groups, audit = prepare_glass_layers(source, tmp_path / "native")
    assert path == source and not groups and audit["mesh_count"] == 0
    assert not (tmp_path / "native").exists()


def test_glass_recipe_can_be_selected_without_vendor_rules(tmp_path):
    from jiuwensymbiosis.simulators.backends.genesis.material_rules import rules_for

    rules = rules_for("omniglass")
    source = fixture(
        tmp_path,
        family="OmniGlass",
        glass_ior=("Float", 1.4),
        frosting_roughness=("Float", 0.3),
        glass_color=("Color3f", (0.9, 0.8, 0.7)),
    )
    original = source.read_bytes()
    path, report = prepare_materials(source, tmp_path / "materials", rules=rules)
    stage, shader = converted(path)
    assert report["converted"] == 1 and not report["remaining"]
    assert shader.GetPrim().GetCustomDataByKey("symbiosis:nativeGlass") is True
    assert shader.GetInput("ior").Get() == pytest.approx(1.4)
    assert shader.GetInput("roughness").Get() == pytest.approx(0.3)
    assert tuple(shader.GetInput("diffuseColor").Get()) == pytest.approx((0.9, 0.8, 0.7))
    assert source.read_bytes() == original


def test_common_glass_does_not_require_or_duplicate_vendor_rule():
    from jiuwensymbiosis.simulators.backends.genesis.material_rules.common import RULES as COMMON_RULES

    assert "OmniGlass" in COMMON_RULES
    assert RULES["OmniGlass"] is COMMON_RULES["OmniGlass"]


@pytest.mark.parametrize("family", ["OmniPBR", "UsdPreviewSurface"])
def test_common_rules_do_not_treat_arbitrary_transparency_as_glass(tmp_path, family):
    source = fixture(tmp_path, family=family, opacity=("Float", 0.15))
    original = source.read_bytes()
    path, report = prepare_materials(source, tmp_path / "materials")
    assert path == source and report["converted"] == 0
    assert source.read_bytes() == original
    stage, shader = converted(source)
    assert not shader.GetPrim().GetCustomDataByKey("symbiosis:nativeGlass")


def test_instance_proxy_partitions_mixed_geometry_without_editing_source(tmp_path):
    from pxr import Sdf

    from jiuwensymbiosis.simulators.backends.genesis.native_glass import prepare_glass_layers

    source = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(source))
    part = Usd.Stage.CreateNew(str(tmp_path / "part.usda"))
    UsdGeom.Xform.Define(part, "/Part")
    window = UsdGeom.Mesh.Define(part, "/Part/Window")
    UsdGeom.Cube.Define(part, "/Part/Wall")
    material = UsdShade.Material.Define(part, "/Part/Glass")
    UsdShade.MaterialBindingAPI.Apply(window.GetPrim()).Bind(material)
    copied = UsdShade.Shader.Define(part, "/Part/Glass/Preview")
    copied.CreateIdAttr("UsdPreviewSurface")
    copied.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((1, 1, 1))
    copied.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.1)
    copied.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.45)
    copied.GetPrim().SetCustomDataByKey("symbiosis:nativeGlass", True)
    copied.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(copied.ConnectableAPI(), "surface")
    part.GetRootLayer().Save()
    unit = UsdGeom.Xform.Define(stage, "/World/Unit").GetPrim()
    unit.GetReferences().AddReference("part.usda", "/Part")
    unit.SetInstanceable(True)
    stage.GetRootLayer().Save()
    assert stage.GetPrimAtPath("/World/Unit/Window").IsInstanceProxy()
    base, groups, audit = prepare_glass_layers(source, tmp_path / "layers")
    assert audit["mesh_count"] == 1
    for path, active_window in ((base, False), (groups[0]["path"], True)):
        layer = Usd.Stage.Open(str(path))
        assert layer.GetPrimAtPath("/World/Unit/Window").IsActive() == active_window
        assert layer.GetPrimAtPath("/World/Unit/Wall").IsActive() != active_window
    assert stage.GetPrimAtPath("/World/Unit").IsInstance()


@pytest.mark.parametrize("rules", [None, {}])
def test_undeclared_glass_is_left_untouched(tmp_path, rules):
    source = fixture(tmp_path, family="OmniGlass")
    path, report = prepare_materials(source, tmp_path / "materials", rules=rules)
    assert path == source and report["converted"] == 0
    assert not report["native_glass"] and report["remaining"]
