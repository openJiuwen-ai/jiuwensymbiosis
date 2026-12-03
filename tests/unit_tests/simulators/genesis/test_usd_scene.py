"""USD scene selection, import isolation and worker-side scene probing."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from jiuwensymbiosis.simulators.assets import build_index, load_config
from jiuwensymbiosis.simulators.assets import index as asset_index
from jiuwensymbiosis.simulators.common.scene_catalog import scene_catalog, scene_path
from jiuwensymbiosis.simulators.genesis import usd_probe
from jiuwensymbiosis.simulators.genesis.selection import UsdPickIndex
from jiuwensymbiosis.simulators.genesis.usd_scene import initial_camera, inspect_stage, prepare_static_stage


def test_catalog_only_resolves_local_entries(tmp_path, monkeypatch):
    config = tmp_path / "assets.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "index": "index.sqlite",
                "roots": [{"id": "geniesim", "scanner": "geniesim", "path": "assets"}],
            }
        )
    )
    monkeypatch.setattr(asset_index, "DEFAULT_INDEX_PATH", tmp_path / "index.sqlite")
    folder = tmp_path / "assets/background/kitchen/kitchen_1"
    folder.mkdir(parents=True)
    source = folder / "background.usda"
    source.touch()
    build_index(load_config(config))
    config.unlink()
    identifier = "library://geniesim/background/kitchen/kitchen_1/background"
    assert scene_path(identifier) == source
    assert scene_catalog() == [
        {"id": "demo", "label": "动态物理演示", "backends": ["genesis", "mujoco"]},
        {
            "id": identifier,
            "label": "geniesim · kitchen/kitchen_1",
            "preview_mode": "static_usd",
            "backends": ["genesis"],
            "robot_mode": "inspection",
        },
    ]
    for invalid in ("../../secret", "/tmp/file", "http://host/scene", "kitchen/missing"):
        with pytest.raises(ValueError):
            scene_path(invalid)
    source.unlink()
    outside = tmp_path / "secret.usda"
    outside.touch()
    source.symlink_to(outside)
    with pytest.raises(ValueError):
        scene_path(identifier)
    # Reading the catalogue does not rescan the disk or silently remove cached entries.
    assert len(scene_catalog()) == 2


@pytest.fixture
def usd(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Table")
    mesh.CreatePointsAttr([(0, 0, 0), (100, 0, 0), (0, 100, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
    UsdPhysics.FixedJoint.Define(stage, "/World/Joint")
    stage.GetRootLayer().Save()
    return source


def test_static_layer_preserves_source_and_removes_motion(usd, tmp_path):
    from pxr import Usd, UsdPhysics

    before = hashlib.sha256(usd.read_bytes()).hexdigest()
    output = tmp_path / "cache/static.usda"
    report = prepare_static_stage(usd, output)
    assert hashlib.sha256(usd.read_bytes()).hexdigest() == before
    assert report["visible_meshes"] == report["visible_triangles"] == 1
    assert report["source_up_axis"] == "Y"
    assert report["bounds_m"] == [[0, 0, 0], [1, 0, 1]]
    static = Usd.Stage.Open(str(output))
    assert not static.GetPrimAtPath("/World/Table").HasAPI(UsdPhysics.RigidBodyAPI)
    assert not static.GetPrimAtPath("/World/Joint").IsActive()
    original = Usd.Stage.Open(str(usd))
    assert original.GetPrimAtPath("/World/Table").HasAPI(UsdPhysics.RigidBodyAPI)
    assert original.GetPrimAtPath("/World/Joint").IsActive()
    with pytest.raises(ValueError, match="覆盖"):
        prepare_static_stage(usd, usd)


def test_resident_process_reloads_usd_modified_on_disk(usd):
    from pxr import Usd, UsdGeom

    cached = Usd.Stage.Open(str(usd))
    assert inspect_stage(usd)["bounds_m"] == [[0, 0, 0], [1, 0, 1]]
    # An editor writes the source while this process still holds its prior layer.
    usd.write_text(usd.read_text().replace("(100, 0, 0)", "(200, 0, 0)"))
    assert UsdGeom.Mesh(cached.GetPrimAtPath("/World/Table")).GetPointsAttr().Get()[1][0] == 100
    assert inspect_stage(usd)["bounds_m"] == [[0, 0, 0], [2, 0, 1]]


def test_hidden_only_stage_is_rejected(usd, tmp_path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Table")).MakeInvisible()
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="没有可见网格"):
        prepare_static_stage(usd, tmp_path / "cache.usda")


def test_oversized_background_rejected_before_export(usd, tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.genesis import usd_scene

    report = inspect_stage(usd)
    report["visible_triangles"] = 5_000_001
    monkeypatch.setattr(usd_scene, "inspect_stage", lambda _: report)
    with pytest.raises(ValueError, match="LOD"):
        prepare_static_stage(usd, tmp_path / "cache.usda")
    assert not (tmp_path / "cache.usda").exists()


def test_room_camera_stays_in_scene_bounds_after_pan():
    from jiuwensymbiosis.simulators.common.camera import OrbitCamera

    camera = OrbitCamera(**initial_camera("home/test", [[10, -20, -2], [20, -10, 2]]))
    assert camera.target[0] > 10
    panned = camera.command("pan", dx=0.1)
    assert panned.target[0] > 10  # no snap back to the tabletop's [-2,2] limits
    assert panned.distance == camera.distance


def test_standalone_catalog_ignores_unrelated_assets_package(tmp_path):
    directory = Path(usd_probe.__file__).parent.parent / "common"
    script = """
import sys
from types import ModuleType
sys.path.insert(0, sys.argv[1])
foreign = ModuleType('assets')
sys.modules['assets'] = foreign
before = list(sys.path)
import scene_catalog
assert scene_catalog.AssetLibrary.__module__ != 'assets'
assert sys.modules['assets'] is foreign
assert sys.path == before
assert not {'jiuwensymbiosis', 'openjiuwen', 'torch', 'genesis'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(directory)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("succeeds", [False, True])
def test_probe_writes_json_result_and_failure_exit(tmp_path, monkeypatch, capsys, succeeds):
    def render(*args, **kwargs):
        if not succeeds:
            raise ValueError("test render failure")
        return {"ok": True, "scene_id": "test"}

    monkeypatch.setattr(usd_probe, "render", render)
    monkeypatch.setattr(sys, "argv", ["usd_probe", "--scene", "test", "--output", str(tmp_path)])
    if succeeds:
        usd_probe.main()
    else:
        with pytest.raises(SystemExit) as error:
            usd_probe.main()
        assert error.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is succeeds
    assert result == json.loads((tmp_path / "report.json").read_text())
    if not succeeds:
        assert result["error"] == "test render failure"


def test_surface_resolution_does_not_select_empty_space_inside_a_box(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    source = tmp_path / "objects.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    model = UsdGeom.Xform.Define(stage, "/World/chair")
    model.GetPrim().SetMetadata("kind", "component")
    model.AddTranslateOp().Set(Gf.Vec3d(100, 200, 300))
    mesh = UsdGeom.Mesh.Define(stage, "/World/chair/mesh")
    mesh.CreatePointsAttr([(0, 0, 0), (100, 0, 0), (0, 100, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateExtentAttr([(0, 0, 0), (100, 100, 0)])
    hidden = UsdGeom.Mesh.Define(stage, "/World/hidden")
    hidden.CreateVisibilityAttr("invisible")
    stage.GetRootLayer().Save()
    before = source.read_bytes()
    index = UsdPickIndex(source)
    hit = index.resolve([1.2, -3, 2.2])
    assert hit["path"] == "/World/chair"
    assert hit["name"] == "chair"
    assert hit["bounds_m"] == [[1, -3, 2], [2, -3, 3]]
    assert hit["surface_error_m"] < 1e-6
    with pytest.raises(ValueError, match="未能对应"):
        index.resolve([1.9, -3, 2.9])  # In the AABB, outside the triangle.
    assert len(index.meshes) == 1
    assert source.read_bytes() == before


def test_export_loader_isolated_from_core_and_same_named_modules(tmp_path):
    root = Path(__file__).resolve().parents[4]
    helper = root / "scripts/simulator/genesis/_bootstrap.py"
    probe = """
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

entry = Path(sys.argv[1])
original_path = list(sys.path)
for name in ('camera', 'indoor', 'occupancy', 'scene_catalog', 'genesis'):
    sys.modules[name] = ModuleType(name)
spec = importlib.util.spec_from_file_location('export_bootstrap', entry)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)
for name, attribute in (
    ('camera', 'OrbitCamera'), ('indoor', 'read_room_meshes'),
    ('occupancy', 'build_occupancy'), ('scene_catalog', 'AssetLibrary'),
    ('rendering', 'SceneRenderer'),
):
    module = bootstrap.load_genesis_module(name)
    assert hasattr(module, attribute), (name, attribute)
    assert module is bootstrap.load_genesis_module(name)
assert sys.path == original_path
assert 'openjiuwen' not in sys.modules
assert 'jiuwensymbiosis' not in sys.modules
assert not hasattr(sys.modules['genesis'], 'OrbitCamera')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(helper)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
