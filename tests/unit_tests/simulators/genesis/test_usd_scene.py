"""Asset boundaries and USD preparation; no Genesis/CUDA runtime required."""

import hashlib

import pytest
import yaml

from jiuwensymbiosis.simulators.assets import build_index, load_config
from jiuwensymbiosis.simulators.assets import index as asset_index
from jiuwensymbiosis.simulators.backends.genesis.usd_scene import initial_camera, inspect_stage, prepare_static_stage
from jiuwensymbiosis.simulators.common.scene_catalog import scene_catalog, scene_path


def test_catalog_only_resolves_local_entries(tmp_path, monkeypatch):
    monkeypatch.setenv("JIUWENSYMBIOSIS_SIMULATOR_HOME", str(tmp_path))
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
    from jiuwensymbiosis.simulators.backends.genesis import usd_scene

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


def test_large_asset_diagnostics_are_preserved_without_overflowing_ipc(tmp_path):
    import json

    from jiuwensymbiosis.simulators.backends.genesis.usd_scene import publish_stage_audit
    from jiuwensymbiosis.simulators.common.ipc import Mailbox

    audit = {"missing_assets": [f"materials/{i}/" + "x" * 200 for i in range(500)], "visible_meshes": 42}
    audit["shaders"] = {"长" * 2048: 42}
    audit["mdl_modules"] = ["module/" + "x" * 800]
    path = tmp_path / "audit.json"
    public = publish_stage_audit(audit, path)
    mailbox_path = tmp_path / "mailbox"
    mailbox_path.touch()
    mailbox = Mailbox(mailbox_path, frame_bytes=64)
    try:
        mailbox.write_status({"scene": public})
        assert mailbox.read_status()["scene"] == public
    finally:
        mailbox.close()
    assert public["missing_assets_count"] == 500
    assert public["missing_assets_truncated"] is True
    assert public["shaders_truncated"] and public["shaders"] == {}
    assert public["mdl_modules_count"] == 1
    assert public["mdl_modules_truncated"]
    assert len(public["mdl_modules"][0]) == 512
    assert json.loads(path.read_text()) == audit


@pytest.mark.parametrize("axis, reset", [("Y", False), ("Z", True)])
def test_scene_mutation_moves_nested_scaled_mesh_in_world_metres_and_deactivates_peer(usd, tmp_path, axis, reset):
    import json

    import numpy as np
    from pxr import Usd, UsdGeom

    from jiuwensymbiosis.simulators.backends.genesis.indoor import read_room_meshes

    stage = Usd.Stage.Open(str(usd))
    parent = UsdGeom.Xform(stage.GetDefaultPrim())
    UsdGeom.SetStageUpAxis(stage, axis)
    parent.AddRotateZOp().Set(90)
    parent.AddScaleOp().Set((2, 3, 4))
    table = stage.GetPrimAtPath("/World/Table")
    UsdGeom.Xformable(table).SetResetXformStack(reset)
    UsdGeom.Xformable(table).AddTranslateOp().Set((100, -10, 20))
    UsdGeom.Xform.Define(stage, "/World/Other")
    stage.GetRootLayer().Save()
    before = {m.path: m.mesh.bounds for m in read_room_meshes(usd)}
    source_digest = hashlib.sha256(usd.read_bytes()).hexdigest()
    config = tmp_path / "changes.json"
    delta = [1.2, -0.5, 0.25]
    config.write_text(
        json.dumps(
            [
                {"op": "deactivate", "prim_path": "/World/Other"},
                {"op": "translate_delta", "prim_path": "/World/Table", "delta_m": delta},
            ]
        )
    )
    output = tmp_path / "changed.usda"
    report = prepare_static_stage(usd, output, scene_mutations_json=config)
    assert hashlib.sha256(usd.read_bytes()).hexdigest() == source_digest
    assert report["scene_override"]["mutations_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert report["scene_override"]["layer_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert not Usd.Stage.Open(str(output)).GetPrimAtPath("/World/Other").IsActive()
    after = {m.path: m.mesh.bounds for m in read_room_meshes(output)}
    assert np.allclose(after["/World/Table"], before["/World/Table"] + np.asarray(delta))
    assert np.allclose(report["bounds_m"], after["/World/Table"])


@pytest.mark.parametrize(
    "mutation",
    [
        {"op": "deactivate", "prim_path": "/World/Table"},
        {"op": "deactivate", "prim_path": "/World/Missing"},
        {"op": "deactivate", "prim_path": "Table"},
        {"op": "translate_delta", "prim_path": "/World/Table", "delta_m": [0, True, 1]},
        {"op": "translate_delta", "prim_path": "/World/Table", "delta_m": [0, 1, float("inf")]},
        {"op": "translate_delta", "prim_path": "/World/Table", "delta_m": [0, 1]},
    ],
)
def test_invalid_scene_mutation_preserves_source_and_prior_output(usd, tmp_path, mutation):
    import json

    source_before = usd.read_bytes()
    output = tmp_path / "background.usda"
    prepare_static_stage(usd, output)
    before = output.read_bytes()
    config = tmp_path / "changes.json"
    config.write_text(json.dumps([mutation]))
    with pytest.raises(ValueError):
        prepare_static_stage(usd, output, scene_mutations_json=config)
    assert output.read_bytes() == before
    assert usd.read_bytes() == source_before


def test_runtime_lighting_uses_mutated_stage(usd, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pxr import Usd, UsdLux

    from jiuwensymbiosis.simulators.backends.genesis import scene_runtime
    from jiuwensymbiosis.simulators.common.camera import PreviewSettings

    stage = Usd.Stage.Open(str(usd))
    (tmp_path / "indoor.hdr").touch()
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateTextureFileAttr("indoor.hdr")
    UsdLux.RectLight.Define(stage, "/World/Lamp")
    stage.GetRootLayer().Save()
    source_before = usd.read_bytes()
    asset = SimpleNamespace(
        root=tmp_path, preview_path=usd, asset=SimpleNamespace(preview_mode="static_usd", category="test", name="room")
    )
    monkeypatch.setattr(scene_runtime, "resolve_genesis_world_assets", lambda settings: (asset, None))
    monkeypatch.setattr(scene_runtime.RuntimeScene, "_build_physics", lambda self: None)
    monkeypatch.setattr(scene_runtime.RuntimeScene, "build_renderer", lambda self, settings: None)
    from jiuwensymbiosis.simulators.backends.genesis.source_lighting import read_source_lighting

    monkeypatch.setattr(
        scene_runtime, "load_source_lighting", lambda path, scene_id: read_source_lighting(path, exposure_ev=0)
    )
    mutation = tmp_path / "edit.json"
    mutation.write_text('[{"op":"deactivate","prim_path":"/World/Lamp"}]')
    world = scene_runtime.RuntimeScene(PreviewSettings(scene_id="room"), tmp_path, scene_mutations_json=mutation)
    try:
        from pathlib import Path

        audit_path = Path(world.info["asset_audit_path"])
        assert audit_path.is_file()
        assert world.lighting.rectangles == ()
        assert usd.read_bytes() == source_before
    finally:
        world.close()
    assert not audit_path.exists()


@pytest.mark.parametrize("edited", [False, True])
def test_collision_cache_reads_selected_geometry(usd, tmp_path, monkeypatch, edited):
    import sys
    from types import SimpleNamespace

    import numpy as np

    from jiuwensymbiosis.simulators.backends.genesis import scene_runtime
    from jiuwensymbiosis.simulators.backends.genesis.indoor import read_room_meshes
    from jiuwensymbiosis.simulators.backends.genesis.scene_cache import RoomSceneCache
    from jiuwensymbiosis.simulators.common.camera import PreviewSettings

    class CollisionInputChecked(Exception):
        pass

    baseline = read_room_meshes(usd)[0].mesh.bounds
    asset = SimpleNamespace(
        preview_path=usd, asset=SimpleNamespace(preview_mode="static_usd", category="test", name="room")
    )
    monkeypatch.setattr(scene_runtime, "resolve_genesis_world_assets", lambda settings: (asset, None))
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace())
    shared_cache = tmp_path / "shared"
    monkeypatch.setenv("JIUWENSYMBIOSIS_GENESIS_SCENE_CACHE", str(shared_cache))

    def check_cache(cache, source, options, directory, **kwargs):
        assert cache.root == (directory / "collision-cache" if edited else shared_cache)
        assert source == (directory / "background.usda" if edited else usd)
        expected = baseline + [0.5, 0, 0] if edited else baseline
        np.testing.assert_allclose(read_room_meshes(source)[0].mesh.bounds, expected)
        raise CollisionInputChecked

    monkeypatch.setattr(RoomSceneCache, "prepare", check_cache)
    mutation = tmp_path / "edit.json"
    mutation.write_text('[{"op":"translate_delta","prim_path":"/World/Table","delta_m":[0.5,0,0]}]')
    with pytest.raises(CollisionInputChecked):
        scene_runtime.RuntimeScene(
            PreviewSettings(scene_id="room"), tmp_path, scene_mutations_json=mutation if edited else None
        )


def test_genesis_asset_pair_admission(monkeypatch):
    from types import SimpleNamespace

    from jiuwensymbiosis.simulators.backends.genesis.scene_catalog import resolve_genesis_world_assets
    from jiuwensymbiosis.simulators.common import scene_catalog
    from jiuwensymbiosis.simulators.common.camera import PreviewSettings

    def resolve(name, engine):
        assert engine == "genesis"
        return SimpleNamespace(asset=SimpleNamespace(preview_mode=name))

    monkeypatch.setattr(scene_catalog, "resolve_scene", resolve)
    asset, robot = resolve_genesis_world_assets(
        PreviewSettings(scene_id="static_usd", robot_id="urdf", robot_mode="moz1_wheels")
    )
    assert (asset.asset.preview_mode, robot.asset.preview_mode) == ("static_usd", "urdf")
    with pytest.raises(ValueError, match="USD"):
        resolve_genesis_world_assets(PreviewSettings(scene_id="urdf", robot_id="urdf"))
    with pytest.raises(ValueError, match="URDF"):
        resolve_genesis_world_assets(PreviewSettings(scene_id="static_usd", robot_mode="moz1_wheels"))
