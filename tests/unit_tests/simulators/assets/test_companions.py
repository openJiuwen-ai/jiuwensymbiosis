"""Scanner association is based on provenance or exact names, never arbitrary URDF choice."""

import hashlib
import json
import xml.etree.ElementTree as ET

import pytest

from jiuwensymbiosis.simulators.assets import AssetError, AssetLibrary, build_index, load_config, probe_asset
from jiuwensymbiosis.simulators.genesis.urdf_compat import build_export_manifest


def test_export_manifest_can_identify_a_differently_named_urdf(asset_fixture):
    library, config, roots, _, write = asset_fixture
    directory = roots["spiritai"] / "moz/urdf"
    (directory / "robot.urdf").rename(directory / "kinematics.urdf")
    write(
        "spiritai",
        "moz/urdf/export_manifest.json",
        json.dumps(
            {
                "source": "../robot.usda",
                "urdf": "kinematics.urdf",
                "file_meshes_are_zup": True,
            }
        ),
    )
    build_index(config)
    resolved = library.resolve("library://spiritai/moz/robot")
    assert resolved.preview_path.name == "kinematics.urdf"
    assert set(resolved.paths) == {"source", "genesis_urdf", "nyx_urdf", "material_manifest", "export_manifest"}
    assert probe_asset(library, resolved.asset.id)["material_bundle"] == "sha256_verified"


def test_plain_same_named_urdf_is_discovered_for_both_robot_layouts(asset_fixture):
    library, config, _, _, write = asset_fixture
    for root, relative in (("geniesim", "robot/Arm/robot.urdf"), ("catalog", "Robots/Vendor/Arm/urdf/arm.urdf")):
        write(root, relative, '<robot name="test"><link name="base"/></robot>')
    build_index(config)
    assert library.search(preview_mode="urdf").total == 3
    for root in ("geniesim", "catalog"):
        asset = library.search(root_id=root, preview_mode="urdf").items[0]
        assert asset.options["file_meshes_are_zup"] is False
        assert set(library.resolve(asset.id).paths) == {"source", "genesis_urdf"}


@pytest.mark.parametrize(
    "issue",
    [
        "ambiguous",
        "wrong_export_source",
        "wrong_material_source",
        "outside_urdf",
        "missing_render",
        "malformed",
        "missing_manifest",
    ],
)
def test_invalid_companion_associations_leave_old_index_intact(asset_fixture, issue, tmp_path):
    library, config, roots, _, write = asset_fixture
    before = config.index.read_bytes()
    if issue == "ambiguous":
        write("geniesim", "robot/Arm/robot.urdf", '<robot name="one"/>')
        write("geniesim", "robot/Arm/urdf/robot.urdf", '<robot name="two"/>')
    elif issue == "wrong_export_source":
        write(
            "spiritai",
            "moz/urdf/export_manifest.json",
            json.dumps(
                {
                    "source": "../variant.usda",
                    "urdf": "robot.urdf",
                }
            ),
        )
    elif issue == "wrong_material_source":
        path = roots["spiritai"] / "moz/urdf/materials/manifest.json"
        data = json.loads(path.read_text())
        data["source"] = "../../variant.usda"
        path.write_text(json.dumps(data))
    elif issue == "outside_urdf":
        outside = tmp_path / "outside.urdf"
        outside.touch()
        write(
            "spiritai", "moz/urdf/export_manifest.json", json.dumps({"source": "../robot.usda", "urdf": str(outside)})
        )
    elif issue == "missing_render":
        (roots["spiritai"] / "moz/urdf/materials/robot.urdf").unlink()
    elif issue == "malformed":
        write("spiritai", "moz/urdf/export_manifest.json", "[]")
    else:
        (roots["spiritai"] / "moz/urdf/materials/manifest.json").unlink()
    with pytest.raises(AssetError):
        build_index(config)
    assert config.index.read_bytes() == before
    assert library.search().total == 10


def test_unrelated_urdf_does_not_become_a_robot_representation(asset_fixture):
    library, config, _, _, write = asset_fixture
    write("geniesim", "robot/Arm/urdf/gripper.urdf", '<robot name="gripper"/>')
    build_index(config)
    asset = library.get("library://geniesim/robot/Arm/robot")
    assert asset.preview_mode is None
    assert set(asset.representations) == {"source"}


def test_material_hashes_are_checked_from_the_index_snapshot(asset_fixture):
    library, config, roots, _, write = asset_fixture
    texture = write("spiritai", "moz/urdf/materials/texture.png", "original")
    manifest = roots["spiritai"] / "moz/urdf/materials/manifest.json"
    data = json.loads(manifest.read_text())
    data["files_sha256"]["texture.png"] = hashlib.sha256(texture.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))
    build_index(config)
    texture.write_text("modified")
    # A live source-manifest edit cannot overwrite the database's published digest.
    data["files_sha256"]["texture.png"] = hashlib.sha256(texture.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))
    with pytest.raises(AssetError, match="摘要不匹配"):
        probe_asset(library, "library://spiritai/moz/robot")


def test_build_export_manifest_is_relocatable_across_roots(tmp_path):
    original_root = tmp_path / "machine_a" / "SpiritAIAssets" / "Robots"
    robot_dir = original_root / "moz"
    sub_dir = robot_dir / "SubUSDs"
    urdf_dir = robot_dir / "urdf"
    meshes_dir = urdf_dir / "meshes"
    sub_dir.mkdir(parents=True)
    meshes_dir.mkdir(parents=True)

    source = robot_dir / "robot.usda"
    sub_layer = sub_dir / "base.usda"
    source.write_text("#usda 1.0\n", encoding="utf-8")
    sub_layer.write_text("#usda 1.0\n", encoding="utf-8")
    (robot_dir / "config.yaml").write_text("asset_path: robot.usda\n", encoding="utf-8")

    mesh = meshes_dir / "base.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    urdf = urdf_dir / "robot.urdf"
    urdf.write_text(
        '<robot name="moz"><link name="base"><visual><geometry><mesh filename="meshes/base.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )

    (urdf.parent / "export_manifest.json").write_text("{}")
    manifest = build_export_manifest(
        source=source.resolve(),
        output=urdf_dir.resolve(),
        urdf=urdf.resolve(),
        sources={
            str(source.resolve()): hashlib.sha256(source.read_bytes()).hexdigest(),
            str(sub_layer.resolve()): hashlib.sha256(sub_layer.read_bytes()).hexdigest(),
        },
        unchanged=True,
        isaacsim_version="6.0.1.0",
        compatibility=None,
        tree=ET.parse(urdf).getroot(),
        joints=[],
    )
    assert manifest["source"] == "../robot.usda"
    assert manifest["urdf"] == "robot.urdf"
    assert set(manifest["source_layers_sha256"]) == {"../robot.usda", "../SubUSDs/base.usda"}
    assert set(manifest["files_sha256"]) == {"meshes/base.obj", "robot.urdf"}
    (urdf_dir / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Simulate copying the exported directory tree onto a different machine/path.
    relocated_root = tmp_path / "machine_b" / "custom_assets" / "Robots"
    relocated_root.parent.mkdir(parents=True)
    original_root.rename(relocated_root)

    cfg_path = tmp_path / "assets.yaml"
    index_path = tmp_path / "index.sqlite"
    cfg_path.write_text(
        json.dumps(
            {
                "version": 1,
                "index": str(index_path),
                "roots": [{"id": "spiritai", "path": str(relocated_root), "scanner": "spiritai"}],
            }
        ),
        encoding="utf-8",
    )
    build_index(load_config(cfg_path))
    relocated_lib = AssetLibrary(index_path)
    resolved = relocated_lib.resolve("library://spiritai/moz/robot")
    assert resolved.preview_path == relocated_root / "moz" / "urdf" / "robot.urdf"
    report = probe_asset(relocated_lib, resolved.asset.id)
    assert report["urdf"]["genesis_urdf"]["dependencies"] == ["moz/urdf/meshes/base.obj"]
