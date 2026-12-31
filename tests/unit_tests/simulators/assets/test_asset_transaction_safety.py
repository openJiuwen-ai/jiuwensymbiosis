# coding: utf-8
"""Asset publication transaction rollback and path-traversal / symlink-escape counterexamples."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from jiuwensymbiosis.simulators.assets import companions, index, mjcf, probe, robot_assets
from jiuwensymbiosis.simulators.assets.config import RootSpec, load_config
from jiuwensymbiosis.simulators.assets.index import AssetLibrary, build_index
from jiuwensymbiosis.simulators.assets.models import Asset, AssetError, local_file, relative_path
from jiuwensymbiosis.simulators.assets.robot_assets import _publish_registration, upsert_root_entry


def _make_mjcf_root(root: Path, filename: str = "robot.xml") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / filename).write_text('<mujoco model="demo"><worldbody/></mujoco>\n', encoding="utf-8")
    return root


def _mjcf_entry(root_id: str, root: Path, filename: str = "robot.xml") -> dict[str, object]:
    return {"id": root_id, "path": str(root), "scanner": "mjcf", "entries": [filename]}


def _assert_published_pair_consistent(config_path: Path, expected_roots: set[str], expected_asset_id: str) -> None:
    cfg = load_config(config_path)
    assert set(cfg.roots) == expected_roots
    with closing(sqlite3.connect(cfg.index.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    library = AssetLibrary(cfg.index)
    status = library.status()
    assert status["config_digest"] == cfg.digest
    assert set(status["by_root"]) == expected_roots
    resolved = library.resolve(expected_asset_id)
    assert resolved.asset.id == expected_asset_id
    assert resolved.preview_path.is_file()


# ---------------------------------------------------------------------------
# 1. Candidate config failure preserves original config + SQLite index
# ---------------------------------------------------------------------------


def test_candidate_config_write_failure_preserves_published_pair_and_cleans_temp(tmp_path: Path, monkeypatch) -> None:
    """An OSError while writing the candidate YAML keeps original YAML & SQLite consistent with no stray temp files."""
    home = tmp_path / "home"
    root_a = _make_mjcf_root(tmp_path / "root_a", "alpha.xml")
    root_b = _make_mjcf_root(tmp_path / "root_b", "beta.xml")
    config_path, manifest = upsert_root_entry(_mjcf_entry("root_a", root_a, "alpha.xml"), home=home)
    asset_a = AssetLibrary(load_config(config_path).index).search().items[0].id
    assert manifest["total"] == 1

    orig_cfg = load_config(config_path)
    orig_bytes = (config_path.read_bytes(), orig_cfg.index.read_bytes())

    real_write_text = Path.write_text

    def fail_candidate_write(self: Path, *args: Any, **kwargs: Any) -> int:
        if self.parent == config_path.parent and self.suffix == ".yaml" and self != config_path:
            raise OSError("simulated ENOSPC writing candidate assets.yaml")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_candidate_write)
    with pytest.raises(OSError, match="simulated ENOSPC"):
        upsert_root_entry(_mjcf_entry("root_b", root_b, "beta.xml"), home=home)

    assert (config_path.read_bytes(), orig_cfg.index.read_bytes()) == orig_bytes
    _assert_published_pair_consistent(config_path, {"root_a"}, asset_a)
    assert sorted(p.name for p in config_path.parent.iterdir()) == ["assets.yaml"]


def test_candidate_config_validation_failure_preserves_published_pair(tmp_path: Path) -> None:
    """An invalid merged candidate config fails during load_config(candidate) without touching live YAML or SQLite."""
    home = tmp_path / "home"
    root_a = _make_mjcf_root(tmp_path / "root_a", "alpha.xml")
    config_path, _ = upsert_root_entry(_mjcf_entry("root_a", root_a, "alpha.xml"), home=home)
    orig_cfg = load_config(config_path)
    asset_a = AssetLibrary(orig_cfg.index).search().items[0].id
    orig_bytes = (config_path.read_bytes(), orig_cfg.index.read_bytes())

    invalid_data = {
        "version": 1,
        "index": str(orig_cfg.index.with_suffix(".invalid")),
        "roots": [_mjcf_entry("root_a", root_a, "alpha.xml")],
    }
    with pytest.raises(AssetError, match="无法读取资产配置"):
        _publish_registration(config_path, invalid_data)

    assert (config_path.read_bytes(), orig_cfg.index.read_bytes()) == orig_bytes
    _assert_published_pair_consistent(config_path, {"root_a"}, asset_a)
    assert sorted(p.name for p in config_path.parent.iterdir()) == ["assets.yaml"]


# ---------------------------------------------------------------------------
# 2. Index build failure preserves original config + SQLite index
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        AssetError("simulated scanner/index build error"),
        sqlite3.OperationalError("database or disk is full"),
    ],
)
def test_index_build_failure_during_registration_preserves_original_pair(
    tmp_path: Path, monkeypatch, error: Exception
) -> None:
    """If staged index build fails, original config and SQLite index remain intact, readable, and free of temp debris."""
    home = tmp_path / "home"
    root_a = _make_mjcf_root(tmp_path / "root_a", "alpha.xml")
    root_b = _make_mjcf_root(tmp_path / "root_b", "beta.xml")
    config_path, _ = upsert_root_entry(_mjcf_entry("root_a", root_a, "alpha.xml"), home=home)
    orig_cfg = load_config(config_path)
    asset_a = AssetLibrary(orig_cfg.index).search().items[0].id
    orig_bytes = (config_path.read_bytes(), orig_cfg.index.read_bytes())

    def fail_write_index(cfg: Any) -> dict[str, Any]:
        del cfg
        raise error

    monkeypatch.setattr(robot_assets, "write_asset_index", fail_write_index)
    with pytest.raises(type(error)):
        upsert_root_entry(_mjcf_entry("root_b", root_b, "beta.xml"), home=home)

    assert (config_path.read_bytes(), orig_cfg.index.read_bytes()) == orig_bytes
    _assert_published_pair_consistent(config_path, {"root_a"}, asset_a)
    assert sorted(p.name for p in config_path.parent.iterdir()) == ["assets.yaml"]
    assert sorted(p.name for p in orig_cfg.index.parent.iterdir()) == ["index.sqlite"]


def test_direct_build_index_failure_retains_existing_sqlite_snapshot(tmp_path: Path, monkeypatch) -> None:
    """When write_asset_index fails mid-write (e.g. sqlite error), the previously published index.sqlite stays intact."""
    home = tmp_path / "home"
    root_a = _make_mjcf_root(tmp_path / "root_a", "alpha.xml")
    config_path, _ = upsert_root_entry(_mjcf_entry("root_a", root_a, "alpha.xml"), home=home)
    orig_cfg = load_config(config_path)
    asset_a = AssetLibrary(orig_cfg.index).search().items[0].id
    orig_index_bytes = orig_cfg.index.read_bytes()

    real_replace = index.os.replace

    def fail_atomic_replace(src: Any, dst: Any) -> None:
        if Path(dst) == orig_cfg.index:
            raise OSError("simulated os.replace failure")
        real_replace(src, dst)

    monkeypatch.setattr(index.os, "replace", fail_atomic_replace)
    with pytest.raises(OSError, match="simulated os.replace failure"):
        build_index(config_path)

    assert orig_cfg.index.read_bytes() == orig_index_bytes
    _assert_published_pair_consistent(config_path, {"root_a"}, asset_a)
    assert sorted(p.name for p in orig_cfg.index.parent.iterdir()) == ["index.sqlite"]


# ---------------------------------------------------------------------------
# 3. Final swap failure (config swap & index swap, existing & first-time)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_target", ["config_replace", "index_replace"])
def test_final_swap_failure_rolls_back_and_keeps_pair_readable_and_consistent(
    tmp_path: Path, monkeypatch, fail_target: str
) -> None:
    """Failure on either final replace rolls back so original YAML & SQLite remain consistent and readable."""
    home = tmp_path / "home"
    root_a = _make_mjcf_root(tmp_path / "root_a", "alpha.xml")
    root_b = _make_mjcf_root(tmp_path / "root_b", "beta.xml")
    config_path, _ = upsert_root_entry(_mjcf_entry("root_a", root_a, "alpha.xml"), home=home)
    orig_cfg = load_config(config_path)
    asset_a = AssetLibrary(orig_cfg.index).search().items[0].id
    orig_bytes = (config_path.read_bytes(), orig_cfg.index.read_bytes())

    real_replace = Path.replace

    def fail_on_swap(self: Path, target: Path) -> Path:
        if fail_target == "config_replace" and target == config_path and self.suffix == ".yaml":
            raise OSError("simulated config swap failure")
        if fail_target == "index_replace" and target == orig_cfg.index:
            raise OSError("simulated index swap failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_on_swap)
    with pytest.raises(OSError, match="simulated .* swap failure"):
        upsert_root_entry(_mjcf_entry("root_b", root_b, "beta.xml"), home=home)

    assert (config_path.read_bytes(), orig_cfg.index.read_bytes()) == orig_bytes
    _assert_published_pair_consistent(config_path, {"root_a"}, asset_a)
    assert sorted(p.name for p in config_path.parent.iterdir()) == ["assets.yaml"]
    assert sorted(p.name for p in orig_cfg.index.parent.iterdir()) == ["index.sqlite"]


def test_first_time_registration_index_swap_failure_removes_orphan_config(tmp_path: Path, monkeypatch) -> None:
    """When first-time registration fails at staged_index.replace, rollback deletes the newly placed assets.yaml."""
    home = tmp_path / "home"
    root_a = _make_mjcf_root(tmp_path / "root_a", "alpha.xml")
    expected_config = home / "configs/simulators/assets.yaml"
    expected_index = home / "outputs/simulator-assets/index.sqlite"

    real_replace = Path.replace

    def fail_index_replace(self: Path, target: Path) -> Path:
        if target == expected_index:
            raise OSError("first-time index swap failed")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_index_replace)
    with pytest.raises(OSError, match="first-time index swap failed"):
        upsert_root_entry(_mjcf_entry("root_a", root_a, "alpha.xml"), home=home)

    assert not expected_config.exists()
    assert not expected_index.exists()
    assert list(expected_config.parent.iterdir()) == []
    assert list(expected_index.parent.iterdir()) == []


# ---------------------------------------------------------------------------
# 4. Path traversal & symlink escape across asset boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_relative",
    [
        "",
        "../outside.urdf",
        "sub/../../outside.urdf",
        "/etc/passwd",
        r"meshes\arm.obj",
        "file:///etc/passwd",
        "package://robot/mesh.obj",
        "C:robot.urdf",
    ],
)
def test_relative_path_and_local_file_reject_traversal_and_unsafe_syntax(tmp_path: Path, bad_relative: str) -> None:
    root = tmp_path / "assets_root"
    root.mkdir()
    with pytest.raises(AssetError):
        relative_path(bad_relative)
    with pytest.raises(AssetError):
        local_file(root, bad_relative)


def test_local_file_rejects_file_and_directory_symlink_escapes(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret = outside_dir / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    root = tmp_path / "root"
    root.mkdir()
    (root / "file_escape.txt").symlink_to(secret)
    (root / "dir_escape").symlink_to(outside_dir)

    with pytest.raises(AssetError, match="离开根目录"):
        local_file(root, "file_escape.txt")
    with pytest.raises(AssetError, match="离开根目录"):
        local_file(root, "dir_escape/secret.txt")


@pytest.mark.parametrize(
    "spec_kwargs",
    [
        {"id": "r1", "path": "/tmp/x", "scanner": "mjcf", "entries": ["../escape.xml"]},
        {"id": "r1", "path": "/tmp/x", "scanner": "mjcf", "entries": ["/abs.xml"]},
        {"id": "r1", "path": "/tmp/x", "scanner": "geniesim", "content_path": "../escape"},
        {
            "id": "r1",
            "path": "/tmp/x",
            "scanner": "content_tree",
            "families": {"../escape": {"kind": "robot"}},
        },
        {
            "id": "r1",
            "path": "/tmp/x",
            "scanner": "content_tree",
            "families": {"robots": {"kind": "robot", "preview_depth_overrides": {"../bad": 2}}},
        },
    ],
)
def test_root_spec_rejects_path_traversal_in_config_fields(spec_kwargs: dict[str, Any]) -> None:
    with pytest.raises((ValidationError, AssetError)):
        RootSpec.model_validate(spec_kwargs)


def test_probe_urdf_rejects_traversal_and_symlink_escapes_in_urdf_obj_mtl_and_gltf(tmp_path: Path) -> None:
    """probe_urdf rejects .. traversal and symlink escapes across URDF mesh, OBJ mtllib, MTL texture, and glTF URI."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_obj = outside / "escape.obj"
    outside_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    outside_mtl = outside / "escape.mtl"
    outside_mtl.write_text("newmtl m\n", encoding="utf-8")
    outside_tex = outside / "escape.png"
    outside_tex.write_bytes(b"\x89PNG\r\n\x1a\n")

    root = tmp_path / "root"
    sub = root / "robot"
    sub.mkdir(parents=True)

    # 1. URDF <mesh> parent traversal
    urdf_trav = sub / "trav.urdf"
    urdf_trav.write_text(
        '<robot name="r"><link name="base"><visual><geometry><mesh filename="../../outside/escape.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="越界"):
        probe.probe_urdf(urdf_trav, root)

    # 2. URDF <mesh> symlink escape
    (sub / "sym.obj").symlink_to(outside_obj)
    urdf_sym = sub / "sym.urdf"
    urdf_sym.write_text(
        '<robot name="r"><link name="base"><visual><geometry><mesh filename="sym.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="越界"):
        probe.probe_urdf(urdf_sym, root)

    # 3. OBJ mtllib symlink escape
    (sub / "sym.mtl").symlink_to(outside_mtl)
    obj_mtl = sub / "with_mtl.obj"
    obj_mtl.write_text("mtllib sym.mtl\nv 0 0 0\n", encoding="utf-8")
    urdf_obj = sub / "obj_mtl.urdf"
    urdf_obj.write_text(
        '<robot name="r"><link name="base"><visual><geometry><mesh filename="with_mtl.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="越界"):
        probe.probe_urdf(urdf_obj, root)

    # 4. MTL map_Kd traversal & symlink escape
    (sub / "sym.png").symlink_to(outside_tex)
    mtl_local = sub / "local.mtl"
    mtl_local.write_text("newmtl m\nmap_Kd sym.png\n", encoding="utf-8")
    obj_tex = sub / "with_tex.obj"
    obj_tex.write_text("mtllib local.mtl\nv 0 0 0\n", encoding="utf-8")
    urdf_tex = sub / "tex.urdf"
    urdf_tex.write_text(
        '<robot name="r"><link name="base"><visual><geometry><mesh filename="with_tex.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="越界"):
        probe.probe_urdf(urdf_tex, root)

    # 5. glTF image URI symlink escape
    gltf_path = sub / "mesh.gltf"
    gltf_path.write_text(json.dumps({"asset": {"version": "2.0"}, "images": [{"uri": "sym.png"}]}), encoding="utf-8")
    urdf_gltf = sub / "gltf.urdf"
    urdf_gltf.write_text(
        '<robot name="r"><link name="base"><visual><geometry><mesh filename="mesh.gltf"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="越界"):
        probe.probe_urdf(urdf_gltf, root)


def test_mjcf_files_rejects_include_and_mesh_symlink_escapes(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_inc = outside / "inc.xml"
    outside_inc.write_text("<mujocoinclude/>", encoding="utf-8")
    outside_mesh = outside / "part.stl"
    outside_mesh.write_bytes(b"solid part\nendsolid part\n")

    root = tmp_path / "mjcf_root"
    root.mkdir()
    (root / "sym_inc.xml").symlink_to(outside_inc)
    (root / "sym_part.stl").symlink_to(outside_mesh)

    (root / "via_inc.xml").write_text('<mujoco><include file="sym_inc.xml"/></mujoco>', encoding="utf-8")
    with pytest.raises(AssetError, match="离开资产根目录"):
        mjcf.mjcf_files(root, "via_inc.xml")

    (root / "via_mesh.xml").write_text(
        '<mujoco><asset><mesh name="p" file="sym_part.stl"/></asset><worldbody/></mujoco>', encoding="utf-8"
    )
    with pytest.raises(AssetError, match="离开资产根目录"):
        mjcf.mjcf_files(root, "via_mesh.xml")


def test_companions_and_material_bundle_reject_traversal_and_symlink_escapes(tmp_path: Path) -> None:
    """export_manifest.json and materials/manifest.json both fail closed on traversal or symlink escape."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_urdf = outside / "evil.urdf"
    outside_urdf.write_text('<robot name="evil"/>', encoding="utf-8")

    root = tmp_path / "lib"
    bot_dir = root / "robots/demo"
    bot_dir.mkdir(parents=True)
    usd = bot_dir / "demo.usd"
    usd.write_text("#usda 1.0\n", encoding="utf-8")
    base_asset = Asset(
        id="library://lib/robots/demo/demo",
        root_id="lib",
        name="demo",
        kind="robot",
        category="robots",
        representations={"source": "robots/demo/demo.usd"},
    )

    # 1. export_manifest referencing escaping symlink URDF
    (bot_dir / "link.urdf").symlink_to(outside_urdf)
    manifest_file = bot_dir / "export_manifest.json"
    manifest_file.write_text(json.dumps({"source": "demo.usd", "urdf": "link.urdf"}), encoding="utf-8")
    with pytest.raises(AssetError, match="离开根目录"):
        companions.attach_companions(base_asset, root)

    # 2. materials/manifest.json referencing escaping render_urdf via ..
    manifest_file.unlink()
    (bot_dir / "link.urdf").unlink()
    good_urdf = bot_dir / "demo.urdf"
    good_urdf.write_text('<robot name="good"/>', encoding="utf-8")
    mat_dir = bot_dir / "materials"
    mat_dir.mkdir()
    (mat_dir / "manifest.json").write_text(
        json.dumps(
            {
                "physics_urdf_sha256": hashlib.sha256(good_urdf.read_bytes()).hexdigest(),
                "render_urdf": "../demo.urdf",
                "files_sha256": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="相对路径"):
        companions.attach_companions(base_asset, root)


def test_asset_library_resolve_rejects_post_build_symlink_escape(tmp_path: Path) -> None:
    """Replacing an indexed file with a symlink pointing outside the root causes AssetLibrary.resolve to fail closed."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_xml = outside / "escaped.xml"
    outside_xml.write_text('<mujoco model="evil"><worldbody/></mujoco>\n', encoding="utf-8")

    home = tmp_path / "home"
    root_a = _make_mjcf_root(tmp_path / "root_a", "robot.xml")
    config_path, _ = upsert_root_entry(_mjcf_entry("root_a", root_a, "robot.xml"), home=home)
    library = AssetLibrary(load_config(config_path).index)
    asset_id = library.search().items[0].id

    # Swap indexed entry with symlink escaping outside root_a.
    (root_a / "robot.xml").unlink()
    (root_a / "robot.xml").symlink_to(outside_xml)
    with pytest.raises(AssetError, match="离开根目录"):
        library.resolve(asset_id)
