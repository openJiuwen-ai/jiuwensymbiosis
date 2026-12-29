"""Shared model admission: structural variants, provenance and loaded defects."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from jiuwensymbiosis.simulators.adapters.moz1.omni_base import Moz1Base
from jiuwensymbiosis.simulators.backends.genesis.collision_audit import audit_loaded_model
from jiuwensymbiosis.simulators.backends.genesis.robot_model import prepare_robot_model, verify_model_files


@pytest.fixture
def model(tmp_path):
    source = tmp_path / "source.urdf"
    source.write_text("""<robot name="other_robot"><link name="root"/>
<link name="slider"><collision><origin xyz=".1 .2 .3" rpy="0 0 .4"/>
<geometry><box size=".1 .2 .3"/></geometry></collision>
<collision><origin xyz="0 0 1"/><geometry><box size=".3 .2 .1"/></geometry></collision></link>
<link name="follower"/><joint name="drive" type="prismatic"><parent link="root"/><child link="slider"/>
<axis xyz="1 0 0"/><limit lower="-.2" upper=".2" effort="inf" velocity="1"/></joint>
<joint name="follow" type="revolute"><parent link="slider"/><child link="follower"/>
<mimic joint="drive" multiplier="-1" offset=".1"/></joint></robot>""")
    return prepare_robot_model(source, tmp_path / "derived")


def test_structure_and_source_are_preserved(model):
    assert [j["type"] for j in model["joints"]] == ["prismatic", "revolute"]
    assert model["joints"][0]["limit"]["effort"] == "+infinity"
    assert model["joints"][1]["mimic"]["multiplier"] == -1
    assert len(model["links"][1]["collisions"]) == 2
    assert model["collision_preparation"] is None
    verify_model_files(model)
    assert json.loads(json.dumps(model, allow_nan=False)) == model


@pytest.mark.parametrize("field", ["source", "urdf"])
def test_file_mutation_rejected(model, field):
    path = Path(model["source"]["path"] if field == "source" else model["urdf"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        verify_model_files(model)


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda s: s.replace('joint="drive"', 'joint="follow"'), "mimic"),
        (lambda s: s.replace('type="prismatic"', 'type="floating"'), "unsupported"),
        (lambda s: s.replace('size=".1 .2 .3"', 'size="0 .2 .3"'), "numeric"),
        (lambda s: s.replace('xyz="1 0 0"', 'xyz="0 0 0"'), "zero"),
        (lambda s: s.replace('child link="follower"', 'child link="slider"'), "parents"),
        (lambda s: s.replace('<link name="root"/>', '<link name="root"/><link name="root"/>'), "duplicate"),
    ],
)
def test_bad_structure_fails_before_publication(model, tmp_path, change, match):
    path = Path(model["source"]["path"])
    path.write_text(change(path.read_text()))
    with pytest.raises(ValueError, match=match):
        prepare_robot_model(path, tmp_path / "rejected")
    assert not (tmp_path / "rejected/model.json").exists()


def test_package_resolution_and_dependency_hash(tmp_path):
    pytest.importorskip("trimesh")
    package = tmp_path / "pkg"
    package.mkdir()
    mesh = package / "mesh.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    source = tmp_path / "source.urdf"
    source.write_text(
        '<robot name="r"><link name="root"><collision><geometry><mesh filename="package://p/mesh.obj" scale="2 3 4"/></geometry></collision></link></robot>'
    )
    with pytest.raises(ValueError, match="unresolved package"):
        prepare_robot_model(source, tmp_path / "derived")
    model = prepare_robot_model(source, tmp_path / "derived", packages={"p": package})
    assert model["links"][0]["collisions"][0]["scale"] == [2, 3, 4]
    mesh.write_text("changed")
    with pytest.raises(ValueError, match="resource changed"):
        verify_model_files(model)


def valid_morph(*, decimate: bool = False, convexify: bool = True, fixed: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        fixed=fixed,
        align=False,
        merge_fixed_links=False,
        collision=True,
        convexify=convexify,
        decimate=decimate,
        decimate_face_num=500,
        decimate_aggressiveness=2,
        watertighten=5,
        decompose_robot_error_threshold=float("inf"),
        coacd_options=None,
        model_copy=Mock(return_value="copy"),
    )


def built_robot(model, *, morph=None):
    # ``trimesh`` is an optional simulation extra; keep the whole helper (and
    # every test that builds a robot through it) skipped when it is absent.
    trimesh = pytest.importorskip("trimesh")

    geoms = []
    for idx, collision in enumerate(model["links"][1]["collisions"]):
        shape = trimesh.creation.box(extents=collision["size"])
        origin = collision["origin"]
        q = Rotation.from_euler("xyz", origin["rpy"]).as_quat(scalar_first=True)
        geoms.append(
            SimpleNamespace(
                idx=idx,
                type="BOX",
                is_convex=True,
                contype=1,
                conaffinity=1,
                init_verts=shape.vertices,
                init_faces=shape.faces,
                init_pos=np.asarray(origin["xyz"]),
                init_quat=q,
                n_verts=len(shape.vertices),
                n_faces=len(shape.faces),
                metadata={},
                get_verts=lambda v=shape.vertices: v[None],
            )
        )
    return SimpleNamespace(
        is_built=True,
        morph=valid_morph() if morph is None else morph,
        solver=SimpleNamespace(
            n_envs=1,
            _enable_collision=True,
            _enable_self_collision=True,
            _enable_adjacent_collision=False,
            _enable_neutral_collision=False,
            collider=SimpleNamespace(_valid_collision_pairs=np.array([[0, 1]])),
        ),
        links=[
            SimpleNamespace(name=link["name"], idx=i, aligned=False, geoms=geoms if i == 1 else [])
            for i, link in enumerate(model["links"])
        ],
    )


@pytest.mark.parametrize("defect", [None, "translation", "scale", "rotation", "mask", "readback", "source"])
def test_loaded_admission_persists_evidence_and_rejects_defects(model, tmp_path, defect):
    pytest.importorskip("trimesh")
    robot = built_robot(model)
    shape = robot.links[1].geoms[0]
    if defect == "translation":
        shape.init_pos += [0.01, 0, 0]
    if defect == "scale":
        shape.init_verts = shape.init_verts * 1.1
    if defect == "rotation":
        shape.init_quat = np.array([1.0, 0, 0, 0])
    if defect == "mask":
        shape.contype = shape.conaffinity = 0
    if defect == "readback":
        shape.get_verts = Mock(side_effect=RuntimeError("readback"))
    if defect == "source":
        Path(model["urdf"]).write_text("changed")
    report = tmp_path / "audit.json"
    if defect:
        with pytest.raises(ValueError, match="admission failed"):
            audit_loaded_model(robot, model, report)
        assert json.loads(report.read_text())["status"] == "error"
    else:
        robot.links[1].geoms.reverse()  # importer ordering is irrelevant
        assert audit_loaded_model(robot, model, report)["status"] == "pass"


def test_loaded_admission_accepts_entity_build_flag(model, tmp_path):
    pytest.importorskip("trimesh")
    robot = built_robot(model)
    del robot.is_built
    robot._is_built = True
    assert audit_loaded_model(robot, model, tmp_path / "audit.json")["status"] == "pass"


@pytest.mark.parametrize("flags", [{}, {"_is_built": False}, {"_is_built": 1}, {"is_built": False, "_is_built": True}])
def test_loaded_admission_requires_confirmed_build(model, tmp_path, flags):
    robot = built_robot(model)
    del robot.is_built
    vars(robot).update(flags)
    with pytest.raises(ValueError, match="admission failed"):
        audit_loaded_model(robot, model, tmp_path / "audit.json")


def test_failed_admission_precedes_all_motor_writes(model, tmp_path):
    robot = Moz1Base.__new__(Moz1Base)
    robot.entity, robot.model_manifest, robot.path = Mock(), model, Path(model["urdf"])
    robot.entity.is_built = False
    robot.upper_body = Mock()
    with pytest.raises(ValueError, match="admission failed"):
        robot.build()
    robot.entity.set_dofs_kp.assert_not_called()
    robot.entity.set_dofs_position.assert_not_called()
    robot.upper_body.build.assert_not_called()


def test_processed_reordering_cannot_borrow_a_sphere_tolerance(model, monkeypatch):
    from jiuwensymbiosis.simulators.backends.genesis import collision_audit

    robot = built_robot(model)
    # Importer order differs from authored order. The first processed geometry
    # is a box; it must not inherit the authored sphere's radius tolerance.
    model["links"][1]["collisions"][0] = {
        "type": "sphere",
        "radius": 1.0,
        "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]},
    }

    def reprocess(robot, directions):
        values = []
        for geom in robot.links[1].geoms:
            rotation = Rotation.from_quat(geom.init_quat, scalar_first=True)
            vertices = rotation.apply(geom.init_verts) + geom.init_pos
            values.append(np.max(vertices @ directions.T, axis=0))
        values[1] -= directions @ np.array([0.001, 0, 0])
        return {"slider": values[::-1]}

    monkeypatch.setattr(collision_audit, "_processed_expectations", reprocess)
    result = collision_audit._spatial_comparison(robot, model, {"decimate": True})
    box = next(row for row in result if row["geom_idx"] == 1)
    assert box["status"] == "error"
    assert box["tolerance_m"] == 1e-5
    assert "processed_index" in box and "collision_index" not in box


def test_empty_model_is_not_physical_admission(tmp_path):
    source = tmp_path / "empty.urdf"
    source.write_text('<robot name="empty"><link name="root"/></robot>')
    model = prepare_robot_model(source, tmp_path / "derived")
    robot = SimpleNamespace(
        is_built=True,
        morph=valid_morph(),
        solver=SimpleNamespace(
            n_envs=1,
            _enable_collision=True,
            _enable_self_collision=False,
            _enable_adjacent_collision=False,
            _enable_neutral_collision=False,
            collider=SimpleNamespace(_valid_collision_pairs=np.zeros((0, 2), dtype=int)),
        ),
        links=[SimpleNamespace(name="root", idx=0, aligned=False, geoms=[])],
    )
    destination = tmp_path / "audit.json"
    with pytest.raises(ValueError):
        audit_loaded_model(robot, model, destination)
    report = json.loads(destination.read_text())
    assert report["status"] == "error"
    assert any(row["check"] == "no_collision_geometry" for row in report["errors"])


def test_processed_expectations_reparse_and_transform(monkeypatch):
    import sys

    trimesh = pytest.importorskip("trimesh")

    from jiuwensymbiosis.simulators.backends.genesis.collision_audit import _processed_expectations

    mesh = trimesh.creation.box(extents=[0.2, 0.4, 0.6])
    rotation = Rotation.from_euler("z", 0.4)
    collision = {
        "contype": 1,
        "conaffinity": 0,
        "mesh": SimpleNamespace(verts=mesh.vertices),
        "pos": [0.1, 0.2, 0.3],
        "quat": rotation.as_quat(scalar_first=True),
    }
    visual = {"contype": 0, "conaffinity": 0}
    parse = Mock(return_value=([{"name": "root"}], [], [[visual, collision]], None))
    process = Mock(return_value=[collision])
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(surfaces=SimpleNamespace(Default=lambda: "surface")))
    monkeypatch.setitem(
        sys.modules,
        "genesis.utils",
        SimpleNamespace(
            mesh=SimpleNamespace(postprocess_collision_geoms=process), mjcf=SimpleNamespace(parse_xml=parse)
        ),
    )
    morph = SimpleNamespace(
        convexify=True,
        watertighten=5,
        decompose_robot_error_threshold=float("inf"),
        decimate=True,
        decimate_face_num=100,
        decimate_aggressiveness=2,
        coacd_options=None,
        model_copy=Mock(return_value="copy"),
    )
    result = _processed_expectations(SimpleNamespace(morph=morph), np.eye(3))
    expected = (rotation.apply(mesh.vertices) + [0.1, 0.2, 0.3]).max(axis=0)
    assert result["root"][0] == pytest.approx(expected)
    morph.model_copy.assert_called_once_with(update={"visualization": False})
    parse.assert_called_once_with("copy", "surface")
    assert process.call_args.args == ([collision], True, 100, 2, True, float("inf"), None, 5)


def test_cli_destroys_scene_and_genesis_after_build_failure(model, monkeypatch, tmp_path):
    import sys

    from jiuwensymbiosis.simulators.backends.genesis.robot_model import main

    scene = Mock()
    scene.build.side_effect = RuntimeError("build failure")
    gs = SimpleNamespace(
        init=Mock(),
        destroy=Mock(),
        cpu="cpu",
        Scene=Mock(return_value=scene),
        options=SimpleNamespace(RigidOptions=Mock()),
        morphs=SimpleNamespace(URDF=Mock()),
    )
    monkeypatch.setitem(sys.modules, "genesis", gs)
    monkeypatch.setattr(
        sys, "argv", ["audit", model["source"]["path"], "--output", str(tmp_path / "cli"), "--load-audit"]
    )
    with pytest.raises(RuntimeError, match="build failure"):
        main()
    scene.destroy.assert_called_once()
    gs.destroy.assert_called_once()


def test_unavailable_readback_retains_cause_and_refuses_admission(model):
    robot = built_robot(model)
    del robot.solver.collider
    destination = Path(model["urdf"]).parent / "unavailable.json"
    with pytest.raises(ValueError) as failure:
        audit_loaded_model(robot, model, destination)
    assert isinstance(failure.value.__cause__, AttributeError)
    report = json.loads(destination.read_text())
    assert report["status"] == "unverifiable"
    assert report["unverifiable"]


def test_aligned_frames_are_rejected_with_actionable_error(model):
    robot = built_robot(model)
    robot.links[0].aligned = True
    with pytest.raises(ValueError) as failure:
        audit_loaded_model(robot, model, Path(model["urdf"]).parent / "aligned.json")
    assert "align=False" in str(failure.value.__cause__)


@pytest.mark.parametrize(
    "mutate,expected_cause,expected_fragment",
    [
        (lambda r: delattr(r, "morph"), AttributeError, "morph"),
        (lambda r: setattr(r, "morph", None), TypeError, "morph"),
        (lambda r: delattr(r.morph, "decimate"), AttributeError, "decimate"),
        (lambda r: setattr(r.morph, "decimate", None), TypeError, "decimate"),
        (lambda r: setattr(r.morph, "decimate", 0), TypeError, "decimate"),
        (lambda r: delattr(r.morph, "convexify"), AttributeError, "convexify"),
        (lambda r: setattr(r.morph, "convexify", None), TypeError, "convexify"),
        (lambda r: setattr(r.morph, "convexify", 1), TypeError, "convexify"),
        (
            lambda r: delattr(r.morph, "decompose_robot_error_threshold"),
            AttributeError,
            "decompose_robot_error_threshold",
        ),
        (
            lambda r: setattr(r.morph, "decompose_robot_error_threshold", None),
            TypeError,
            "decompose_robot_error_threshold",
        ),
        (lambda r: delattr(r.links[0], "aligned"), AttributeError, "aligned"),
        (lambda r: setattr(r.links[0], "aligned", None), TypeError, "aligned"),
        (lambda r: setattr(r.solver, "_enable_collision", None), TypeError, "_enable_collision"),
    ],
)
def test_missing_or_invalid_branch_required_fields_fail_closed(
    model, tmp_path, mutate, expected_cause, expected_fragment
):
    robot = built_robot(model)
    mutate(robot)
    destination = tmp_path / "audit_branch_fail_closed.json"
    with pytest.raises(ValueError, match="admission failed") as failure:
        audit_loaded_model(robot, model, destination)
    assert isinstance(failure.value.__cause__, expected_cause)
    report = json.loads(destination.read_text())
    assert report["status"] == "unverifiable"
    assert any(expected_fragment in item for item in report["unverifiable"])


def test_decimate_off_accepts_nullable_report_metadata_without_fabricating_defaults(model, tmp_path):
    robot = built_robot(
        model,
        morph=SimpleNamespace(decimate=False, convexify=True, decompose_robot_error_threshold=float("inf")),
    )
    destination = tmp_path / "audit_minimal_decimate_off.json"
    report = audit_loaded_model(robot, model, destination)
    assert report["status"] == "pass"
    assert report["mesh_processing"] == {
        "convexify": True,
        "decimate": False,
        "decimate_face_num": None,
        "decimate_aggressiveness": None,
    }
    assert report["import_options"] == {
        "fixed": None,
        "align": None,
        "merge_fixed_links": None,
        "watertighten": None,
        "decompose_robot_error_threshold": "inf",
    }


@pytest.mark.parametrize(
    "field,expected_fragment",
    [
        ("align", "align=False"),
        ("merge_fixed_links", "merge_fixed_links=False"),
    ],
)
def test_explicit_align_or_merge_fixed_links_true_is_rejected(model, tmp_path, field, expected_fragment):
    morph = valid_morph(decimate=False)
    setattr(morph, field, True)
    robot = built_robot(model, morph=morph)
    destination = tmp_path / f"reject_{field}.json"
    with pytest.raises(ValueError, match="admission failed") as failure:
        audit_loaded_model(robot, model, destination)
    assert isinstance(failure.value.__cause__, ValueError)
    assert expected_fragment in str(failure.value.__cause__)
    assert json.loads(destination.read_text())["status"] == "error"


def test_nonconvex_and_implicit_decomposition_contracts_enforced_when_decimate_off(model, tmp_path):
    missing_wt = built_robot(model, morph=SimpleNamespace(decimate=False, convexify=False))
    with pytest.raises(ValueError, match="admission failed") as failure:
        audit_loaded_model(missing_wt, model, tmp_path / "missing_wt.json")
    assert isinstance(failure.value.__cause__, AttributeError)
    assert json.loads((tmp_path / "missing_wt.json").read_text())["status"] == "unverifiable"

    wrapped = built_robot(model, morph=SimpleNamespace(decimate=False, convexify=False, watertighten=5))
    with pytest.raises(ValueError, match="admission failed") as failure:
        audit_loaded_model(wrapped, model, tmp_path / "wrapped.json")
    assert isinstance(failure.value.__cause__, ValueError)
    assert json.loads((tmp_path / "wrapped.json").read_text())["status"] == "error"

    explicit_nonconvex = built_robot(model, morph=SimpleNamespace(decimate=False, convexify=False, watertighten=None))
    assert audit_loaded_model(explicit_nonconvex, model, tmp_path / "explicit_nonconvex.json")["status"] == "pass"

    implicit_decompose = built_robot(
        model, morph=SimpleNamespace(decimate=False, convexify=True, decompose_robot_error_threshold=0.15)
    )
    with pytest.raises(ValueError, match="admission failed") as failure:
        audit_loaded_model(implicit_decompose, model, tmp_path / "implicit_decompose.json")
    assert isinstance(failure.value.__cause__, ValueError)
    assert json.loads((tmp_path / "implicit_decompose.json").read_text())["status"] == "error"


def test_decimate_on_passes_with_complete_morph_contract(model, monkeypatch, tmp_path):
    import sys

    robot = built_robot(model, morph=valid_morph(decimate=True))
    slider_collisions = [
        {
            "contype": geom.contype,
            "conaffinity": geom.conaffinity,
            "mesh": SimpleNamespace(verts=geom.init_verts),
            "pos": geom.init_pos,
            "quat": geom.init_quat,
        }
        for geom in robot.links[1].geoms
    ]
    parse_links = [{"name": link["name"]} for link in model["links"]]
    parse_geoms = [[] if i != 1 else slider_collisions for i in range(len(model["links"]))]
    monkeypatch.setitem(
        sys.modules,
        "genesis",
        SimpleNamespace(__version__="1.4.6", surfaces=SimpleNamespace(Default=lambda: "surface")),
    )
    monkeypatch.setitem(
        sys.modules,
        "genesis.utils",
        SimpleNamespace(
            mesh=SimpleNamespace(postprocess_collision_geoms=lambda cols, *args: list(cols)),
            mjcf=SimpleNamespace(parse_xml=lambda morph, surface: (parse_links, [], parse_geoms, None)),
        ),
    )
    destination = tmp_path / "audit_decimate_on.json"
    report = audit_loaded_model(robot, model, destination)
    assert report["status"] == "pass"
    assert report["mesh_processing"] == {
        "convexify": True,
        "decimate": True,
        "decimate_face_num": 500,
        "decimate_aggressiveness": 2,
    }
    assert all("processed_index" in row and row["status"] == "pass" for row in report["spatial"])
    assert report["pair_filter"]["source"] == "Genesis 1.4.6 Collider._valid_collision_pairs"


@pytest.mark.parametrize(
    "mutate,expected_status,expected_cause",
    [
        (lambda m: delattr(m, "decimate_face_num"), "unverifiable", AttributeError),
        (lambda m: setattr(m, "decimate_face_num", None), "unverifiable", TypeError),
        (lambda m: setattr(m, "decimate_face_num", True), "unverifiable", TypeError),
        (lambda m: setattr(m, "decimate_face_num", 0), "error", ValueError),
        (lambda m: delattr(m, "decimate_aggressiveness"), "unverifiable", AttributeError),
        (lambda m: setattr(m, "decimate_aggressiveness", None), "unverifiable", TypeError),
        (lambda m: setattr(m, "decimate_aggressiveness", -1), "error", ValueError),
        (lambda m: delattr(m, "watertighten"), "unverifiable", AttributeError),
        (lambda m: setattr(m, "watertighten", "5"), "unverifiable", TypeError),
        (lambda m: delattr(m, "decompose_robot_error_threshold"), "unverifiable", AttributeError),
        (lambda m: setattr(m, "decompose_robot_error_threshold", None), "unverifiable", TypeError),
        (lambda m: setattr(m, "decompose_robot_error_threshold", 0.15), "error", ValueError),
        (lambda m: setattr(m, "decompose_robot_error_threshold", float("nan")), "error", ValueError),
        (lambda m: delattr(m, "coacd_options"), "unverifiable", AttributeError),
        (lambda m: delattr(m, "model_copy"), "unverifiable", AttributeError),
        (lambda m: setattr(m, "model_copy", None), "unverifiable", TypeError),
    ],
)
def test_decimate_on_rejects_missing_or_invalid_decimate_fields(
    model, tmp_path, mutate, expected_status, expected_cause
):
    morph = valid_morph(decimate=True)
    mutate(morph)
    robot = built_robot(model, morph=morph)
    destination = tmp_path / "audit_decimate_invalid.json"
    with pytest.raises(ValueError, match="admission failed") as failure:
        audit_loaded_model(robot, model, destination)
    assert isinstance(failure.value.__cause__, expected_cause)
    assert json.loads(destination.read_text())["status"] == expected_status


def test_solver_collision_disabled_is_rejected(model, tmp_path):
    robot = built_robot(model)
    robot.solver._enable_collision = False
    destination = tmp_path / "collision_disabled.json"
    with pytest.raises(ValueError, match="admission failed"):
        audit_loaded_model(robot, model, destination)
    report = json.loads(destination.read_text())
    assert report["status"] == "error"
    assert any(row["check"] == "collision_disabled" for row in report["errors"])


def _enable_decimate_without_face_num(robot) -> None:
    robot.morph.decimate = True
    del robot.morph.decimate_face_num


@pytest.mark.parametrize(
    "mutate,expected_status",
    [
        (lambda r: delattr(r, "morph"), "unverifiable"),
        (lambda r: setattr(r, "morph", None), "unverifiable"),
        (lambda r: delattr(r.morph, "decimate"), "unverifiable"),
        (lambda r: delattr(r.morph, "decompose_robot_error_threshold"), "unverifiable"),
        (_enable_decimate_without_face_num, "unverifiable"),
        (lambda r: setattr(r.solver, "_enable_collision", False), "error"),
    ],
)
def test_controller_init_count_is_zero_when_admission_rejects_missing_morph_or_solver_fault(
    model, mutate, expected_status
):
    entity = built_robot(model)
    mutate(entity)
    entity.get_joint = Mock()
    entity.set_dofs_kp = Mock()
    entity.set_dofs_kv = Mock()
    entity.set_dofs_force_range = Mock()
    entity.set_dofs_position = Mock()
    entity.control_dofs_position = Mock()

    controller = Moz1Base.__new__(Moz1Base)
    controller.entity = entity
    controller.model_manifest = model
    controller.path = Path(model["urdf"])
    controller.upper_body = Mock()

    with pytest.raises(ValueError, match="admission failed"):
        controller.build()

    report = json.loads((controller.path.parent / "loaded-model.json").read_text())
    assert report["status"] == expected_status
    assert entity.get_joint.call_count == 0
    assert entity.set_dofs_kp.call_count == 0
    assert entity.set_dofs_kv.call_count == 0
    assert entity.set_dofs_force_range.call_count == 0
    assert entity.set_dofs_position.call_count == 0
    assert entity.control_dofs_position.call_count == 0
    assert controller.upper_body.build.call_count == 0


@pytest.mark.parametrize(
    "loaded_version,dist_version,expected_source",
    [
        ("1.4.6", "1.4.4", "Genesis 1.4.6 Collider._valid_collision_pairs"),
        ("1.4.4", "1.4.6", "Genesis 1.4.4 Collider._valid_collision_pairs"),
        (None, "1.4.6", "Genesis 1.4.6 Collider._valid_collision_pairs"),
        (None, None, "Genesis unknown Collider._valid_collision_pairs"),
    ],
)
def test_pair_filter_source_uses_actual_loaded_genesis_version(
    model, monkeypatch, tmp_path, loaded_version, dist_version, expected_source
):
    import sys

    from jiuwensymbiosis.simulators.backends.genesis import robot_model as model_module

    if loaded_version is None:
        monkeypatch.delitem(sys.modules, "genesis", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(__version__=loaded_version))
    monkeypatch.setattr(model_module, "tool_versions", lambda: {"genesis-world": dist_version})

    robot = built_robot(model)
    report = audit_loaded_model(robot, model, tmp_path / "version_audit.json")
    assert report["status"] == "pass"
    assert report["pair_filter"]["source"] == expected_source


_OMIT_MORPH = object()


def _build_minimal_audit_robot(tmp_path: Path, *, morph: object) -> tuple[SimpleNamespace, dict]:
    trimesh = pytest.importorskip("trimesh")

    source = tmp_path / "source.urdf"
    source.write_text(
        '<robot name="audit_bot">'
        '<link name="root"/>'
        '<link name="body"><collision><origin xyz="0 0 0.2" rpy="0 0 0"/>'
        '<geometry><box size="0.2 0.2 0.2"/></geometry></collision></link>'
        '<joint name="j1" type="fixed"><parent link="root"/><child link="body"/></joint>'
        "</robot>",
        encoding="utf-8",
    )
    manifest = prepare_robot_model(source, tmp_path / "derived")
    collision = manifest["links"][1]["collisions"][0]
    box = trimesh.creation.box(extents=collision["size"])
    origin = collision["origin"]
    quat = Rotation.from_euler("xyz", origin["rpy"]).as_quat(scalar_first=True)
    geom = SimpleNamespace(
        idx=0,
        type="BOX",
        is_convex=True,
        contype=1,
        conaffinity=1,
        init_verts=box.vertices,
        init_faces=box.faces,
        init_pos=np.asarray(origin["xyz"]),
        init_quat=quat,
        n_verts=len(box.vertices),
        n_faces=len(box.faces),
        metadata={},
        get_verts=lambda v=box.vertices: v[None],
    )
    attrs: dict[str, object] = {
        "is_built": True,
        "solver": SimpleNamespace(
            n_envs=1,
            _enable_collision=True,
            _enable_self_collision=True,
            _enable_adjacent_collision=False,
            _enable_neutral_collision=False,
            collider=SimpleNamespace(_valid_collision_pairs=np.array([[0, 1]])),
        ),
        "links": [
            SimpleNamespace(name=link["name"], idx=i, aligned=False, geoms=[geom] if i == 1 else [])
            for i, link in enumerate(manifest["links"])
        ],
    }
    if morph is not _OMIT_MORPH:
        attrs["morph"] = morph
    return SimpleNamespace(**attrs), manifest


def test_collision_audit_fails_closed_when_morph_is_missing(tmp_path: Path) -> None:
    robot, manifest = _build_minimal_audit_robot(tmp_path, morph=_OMIT_MORPH)
    report_path = tmp_path / "audit_missing_morph.json"
    with pytest.raises(ValueError, match="admission failed"):
        audit_loaded_model(robot, manifest, report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "unverifiable"
    assert any("morph" in entry for entry in report["unverifiable"])


def test_collision_audit_fails_closed_when_decimate_attribute_is_missing(tmp_path: Path) -> None:
    robot, manifest = _build_minimal_audit_robot(tmp_path, morph=SimpleNamespace(convexify=True))
    report_path = tmp_path / "audit_missing_decimate.json"
    with pytest.raises(ValueError, match="admission failed"):
        audit_loaded_model(robot, manifest, report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "unverifiable"
    assert any("decimate" in entry for entry in report["unverifiable"])


@pytest.mark.parametrize("script", ["robot_model.py", "robot_materials.py"])
def test_direct_robot_cli_starts_without_core_imports(tmp_path, script):
    import subprocess
    import sys

    entry = Path(__file__).resolve().parents[4] / "jiuwensymbiosis/simulators/backends/genesis" / script
    result = subprocess.run(
        [sys.executable, "-I", str(entry), "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout


def test_loaded_admission_reads_tensor_pairs_via_cpu(model, tmp_path):
    pytest.importorskip("trimesh")
    robot = built_robot(model)
    tensor = Mock()
    tensor.to_numpy.side_effect = TypeError("tensor must be detached")
    tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array([[0, 1]])
    robot.solver.collider._valid_collision_pairs = tensor
    assert audit_loaded_model(robot, model, tmp_path / "audit.json")["status"] == "pass"
    tensor.detach.assert_called_once()
    tensor.to_numpy.assert_not_called()
