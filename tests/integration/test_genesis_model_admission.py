"""Opt-in checks against the real Genesis collider, with no vendor assets."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("JIUWEN_GENESIS_INTEGRATION") != "1", reason="Opt-in Genesis admission"),
]


def _model(branched: bool) -> str:
    links = ["base", "carriage", "tip"]
    geometry = '<geometry><box size="0.1 0.1 0.1"/></geometry>'
    body = "".join(
        f'<link name="{name}"><visual>{geometry}</visual><collision>{geometry}</collision></link>' for name in links
    )
    for i, child in enumerate(links[1:]):
        parent = links[0] if branched else links[i]
        kind = "prismatic" if branched else "revolute"
        offset = "-0.2" if branched and i else "0.2"
        body += (
            f'<joint type="{kind}" name="axis_{i}"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{offset} 0 0"/><axis xyz="0 1 0"/>'
            '<limit lower="-0.05" upper="0.05" effort="5" velocity="0.2"/></joint>'
        )
    return f'<robot name="fixture">{body}</robot>'


@pytest.mark.parametrize("branched", [False, True], ids=["serial-revolute", "branched-prismatic"])
def test_live_collision_tables(tmp_path: Path, branched: bool):
    import genesis as gs

    from jiuwensymbiosis.simulators.backends.genesis.collision_audit import audit_loaded_model
    from jiuwensymbiosis.simulators.backends.genesis.robot_model import admission_morph_options, prepare_robot_model
    from jiuwensymbiosis.simulators.backends.genesis.self_collision_audit import (
        SelfCollisionPolicy,
        audit_genesis_self_collision_pairs,
        classify_genesis_contacts,
    )

    source = tmp_path / "fixture.urdf"
    source.write_text(_model(branched))
    manifest = prepare_robot_model(source, tmp_path / "prepared")
    policy = SelfCollisionPolicy.from_dict(
        {
            "schema_version": 1,
            "name": "live",
            "support_link_patterns": ["base", "carriage", "tip"],
            "required_active_pairs": [["carriage" if branched else "base", "tip"]],
        }
    )
    gs.init(backend=gs.cpu, logging_level="warning")
    scene = None
    try:
        scene = gs.Scene(show_viewer=False, rigid_options=gs.options.RigidOptions(enable_self_collision=True))
        ground = scene.add_entity(gs.morphs.Plane())
        robot = scene.add_entity(
            gs.morphs.URDF(
                file=manifest["urdf"], pos=(0, 0, 0.2), **admission_morph_options(fixed=False, decimate=False)
            )
        )
        scene.build(n_envs=1)
        assert audit_loaded_model(robot, manifest, tmp_path / "loaded.json")["status"] == "pass"
        roles = {geom.idx: ("ground", "floor") for link in ground.links for geom in link.geoms}
        assert roles
        report = audit_genesis_self_collision_pairs(robot, source, policy, env_geom_roles=roles)
        (tmp_path / "pairs.json").write_text(json.dumps(report, indent=2))
        assert report["ok"], report["failures"]
        for _ in range(80):
            scene.step()
        contacts = classify_genesis_contacts(robot, policy, env_geom_roles=roles)
        (tmp_path / "contacts.json").write_text(json.dumps(contacts, indent=2))
        assert contacts["clean"] and contacts["legal_support_contacts"]
    finally:
        try:
            if scene is not None:
                scene.destroy()
        finally:
            gs.destroy()
