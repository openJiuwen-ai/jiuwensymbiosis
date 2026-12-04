"""Load portable planning semantics and explicitly referenced sphere assets."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def _referenced_file(base: Path, name: str) -> Path:
    try:
        return (base.parent / name).resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"invalid planning profile reference {name!r} in {base}") from exc


def load_profile(path: Path) -> dict:
    import yaml

    path = Path(path).resolve(strict=True)
    profile = yaml.safe_load(path.read_text())
    if not isinstance(profile, dict) or profile.get("schema_version") != 1:
        raise ValueError("unsupported planning profile schema")
    base = path
    if "arm_profile" in profile:
        allowed = {
            "arm_profile",
            "schema_version",
            "robot_collision_policy",
            "collision_model_sha256",
            "collision_source_sha256",
        }
        if set(profile) - allowed:
            raise ValueError("unexpected fields in model profile")
        base = _referenced_file(path, profile.pop("arm_profile"))
        model = yaml.safe_load(base.read_text())
        if not isinstance(model, dict) or model.get("schema_version") != 1 or "arm_profile" in model:
            raise ValueError("expected a standalone base arm profile")
        if "robot_collision_policy" in profile:
            policy_file = _referenced_file(path, profile["robot_collision_policy"])
            profile["robot_collision_policy"] = yaml.safe_load(policy_file.read_text())
        profile = model | profile
    defaults = profile.pop("default_limits", {})
    names = {name for group in profile["groups"].values() for name in group["joints"]}
    overrides = profile.get("limits", {})
    if set(overrides) - names:
        raise ValueError("limits for joints outside configured groups")
    profile["limits"] = {name: defaults | overrides.get(name, {}) for name in sorted(names)}
    reference = profile.pop("collision_source", None)
    expected_source_hash = profile.pop("collision_source_sha256", None)
    if expected_source_hash is not None and not reference:
        raise ValueError("collision source SHA-256 requires a collision source")
    if reference:
        source = (base.parent / os.path.expandvars(reference["path"])).resolve(strict=True)
        raw = source.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected_source_hash is not None and digest != expected_source_hash:
            raise ValueError("collision source SHA-256 mismatch")
        data = yaml.safe_load(raw)
        if reference["format"] == "xrdf":
            spheres = data["geometry"][data["world_collision"]["geometry"]]["spheres"]
            ignore = data["self_collision"]["ignore"]
        elif reference["format"] == "curobo":
            kin = data["robot_cfg"]["kinematics"]
            spheres, ignore = kin["collision_spheres"], kin["self_collision_ignore"]
        else:
            raise ValueError("unsupported collision source format")
        excluded = set(reference.get("exclude_links", []))
        if excluded - set(spheres):
            raise ValueError("unknown excluded sphere links")
        profile["collision_spheres"] = {k: v for k, v in spheres.items() if k not in excluded}
        profile["self_collision_ignore"] = {
            k: [v for v in values if v in profile["collision_spheres"]]
            for k, values in ignore.items()
            if k in profile["collision_spheres"]
        }
        profile["collision_provenance"] = {
            "path": str(source),
            "sha256": digest,
            "ignore_rationale": reference["ignore_rationale"],
        }
    return profile
