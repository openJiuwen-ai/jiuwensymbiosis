"""Self-collision and contact attribution for loaded Genesis models.

All body-specific required active pairs, exclusion rationales, and support links come
from a caller-supplied YAML/JSON policy manifest.
"""

from __future__ import annotations

import fnmatch
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .collision_audit import read_solver_flags, read_valid_collision_pairs


def _canonical_pair(a: str, b: str) -> tuple[str, str]:
    if not a or not b or a == b:
        raise ValueError(f"invalid link pair: ({a!r}, {b!r})")
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class ExclusionRule:
    """One documented self-collision exclusion rule (exact pair or glob pattern pair)."""

    category: str
    pattern_a: str
    pattern_b: str
    rationale: str
    applies_to: tuple[str, ...] = ("genesis", "curobo")

    def matches(self, link_a: str, link_b: str, *, backend: str) -> bool:
        if backend not in self.applies_to:
            return False
        return (fnmatch.fnmatchcase(link_a, self.pattern_a) and fnmatch.fnmatchcase(link_b, self.pattern_b)) or (
            fnmatch.fnmatchcase(link_a, self.pattern_b) and fnmatch.fnmatchcase(link_b, self.pattern_a)
        )


def _policy_list(data: Mapping[str, Any], field: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = data.get(field, default)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a list")
    return tuple(str(item) for item in value)


@dataclass(frozen=True)
class SelfCollisionPolicy:
    """Body-specific self-collision and contact-attribution policy loaded from config."""

    schema_version: int
    name: str
    required_active_pairs: tuple[tuple[str, str], ...]
    required_active_pairs_genesis_only: tuple[tuple[str, str], ...]
    support_link_patterns: tuple[str, ...]
    allowed_support_env_roles: tuple[str, ...]
    exclusions: tuple[ExclusionRule, ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SelfCollisionPolicy:
        if not isinstance(data, Mapping):
            raise ValueError("self-collision policy must be a mapping")
        schema = data.get("schema_version")
        if schema != 1:
            raise ValueError(f"unsupported self-collision policy schema_version: {schema!r}")
        name = str(data.get("name") or "").strip()
        if not name:
            raise ValueError("self-collision policy requires a non-empty name")
        req_both = tuple(_canonical_pair(str(a), str(b)) for a, b in (data.get("required_active_pairs") or ()))
        req_gs = tuple(
            _canonical_pair(str(a), str(b)) for a, b in (data.get("required_active_pairs_genesis_only") or ())
        )
        support_patterns = tuple(str(p) for p in (data.get("support_link_patterns") or ()) if str(p).strip())
        allowed_roles = _policy_list(data, "allowed_support_env_roles", ("floor",))
        rules: list[ExclusionRule] = []
        for entry in data.get("documented_exclusions") or ():
            if not isinstance(entry, Mapping):
                raise ValueError("each documented_exclusions entry must be a mapping")
            category = str(entry.get("category") or "").strip()
            rationale = str(entry.get("rationale") or "").strip()
            applies = _policy_list(entry, "applies_to", ("genesis", "curobo"))
            if not category or not rationale or not applies:
                raise ValueError(f"exclusion entry requires category, rationale, and applies_to: {entry!r}")
            raw_pairs = entry.get("pairs") or ()
            if not raw_pairs:
                raise ValueError(f"exclusion entry {category!r} must list at least one pair")
            for pair in raw_pairs:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"invalid exclusion pair in {category!r}: {pair!r}")
                rules.append(
                    ExclusionRule(
                        category=category,
                        pattern_a=str(pair[0]),
                        pattern_b=str(pair[1]),
                        rationale=rationale,
                        applies_to=applies,
                    )
                )
        return cls(
            schema_version=1,
            name=name,
            required_active_pairs=req_both,
            required_active_pairs_genesis_only=req_gs,
            support_link_patterns=support_patterns,
            allowed_support_env_roles=allowed_roles,
            exclusions=tuple(rules),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> SelfCollisionPolicy:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def is_support_link(self, link_name: str) -> bool:
        return any(fnmatch.fnmatchcase(link_name, pat) for pat in self.support_link_patterns)

    def match_exclusion(self, link_a: str, link_b: str, *, backend: str) -> ExclusionRule | None:
        for rule in self.exclusions:
            if rule.matches(link_a, link_b, backend=backend):
                return rule
        return None


def urdf_adjacent_link_pairs(urdf_path: Path) -> frozenset[tuple[str, str]]:
    """Extract all direct parent-child link pairs from a URDF tree."""
    root = ET.parse(urdf_path).getroot()
    pairs: set[tuple[str, str]] = set()
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is not None and child is not None:
            pa = parent.get("link")
            ch = child.get("link")
            if pa and ch and pa != ch:
                pairs.add(_canonical_pair(pa, ch))
    return frozenset(pairs)


def audit_genesis_self_collision_pairs(
    robot_entity: Any,
    urdf_path: Path,
    policy: SelfCollisionPolicy,
    *,
    valid_pairs_override: np.ndarray | None = None,
    env_geom_roles: Mapping[int, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Audit live Genesis self-collision and environment collision pair eligibility.

    Fails closed when:
    - solver collision or self_collision is disabled;
    - any required active link pair is absent from ``_valid_collision_pairs``;
    - any non-adjacent excluded robot link pair has no documented rationale in ``policy``;
    - support links lack active environment collision pairs against declared env geoms.
    """
    flags = read_solver_flags(robot_entity.solver)

    geom_to_link = {int(g.idx): str(link.name) for link in robot_entity.links for g in link.geoms}
    coll_links = sorted({str(link.name) for link in robot_entity.links if link.geoms})
    pairs = (
        read_valid_collision_pairs(robot_entity)
        if valid_pairs_override is None
        else np.asarray(valid_pairs_override, dtype=int)
    )

    active_robot_link_pairs: set[tuple[str, str]] = set()
    active_env_by_link: dict[str, set[int]] = {}
    for raw_a, raw_b in pairs:
        ga, gb = int(raw_a), int(raw_b)
        in_a, in_b = ga in geom_to_link, gb in geom_to_link
        if in_a and in_b:
            la, lb = geom_to_link[ga], geom_to_link[gb]
            if la != lb:
                active_robot_link_pairs.add(_canonical_pair(la, lb))
        elif in_a != in_b:
            rlink = geom_to_link[ga] if in_a else geom_to_link[gb]
            egeom = gb if in_a else ga
            active_env_by_link.setdefault(rlink, set()).add(egeom)

    adjacent = urdf_adjacent_link_pairs(Path(urdf_path))
    all_possible = set(combinations(coll_links, 2))
    excluded = sorted(all_possible - active_robot_link_pairs)

    documented_counts: dict[str, int] = {}
    adjacent_excluded: list[list[str]] = []
    documented_excluded: list[dict[str, str]] = []
    undocumented_excluded: list[list[str]] = []

    for la, lb in excluded:
        if (la, lb) in adjacent:
            adjacent_excluded.append([la, lb])
            documented_counts["urdf_adjacent"] = documented_counts.get("urdf_adjacent", 0) + 1
            continue
        rule = policy.match_exclusion(la, lb, backend="genesis")
        if rule is not None:
            documented_counts[rule.category] = documented_counts.get(rule.category, 0) + 1
            documented_excluded.append({"a": la, "b": lb, "category": rule.category, "rationale": rule.rationale})
        else:
            undocumented_excluded.append([la, lb])

    required_genesis = tuple(sorted(set(policy.required_active_pairs) | set(policy.required_active_pairs_genesis_only)))
    missing_required = [list(pair) for pair in required_genesis if pair not in active_robot_link_pairs]

    # Verify support links have active env pairs against every provided environment geom.
    missing_support_env_pairs: list[dict[str, Any]] = []
    support_links = [link for link in coll_links if policy.is_support_link(link)]
    if env_geom_roles:
        for slink in support_links:
            seen_env = active_env_by_link.get(slink, set())
            for egeom, (eid, erole) in env_geom_roles.items():
                if int(egeom) not in seen_env:
                    missing_support_env_pairs.append(
                        {"link": slink, "env_geom": int(egeom), "env_id": eid, "role": erole}
                    )

    failures: list[str] = []
    if not coll_links:
        failures.append("no_robot_collision_geometry")
    if env_geom_roles and policy.support_link_patterns and not any(policy.is_support_link(link) for link in coll_links):
        failures.append("missing_support_links")
    if not flags["collision"]:
        failures.append("solver_collision_disabled")
    if not flags["self_collision"]:
        failures.append("solver_self_collision_disabled")
    if missing_required:
        failures.append(f"missing_required_active_pairs:{len(missing_required)}")
    if undocumented_excluded:
        failures.append(f"undocumented_excluded_pairs:{len(undocumented_excluded)}")
    if missing_support_env_pairs:
        failures.append(f"missing_support_env_pairs:{len(missing_support_env_pairs)}")

    return {
        "ok": not failures,
        "failures": failures,
        "policy": policy.name,
        "solver_flags": flags,
        "collision_link_count": len(coll_links),
        "robot_geom_count": len(geom_to_link),
        "support_link_count": len(support_links),
        "active_robot_link_pair_count": len(active_robot_link_pairs),
        "excluded_robot_link_pair_count": len(excluded),
        "exclusion_category_counts": documented_counts,
        "missing_required_active_pairs": missing_required,
        "undocumented_excluded_pairs": undocumented_excluded,
        "missing_support_env_pairs": missing_support_env_pairs,
        "adjacent_excluded_count": len(adjacent_excluded),
        "documented_excluded_sample": documented_excluded[:40],
    }


def _contact_arrays(entity: Any) -> dict[str, np.ndarray]:
    """Stage CUDA tensors on the host and handle the unbatched Genesis API."""
    raw = entity.get_contacts()
    result = {}
    for key in ("geom_a", "geom_b", "force_a", "valid_mask", "penetration", "position"):
        if key in raw:
            value = raw[key]
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            result[key] = np.asarray(value)
    geom_a = result.get("geom_a")
    if geom_a is None:
        raise ValueError("missing geom_a for contacts")
    if "valid_mask" not in result:
        if geom_a.ndim != 1:
            raise ValueError("missing valid_mask for batched contacts")
        result["valid_mask"] = np.ones_like(geom_a, dtype=bool)
    return result


def classify_genesis_contacts(
    robot_entity: Any,
    policy: SelfCollisionPolicy,
    *,
    env_geom_roles: Mapping[int, tuple[str, str]],
    allowed_contact_pairs: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Classify every active Genesis contact into self, legal support, authorized stage, illegal env, or unattributed.

    Unattributed contacts fail closed (contact ownership must be unambiguous).
    Wheel/support links touching ``floor`` are legal support contacts; touching any
    non-floor role (e.g. ``wall`` or ``obstacle``) is an illegal environment contact unless
    explicitly authorized for the active manipulation stage via ``allowed_contact_pairs``.
    """
    geom_to_link = {int(g.idx): str(link.name) for link in robot_entity.links for g in link.geoms}
    cc = _contact_arrays(robot_entity)
    ga = np.asarray(cc["geom_a"]).reshape(-1)
    gb = np.asarray(cc["geom_b"]).reshape(-1)
    valid = np.asarray(cc["valid_mask"]).reshape(-1)
    pen = np.asarray(cc["penetration"]).reshape(-1)
    fa = np.asarray(cc["force_a"]).reshape(-1, 3)
    positions = np.asarray(cc.get("position"))
    support_xyz = positions.reshape(-1, 3) if positions.shape == (*np.shape(cc["valid_mask"]), 3) else None

    self_contacts: list[dict[str, Any]] = []
    legal_support_contacts: list[dict[str, Any]] = []
    authorized_stage_contacts: list[dict[str, Any]] = []
    illegal_env_contacts: list[dict[str, Any]] = []
    unattributed_contacts: list[dict[str, Any]] = []
    allowed_roles = set(policy.allowed_support_env_roles)
    stage_pairs = tuple((str(lp), str(ep)) for lp, ep in allowed_contact_pairs)

    def _is_stage_authorized(robot_link: str, env_id: str) -> bool:
        return any(
            fnmatch.fnmatchcase(robot_link, link_pat) and fnmatch.fnmatchcase(env_id, env_pat)
            for link_pat, env_pat in stage_pairs
        )

    for idx in np.flatnonzero(valid):
        a, b = int(ga[idx]), int(gb[idx])
        depth_m = float(pen[idx])
        force_vec = [float(v) for v in fa[idx]]
        force_n = float(np.linalg.norm(fa[idx]))
        in_a, in_b = a in geom_to_link, b in geom_to_link
        if in_a and in_b:
            la, lb = geom_to_link[a], geom_to_link[b]
            pa, pb = (la, lb) if la <= lb else (lb, la)
            self_contacts.append(
                {"link_a": pa, "link_b": pb, "geom_a": a, "geom_b": b, "penetration_m": depth_m, "force_n": force_n}
            )
            continue
        if in_a != in_b:
            rlink = geom_to_link[a] if in_a else geom_to_link[b]
            egeom = b if in_a else a
            env_info = env_geom_roles.get(egeom)
            if env_info is None:
                unattributed_contacts.append(
                    {"robot_link": rlink, "env_geom": egeom, "penetration_m": depth_m, "force_n": force_n}
                )
                continue
            eid, erole = env_info
            rec = {
                "robot_link": rlink,
                "env_id": eid,
                "env_role": erole,
                "env_geom": egeom,
                "penetration_m": depth_m,
                "force_n": force_n,
                "force_vec_n": force_vec,
            }
            if _is_stage_authorized(rlink, eid):
                if support_xyz is not None:
                    rec["position_m"] = support_xyz[idx].tolist()
                authorized_stage_contacts.append(rec)
            elif policy.is_support_link(rlink) and erole in allowed_roles:
                if support_xyz is not None:
                    rec["position_m"] = support_xyz[idx].tolist()
                legal_support_contacts.append(rec)
            else:
                if support_xyz is not None:
                    rec["position_m"] = support_xyz[idx].tolist()
                illegal_env_contacts.append(rec)
            continue
        unattributed_contacts.append({"geom_a": a, "geom_b": b, "penetration_m": depth_m, "force_n": force_n})

    return {
        "self_contacts": self_contacts,
        "legal_support_contacts": legal_support_contacts,
        "authorized_stage_contacts": authorized_stage_contacts,
        "illegal_env_contacts": illegal_env_contacts,
        "unattributed_contacts": unattributed_contacts,
        "has_self_contact": bool(self_contacts),
        "has_illegal_env_contact": bool(illegal_env_contacts),
        "has_unattributed_contact": bool(unattributed_contacts),
        "clean": not (self_contacts or illegal_env_contacts or unattributed_contacts),
    }


def classify_body_external_contacts(
    body_entity: Any,
    *,
    robot_geom_ids: frozenset[int] | set[int],
    env_geom_roles: Mapping[int, tuple[str, str]],
    allowed_env_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Classify non-robot contacts of a dynamic target body into allowed support, illegal env, or unattributed."""
    own_geoms = {int(g.idx) for link in body_entity.links for g in link.geoms}
    cc = _contact_arrays(body_entity)
    ga = np.asarray(cc["geom_a"]).reshape(-1)
    gb = np.asarray(cc["geom_b"]).reshape(-1)
    valid = np.asarray(cc["valid_mask"]).reshape(-1)
    pen = np.asarray(cc["penetration"]).reshape(-1)
    fa = np.asarray(cc["force_a"]).reshape(-1, 3)

    allowed_ids = frozenset(str(eid) for eid in allowed_env_ids if str(eid))
    allowed_support_contacts: list[dict[str, Any]] = []
    illegal_env_contacts: list[dict[str, Any]] = []
    unattributed_contacts: list[dict[str, Any]] = []

    for idx in np.flatnonzero(valid):
        a, b = int(ga[idx]), int(gb[idx])
        in_a, in_b = a in own_geoms, b in own_geoms
        if in_a == in_b:
            continue
        other_geom = b if in_a else a
        if other_geom in robot_geom_ids:
            continue
        depth_m = float(pen[idx])
        force_vec = [float(v) for v in fa[idx]]
        force_n = float(np.linalg.norm(fa[idx]))
        env_info = env_geom_roles.get(other_geom)
        if env_info is None:
            unattributed_contacts.append(
                {"env_geom": other_geom, "penetration_m": depth_m, "force_n": force_n, "force_vec_n": force_vec}
            )
            continue
        eid, erole = env_info
        rec = {
            "env_id": eid,
            "env_role": erole,
            "env_geom": other_geom,
            "penetration_m": depth_m,
            "force_n": force_n,
            "force_vec_n": force_vec,
        }
        if eid in allowed_ids:
            allowed_support_contacts.append(rec)
        else:
            illegal_env_contacts.append(rec)

    return {
        "allowed_support_contacts": allowed_support_contacts,
        "illegal_env_contacts": illegal_env_contacts,
        "unattributed_contacts": unattributed_contacts,
        "has_illegal_env_contact": bool(illegal_env_contacts),
        "has_unattributed_contact": bool(unattributed_contacts),
        "clean": not (illegal_env_contacts or unattributed_contacts),
    }
