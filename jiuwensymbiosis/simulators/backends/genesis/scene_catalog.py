"""Genesis material recipes selected by the declared asset source."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...assets import ResolvedAsset
    from ...common.camera import PreviewSettings
    from .material_repair import MaterialRules


def material_rules_for_asset(asset: ResolvedAsset | None) -> MaterialRules | None:
    """Select recipes from the root's declared ``material_rules`` key, never paths or shader names."""
    if asset is None:
        return None
    key = getattr(asset.asset, "material_rules", None)
    if not key:
        return None
    if TYPE_CHECKING or __package__:
        from .material_rules import rules_for
    else:
        from material_rules import rules_for
    return rules_for(key)


def resolve_genesis_world_assets(settings: PreviewSettings) -> tuple[ResolvedAsset | None, ResolvedAsset | None]:
    """Resolve the Genesis assets for a world under construction."""
    from ...assets import AssetError
    from ...common.preview_backends import MODES
    from ...common.scene_catalog import DEMO, resolve_scene

    asset = None if settings.scene_id == DEMO else resolve_scene(settings.scene_id, "genesis")
    kind = asset.asset.preview_mode if asset else DEMO
    mode = settings.robot_mode
    robot = resolve_scene(settings.robot_id, "genesis") if settings.robot_id else asset
    if settings.robot_id and kind != "static_usd":
        raise AssetError("组合场景需要 USD 背景资产。")
    elif MODES[mode].mobile_factory is not None and (robot is None or robot.asset.preview_mode != "urdf"):
        raise AssetError("底盘物理模式需要选择 URDF 机器人。")
    return asset, robot
