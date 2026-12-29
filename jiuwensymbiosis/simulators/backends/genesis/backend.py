"""Genesis preview world lifecycle. The session owns SDK initialization and shutdown."""

import sys
import tempfile
from pathlib import Path

from .engine import engine_session as engine_session


def create_world(settings, directory, revision=0, *, startup=None):
    if sys.platform == "darwin" and settings.scene_id != "demo":
        raise ValueError("Mac Genesis 仅支持动态演示；USD/URDF 请使用 Linux / NVIDIA。")
    from .scene_runtime import RuntimeScene

    return RuntimeScene(settings, directory, revision, startup=startup)


def reset_world(runtime, settings, directory, *, phase, stopping, startup):
    return runtime, runtime.reset(phase=phase, stopping=stopping)


def precheck_scene(scene_id: str, directory: Path) -> None:
    """Validate the URDF or static USD asset before the current renderer is released."""
    from ...common.scene_catalog import resolve_scene, validate_material_bundle

    asset = resolve_scene(scene_id)
    if asset.asset.preview_mode == "urdf":
        from .urdf_compat import validate_urdf

        validate_urdf(asset.preview_path)
        validate_material_bundle(asset)
    elif asset.asset.preview_mode == "static_usd":
        with tempfile.TemporaryDirectory(prefix="check-", dir=directory) as check:
            from .usd_scene import prepare_static_stage

            prepare_static_stage(asset.preview_path, Path(check) / "background.usda")


def synchronize_render() -> None:
    """Wait for the CUDA stream that produced the last Nyx frame before timing or encoding it."""
    import torch

    torch.cuda.current_stream().synchronize()
