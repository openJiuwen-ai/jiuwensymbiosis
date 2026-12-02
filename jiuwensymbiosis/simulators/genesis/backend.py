"""Genesis preview world lifecycle. The session owns SDK initialization and shutdown."""

import sys

from .engine import engine_session as engine_session


def create_world(settings, directory, revision=0, *, startup=None):
    if sys.platform == "darwin" and settings.scene_id != "demo":
        raise ValueError("Mac Genesis 仅支持动态演示；USD/URDF 请使用 Linux / NVIDIA。")
    from .scene_runtime import RuntimeScene

    return RuntimeScene(settings, directory, revision, startup=startup)


def reset_world(runtime, settings, directory, *, phase, stopping, startup):
    return runtime, runtime.reset(phase=phase, stopping=stopping)
