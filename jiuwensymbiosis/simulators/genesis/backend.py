"""Genesis preview world lifecycle. The session owns SDK initialization and shutdown."""

from ..common.preview_backends import validate_backend
from .engine import engine_session as engine_session


def create_world(settings, directory, revision=0, *, startup=None):
    validate_backend("genesis", settings.robot_mode, scene_id=settings.scene_id)
    from .scene_runtime import RuntimeScene

    return RuntimeScene(settings, directory, revision, startup=startup)


def reset_world(runtime, settings, directory, *, phase, stopping, startup):
    return runtime, runtime.reset(phase=phase, stopping=stopping)
