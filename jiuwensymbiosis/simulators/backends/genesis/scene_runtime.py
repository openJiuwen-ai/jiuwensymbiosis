"""Worker-only ownership of physics and replaceable rendering resources."""

from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jiuwensymbiosis.simulators.backends.genesis.robot_cameras import RobotCamera
    from jiuwensymbiosis.simulators.backends.genesis.truth import EntityRegistry
    from jiuwensymbiosis.simulators.common.startup_diagnostics import StartupDiagnostics

from ...common.camera import OrbitCamera, PreviewSettings
from ...common.preview_backends import MODES
from ...common.scene_catalog import validate_material_bundle
from .rendering import SceneRenderer
from .scene_catalog import material_rules_for_asset, resolve_genesis_world_assets
from .selection import UsdPickIndex
from .source_lighting import load_source_lighting, make_environment
from .usd_scene import initial_camera, prepare_static_stage, publish_stage_audit


def _extract_and_audit(preview_path: Path, source: Path, audit: dict) -> dict:
    from .dynamic_objects import extract_objects

    objects = extract_objects(preview_path, source)
    audit["dynamic_objects"] = list(objects)
    if objects and audit.get("scene_override"):
        audit["scene_override"]["layer_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    return objects


class RuntimeScene:
    """One physical world; resizing never replaces this world or its state."""

    def __init__(
        self,
        settings: PreviewSettings,
        directory: Path,
        revision: int = 0,
        *,
        startup: StartupDiagnostics | None = None,
        scene_mutations_json: Path | None = None,
    ) -> None:
        self.settings = settings
        self._model_directory: Path | None = None
        self._planning_profile = {}
        if settings.planning_profile:
            from .planning_profile import load_profile

            self._planning_profile = load_profile(Path(settings.planning_profile))
        self._evidence_directory = Path(directory)
        self._startup = startup
        self.scene: Any = None
        self.renderer: Any = None
        self.raster_renderer: Any = None
        self.bodies: list[Any] = []
        self.robot: Any = None
        self.robot_asset: Any = None
        self.cameras: dict[str, RobotCamera] = {}
        self.indoor: Any = None
        self.authored_objects: dict = {}
        self.dynamic_bodies: dict[str, Any] = {}
        self.motion: Any = None
        self.arm_motion: Any = None
        self.asset: Any = None
        self.steps = self.cycle = 0
        self._directory = tempfile.TemporaryDirectory(prefix="scene-", dir=directory)
        self.directory = Path(self._directory.name)
        # Persistent across renderer rebuilds (render-* dirs are temporary):
        # baked textures are content-addressed, so a surviving directory means
        # a resolution change reuses them instead of re-baking everything.
        self._material_directory = Path(directory) / "materials"
        self._render_directory: tempfile.TemporaryDirectory | None = None
        self.source = None
        self.lighting = None
        self.selection: dict | None = None
        self.selected_entity = None
        self.pick_index: Any = None
        self.truth: EntityRegistry | None = None
        self.info: dict[str, Any] = {
            "id": "demo",
            "mode": "dynamic_demo",
            "collision": True,
            "reset_interval_steps": 480,
        }
        try:
            with self._phase("asset_resolve"):
                self.asset, self.robot_asset = resolve_genesis_world_assets(settings)
            if scene_mutations_json is not None and (not self.asset or self.asset.asset.preview_mode != "static_usd"):
                raise ValueError("场景编辑需要静态 USD 背景。")
            mobile = MODES[settings.robot_mode].mobile_factory is not None
            if self.asset and self.asset.asset.preview_mode == "urdf":
                self.info = {
                    "id": self.asset.asset.id,
                    "mode": "robot_mobile" if mobile else "robot_preview",
                    "collision": mobile,
                    "reset_interval_steps": None,
                }
                camera = OrbitCamera(yaw=-0.7, pitch=0.15, distance=3.4, target=(0, 0, 0.95))
            elif settings.scene_id != "demo":
                self.source = self.directory / "background.usda"
                with self._phase("static_stage_prepare"):
                    audit = prepare_static_stage(
                        self.asset.preview_path, self.source, scene_mutations_json=scene_mutations_json
                    )
                    self.authored_objects = _extract_and_audit(self.asset.preview_path, self.source, audit)
                    audit = publish_stage_audit(audit, self.directory / "asset-audit.json")
                self.info = {
                    "id": settings.scene_id,
                    "mode": "robot_mobile" if mobile else "static_background",
                    "collision": True,
                    "reset_interval_steps": None,
                    **audit,
                }
                camera = OrbitCamera(
                    **initial_camera(self.asset.asset.category + "/" + self.asset.asset.name, audit["bounds_m"])
                )
            else:
                camera = OrbitCamera()
            self.info["instance_id"] = uuid.uuid4().hex
            self.initial_pose = replace(camera, revision=revision).snapshot()
            self.pose = self.initial_pose
            if self.source is not None:
                with self._phase("source_lighting"):
                    self.lighting = load_source_lighting(self.source, settings.scene_id)
                if self.lighting is not None:
                    self.info["lighting"] = self.lighting.summary()
                    self.info["preview_exposure_ev"] = self.lighting.exposure_ev
            with self._phase("physics_build"):
                self._build_physics()
            if self.robot is not None:
                from .robot_cameras import load_robot_cameras

                with self._phase("robot_cameras"):
                    self.cameras = load_robot_cameras(
                        self.robot_asset.paths["source"], {link.name for link in self.robot.entity.links}
                    )
            self.frame_size(settings.camera_name)
            if mobile:
                from ...common.base_motion import RelativeMotion

                self.motion = RelativeMotion(self.robot)
                if settings.planning_profile:
                    self._install_arm(self._new_arm(self.info["instance_id"]))
            if self.robot is not None:
                self.info["robot_bounds_m"] = self.robot.bounds
                if self.source is None:
                    self.info["bounds_m"] = self.robot.bounds
                camera = camera.focus(
                    self.robot.bounds, fov_y=60 if self.source else 42, aspect=settings.width / settings.height
                )
                self.initial_pose = replace(camera, revision=revision).snapshot()
                self.pose = self.initial_pose
            with self._phase("nyx_renderer"):
                self.build_renderer(settings)
            self._startup = None  # Later renderer changes are not part of initial startup.
        except BaseException:
            self.close()
            raise

    def _new_arm(self, instance_id):
        from .arm_motion import ArmMotion

        return ArmMotion(self, self._planning_profile, self._evidence_directory / "arm-plans" / instance_id)

    def _install_arm(self, arm):
        self.arm_motion = arm
        self.info.update(arm_planning_ready=arm is not None, effectors_ready=bool(arm and arm.effectors.evidence))

    def _phase(self, name: str) -> AbstractContextManager[None]:
        return self._startup.phase(name) if self._startup is not None and not self._startup.finished else nullcontext()

    def _build_physics(self) -> None:
        import genesis as gs
        import numpy as np

        room_physics = self.source is not None or self.info["mode"] == "robot_mobile"
        options: dict[str, Any] = {
            "sim": {
                "dt": self.settings.dt,
                "substeps": 4 if room_physics else 1,
                "gravity": [0, 0, 0] if self.info["mode"] == "robot_preview" else [0, 0, -9.81],
            },
            # Preserve the mobile body's existing self-collision policy. Room
            # contacts are between separate entities and remain enabled.
            "rigid": {"enable_self_collision": self.info["mode"] != "robot_mobile"},
        }
        if self.settings.planning_profile:
            contact_solver = self._planning_profile.get("contact_solver", {})
            if set(contact_solver) - {"noslip_iterations"}:
                raise ValueError("unsupported manipulation contact solver setting")
            options["rigid"].update(contact_solver)
        if self.source is not None:
            from .scene_cache import RoomSceneCache

            edited = "scene_override" in self.info or bool(self.authored_objects)
            cache = RoomSceneCache(self.directory / "collision-cache") if edited else RoomSceneCache()
            prepared = cache.prepare(
                self.source if edited else self.asset.preview_path,
                options,
                self.directory,
                phase=self._phase,
                progress=self._startup.advance if self._startup is not None else None,
            )
            self.scene, self.indoor = prepared.scene, prepared.indoor
            if self.authored_objects:
                from .dynamic_objects import add_objects

                add_objects(self, gs)
            self.info.update(
                scene_cache=prepared.cache,
                collision_meshes=len(self.indoor.meshes),
                collision_method="fixed_mesh_convex_decomposition",
            )
        else:
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(**options["sim"]),
                rigid_options=gs.options.RigidOptions(**options["rigid"]),
                show_viewer=False,
            )
        if self.info["mode"] == "robot_mobile":
            factory = MODES[self.settings.robot_mode].mobile_factory
            if factory is None:
                raise ValueError("Mobile scene requires a registered body controller")

            spawn = (0.0, 0.0, 0.0)
            if self.source is not None:
                from .indoor import supported_spawn

                with self._phase("spawn_select"):
                    spawn = supported_spawn(self.indoor.meshes)
                self.info.update(
                    background_id=self.asset.asset.id,
                    robot_id=self.robot_asset.asset.id,
                    spawn_ground_m=spawn,
                )
            else:
                self.scene.add_entity(morph=gs.morphs.Plane(), surface=gs.surfaces.Rough(color=(0.32, 0.36, 0.4)))
            self.info["robot_model_instance_id"] = self.info["instance_id"]
            self._model_directory = (
                self._evidence_directory / "robot-models" / str(self.info["robot_model_instance_id"])
            )
            self.info["model_admission"] = {
                "status": "pending",
                "report": str(self._model_directory / "loaded-model.json"),
            }
            with self._phase("robot_entity"):
                self.robot = factory(
                    self.scene,
                    self.robot_asset.preview_path,
                    self.directory,
                    name=self.robot_asset.asset.name,
                    render_urdf=validate_material_bundle(self.robot_asset),
                    spawn=spawn,
                    model_directory=self._model_directory,
                )
        elif self.info["mode"] == "robot_preview":
            from .robot_preview import RobotPreview

            self.scene.add_entity(morph=gs.morphs.Plane(), surface=gs.surfaces.Rough(color=(0.32, 0.36, 0.4)))
            with self._phase("robot_entity"):
                self.robot = RobotPreview(
                    self.scene,
                    self.asset.preview_path,
                    name=self.asset.asset.name,
                    render_urdf=validate_material_bundle(self.asset),
                    file_meshes_are_zup=self.asset.asset.options.get("file_meshes_are_zup", False),
                )
        elif self.source is None:
            self.scene.add_entity(morph=gs.morphs.Plane(), surface=gs.surfaces.Rough(color=(0.45, 0.49, 0.54)))
            self.scene.add_entity(
                morph=gs.morphs.Box(size=(1.6, 1.1, 0.12), pos=(0, 0, 0.06), fixed=True),
                surface=gs.surfaces.Rough(color=(0.12, 0.20, 0.27)),
            )
            self.bodies = [
                self.scene.add_entity(
                    morph=gs.morphs.Sphere(radius=0.13, pos=(-0.34, 0, 1.1)), surface=gs.surfaces.Gold()
                ),
                self.scene.add_entity(
                    morph=gs.morphs.Box(size=(0.22, 0.22, 0.22), pos=(0, 0, 1.45)),
                    surface=gs.surfaces.Rough(color=(0.1, 0.48, 0.78)),
                ),
                self.scene.add_entity(
                    morph=gs.morphs.Sphere(radius=0.11, pos=(0.34, 0.05, 1.8)), surface=gs.surfaces.Copper()
                ),
            ]
        if sys.platform == "darwin":
            from .rendering import RasterRenderer

            self.raster_renderer = RasterRenderer(self.scene, self.pose)
        with self._phase("scene_build"):
            self.scene.build(n_envs=1)
        if self.robot is not None:
            with self._phase("robot_controller"):
                self.robot.build()
            if self.info["mode"] == "robot_mobile":
                self.info["model_admission"] = {
                    "status": self.robot.model_audit["status"],
                    "report": str(self.robot.path.parent / "loaded-model.json"),
                }
                with self._phase("settle"):
                    for _ in range(round(2 / self.settings.dt)):
                        self.robot.before_step(self.settings.dt)
                        self.scene.step()
                        self.steps += 1
                if self.indoor is not None:
                    from ...common.base_motion import measure

                    observed = measure(self.robot)
                    expected = np.asarray(self.info["spawn_ground_m"]) + [0, 0, self.robot.layout.radius_m]
                    contacts = self.indoor.contacts(self.robot)
                    if (
                        np.linalg.norm(np.asarray(observed["position_m"]) - expected) > 0.02
                        or np.linalg.norm(observed["linear_velocity_m_s"]) > 0.02
                        or sum(item["force_n"] for item in contacts["surfaces"]) < 1
                    ):
                        raise ValueError("室内机器人出生后未能确认稳定地面支撑，请检查场景碰撞网格。")
                    self.info["spawn_support_verified"] = True
        self._initial_state = self.scene.get_state()
        self._initial_steps = self.steps
        if sys.platform == "darwin":
            return
        import cv2
        import gs_nyx.nyx_py_sdk as nps

        if self.lighting is not None:
            self.env = make_environment(self.lighting)
            return
        u, v = np.meshgrid(np.linspace(-1, 1, 512), np.linspace(-1, 1, 256))
        light = 0.3 + 7 * np.exp(-(((u + 0.35) / 0.16) ** 8) - ((v + 0.3) / 0.3) ** 8)
        light += 2 * np.exp(-(((u - 0.5) / 0.25) ** 4) - ((v + 0.2) / 0.25) ** 4)
        hdr = self.directory / "studio.hdr"
        if not cv2.imwrite(str(hdr), np.repeat(light[..., None], 3, axis=2).astype(np.float32)):
            raise RuntimeError("无法写入 Nyx 环境光纹理。")
        self.env = nps.EnvironmentMapAsset()
        self.env.texture = str(hdr)
        self.env.layout = nps.EEnvMapLayout.LongLat

    def build_renderer(self, settings: PreviewSettings) -> None:
        """Re-export the current world, retaining its physical and camera state."""
        if sys.platform == "darwin":
            self.renderer = self.raster_renderer
            self.renderer.configure(settings, self.pose)
            self.info["appearance"] = self.renderer.appearance
            self.settings = settings
            return
        import torch

        # Physics construction leaves cached Torch scratch buffers. Nyx allocates
        # through a different GPU allocator and cannot reuse those reservations.
        torch.cuda.empty_cache()
        self._render_directory = tempfile.TemporaryDirectory(prefix="render-", dir=self.directory)
        self.renderer = SceneRenderer(
            self.scene,
            self.source,
            Path(self._render_directory.name),
            settings,
            self.pose,
            self.env,
            exposure=self.info.get("preview_exposure_ev", 0),
            light_pose=self.initial_pose,
            visual_urdfs={self.robot.path: self.robot.render_urdf} if self.robot and self.robot.render_urdf else None,
            source_lighting=self.lighting,
            robot=self.robot.entity if self.robot is not None else None,
            cameras=self.cameras,
            startup=self._startup,
            material_rules=material_rules_for_asset(self.asset),
            material_directory=self._material_directory,
        )
        self.info["appearance"] = self.renderer.appearance
        self.settings = settings

    def frame_size(self, camera_name: str) -> tuple[int, int]:
        if camera_name == "observer":
            return self.settings.width, self.settings.height
        if camera_name not in self.cameras:
            raise ValueError(f"当前机器人没有相机：{camera_name}")
        return self.cameras[camera_name].resolution

    def pick(self, u: float, v: float) -> dict | None:
        hit = self.renderer.pick(u, v)
        self.selected_entity = None
        label = None
        if hit is not None:
            label = next((key for key, body in self.dynamic_bodies.items() if body is hit[0]), None)
        if hit is None:
            self.selection = None
        elif label is not None:
            self.selected_entity = hit[0]
            self.selection = {
                "path": f"authored:{label}",
                "name": label,
                "bounds_m": hit[0].get_AABB()[0].cpu().tolist(),
                "hit_position_m": hit[2],
                "method": "nyx_entity",
            }
        elif self.source is not None and (self.robot is None or hit[0] is not self.robot.entity):
            if self.pick_index is None:
                self.pick_index = UsdPickIndex(self.source)
            self.selection = self.pick_index.resolve(hit[2])
        else:
            entity, _, point = hit
            if entity is None:
                raise ValueError("命中对象未在场景中注册。")
            box = (
                self.robot.bounds
                if self.robot is not None and entity is self.robot.entity
                else entity.get_AABB()[0].cpu().tolist()
            )
            self.selected_entity = entity
            labels = (
                ["地面", self.robot.name]
                if self.robot is not None
                else ["地面", "平台", "金色球", "蓝色方块", "铜色球"]
            )
            index = list(self.scene.entities).index(entity)
            self.selection = {
                "path": f"{self.settings.scene_id}/entity/{index}",
                "name": self.robot.name if self.robot is not None and entity is self.robot.entity else labels[index],
                "bounds_m": box,
                "hit_position_m": point,
                "method": "nyx_entity",
            }
        if self.selection is not None:
            self.selection["scene_instance_id"] = self.info["instance_id"]
        return self.selection

    def selection_snapshot(self) -> dict | None:
        if self.selection is not None and self.selected_entity is not None:
            self.selection["bounds_m"] = (
                self.robot.bounds
                if self.robot is not None and self.selected_entity is self.robot.entity
                else self.selected_entity.get_AABB()[0].cpu().tolist()
            )
        return self.selection

    def object_positions(self) -> list[list[float]]:
        return [body.get_pos()[0].cpu().tolist() for body in (*self.bodies, *self.dynamic_bodies.values())]

    def query_truth(self, operation: str, params: dict) -> dict:
        if self.truth is None:
            from .truth import EntityRegistry

            self.truth = EntityRegistry(self)
        return self.truth.query(operation, params)

    def close_renderer(self) -> None:
        try:
            if self.renderer is not None:
                self.renderer.close()
        finally:
            self.renderer = None
            if self._render_directory is not None:
                self._render_directory.cleanup()
                self._render_directory = None

    def step(self) -> None:
        if self.bodies and self.steps % 480 == 0:
            self.cycle += 1
            for i, body in enumerate(self.bodies):
                body.set_pos((-0.34 + i * 0.34, 0.04 * (i % 2), 1.1 + i * 0.35), zero_velocity=True)
        if self.info["mode"] == "robot_mobile":
            if getattr(self, "arm_motion", None) is not None:
                self.arm_motion.tick(self.settings.dt)
                if self.arm_motion.active and self.motion.active:
                    self.motion.cancel("arm_motion_exclusive")
                if any(e.holding is not False for e in self.arm_motion.effectors.evidence.values()):
                    # Base carrying requires its own swept payload envelope.
                    self.motion.cancel("base_payload_envelope_unavailable")
                    self.robot.stop()
            self.motion.tick(self.settings.dt, self.steps)
            self.robot.before_step(self.settings.dt)
        self.scene.step()
        if self.info["mode"] == "robot_preview":
            self.robot.hold()
        self.steps += 1

    def update_camera(self, pose: dict) -> None:
        self.renderer.update_camera_pose(pos=pose["pos"], lookat=pose["lookat"], up=pose["up"])
        self.pose = pose

    def reset(
        self,
        *,
        phase: Callable[[str], AbstractContextManager] = nullcontext,
        stopping: Callable[[], bool] = lambda: False,
    ) -> dict:
        """Restore the settled checkpoint while keeping physics kernels and Nyx alive."""
        from ...common.base_motion import RelativeMotion, measure

        before = self.info["instance_id"]
        if self.motion is not None and self.motion.active:
            raise RuntimeError("运动任务仍在执行，不能复位。")
        arm = getattr(self, "arm_motion", None)
        unsafe_arm = arm is not None and (arm.active or arm.follower.terminal)
        carrying = arm is not None and any(e.holding is not False for e in arm.effectors.evidence.values())
        if unsafe_arm or carrying:
            raise RuntimeError("Arm motion active or stopping unconfirmed; cannot reset")
        with phase("reset_stop"):
            if self.motion is not None:
                self.robot.stop()
                stable = 0.0
                deadline = time.monotonic() + 5
                for _ in range(round(3 / self.settings.dt)):
                    if stopping() or time.monotonic() > deadline:
                        raise RuntimeError("复位前未确认停车，保留当前世界。")
                    self.robot.before_step(self.settings.dt)
                    self.scene.step()
                    sample = measure(self.robot)
                    stopped = (
                        math.dist(sample["linear_velocity_m_s"], (0, 0, 0)) < 0.008
                        and math.dist(sample["angular_velocity_rad_s"], (0, 0, 0)) < 0.02
                    )
                    stable = stable + self.settings.dt if stopped else 0.0
                    if stable >= 0.6:
                        break
                else:
                    raise RuntimeError("复位前未确认停车，保留当前世界。")
        instance_id = uuid.uuid4().hex
        replacement = self._new_arm(instance_id) if arm is not None else None
        with phase("reset_restore"):
            self.scene.reset(self._initial_state)
            if self.motion is not None:
                self.robot.reset_controller()
                self.motion = RelativeMotion(self.robot)
            elif self.robot is not None:
                self.robot.hold()
            self.steps = self._initial_steps
            self.cycle += 1
            self.selection = self.selected_entity = self.truth = None
            self.info["instance_id"] = instance_id
            self.info["reset_generation"] = self.cycle
            if arm is not None:
                self._install_arm(replacement)
                arm.close()
        return {
            "previous_instance_id": before,
            "scene_instance_id": self.info["instance_id"],
            "reset_generation": self.cycle,
            "stop_confirmation": "measured" if self.motion else "not_applicable",
        }

    def close(self) -> None:
        try:
            if getattr(self, "arm_motion", None) is not None:
                self.arm_motion.close()
                self.arm_motion = None
            self.close_renderer()
        finally:
            if self.scene is not None:
                self.scene.destroy()
                self.scene = None
            self.bodies = []
            self.dynamic_bodies = {}
            if self._model_directory is not None and self._model_directory.exists():
                (self._model_directory / "closed").touch()
            self._directory.cleanup()
