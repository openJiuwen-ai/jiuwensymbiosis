"""Robot camera placement, optics, depth and RGB-D readback."""

import math
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.simulators.common.preview import SimulationPreview
from jiuwensymbiosis.simulators.genesis.rgbd import base_body_bounds, base_from_camera, effective_focal, rectified_grid
from jiuwensymbiosis.simulators.genesis.robot_cameras import RobotCamera, load_robot_cameras


@pytest.fixture
def camera():
    return RobotCamera(
        "head_cam",
        "head",
        (640, 480),
        np.array([[389.88, 0, 332.75], [0, 389.93, 252.76], [0, 0, 1]]),
        np.array([-0.041943, 0.039136, 0.00582, 0.00367, 0]),
        np.eye(4),
        (0.03, 50),
    )


def test_remap_pixels_match_opencv_projection_and_have_full_coverage(camera):
    cv2 = pytest.importorskip("cv2")
    size, _, grid = camera.render_map()
    assert np.max(np.abs(grid)) < 1
    # An independent forward projection must recover every destination pixel,
    # including the principal point shift, tangential distortion and corners.
    rays = grid.astype(float) * np.array(size) / (2 * max(camera.intrinsic[0, 0], camera.intrinsic[1, 1]))
    xyz = np.concatenate([rays, np.ones((*rays.shape[:2], 1))], axis=-1)
    projected, _ = cv2.projectPoints(xyz.reshape(-1, 3), np.zeros(3), np.zeros(3), camera.intrinsic, camera.distortion)
    expected = np.stack(np.meshgrid(np.arange(640), np.arange(480)), axis=-1)
    assert np.max(np.abs(projected.reshape(480, 640, 2) - expected)) < 0.0001
    assert camera.metadata()["D"] == camera.distortion.tolist()


def test_nonconvergent_distortion_is_rejected(camera):
    pytest.importorskip("cv2")
    camera = replace(
        camera,
        intrinsic=np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]]),
        distortion=np.array([-0.3, 0, 0, 0, 0]),
    )
    with pytest.raises(ValueError, match="畸变"):
        camera.render_map()


def test_mount_follows_live_link_translation_and_rotation(camera):
    def tensor(row):
        return [SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(row)))]

    local = np.eye(4)
    local[:3, 3] = [0.1, 0.2, 0.3]
    camera = replace(camera, link_from_camera=local)
    link = SimpleNamespace(get_pos=lambda: tensor([1, 2, 3]), get_quat=lambda: tensor([2**-0.5, 0, 0, 2**-0.5]))
    pose = camera.pose(link)
    np.testing.assert_allclose(pose["pos"], [0.8, 2.1, 3.3])
    np.testing.assert_allclose(pose["lookat"], [0.8, 2.1, 4.3])
    np.testing.assert_allclose(pose["up"], [1, 0, 0], atol=1e-12)


@pytest.fixture
def camera_usd(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom

    path = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.Xform.Define(stage, "/robot/head")
    camera = UsdGeom.Camera.Define(stage, "/robot/head/head_cam")
    camera.CreateClippingRangeAttr((0.03, 50))
    UsdGeom.Xformable(camera).AddTranslateOp().Set(Gf.Vec3d(-0.07, 0.015, 0.035))
    p = camera.GetPrim()
    p.CreateAttribute("spiritai:sourcePositionM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(0.07, 0.015, 0.035))
    prefix = "omni:lensdistortion:opencvPinhole:"
    p.CreateAttribute(prefix + "imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(640, 480))
    for name, value in {
        "fx": 400,
        "fy": 405,
        "cx": 323,
        "cy": 263,
        "k1": -0.03,
        "k2": 0.03,
        "k3": 0,
        "p1": 0.01,
        "p2": 0.003,
    }.items():
        p.CreateAttribute(prefix + name, Sdf.ValueTypeNames.Float).Set(value)
    stage.GetRootLayer().Save()
    return path


def test_loader_uses_composed_mount_instead_of_historical_annotation(camera_usd, tmp_path):
    from pxr import Gf, Usd, UsdGeom

    variant = Usd.Stage.CreateNew(str(tmp_path / "variant.usda"))
    variant.GetRootLayer().subLayerPaths = [str(camera_usd)]
    variant.GetPrimAtPath("/robot/head/head_cam").GetAttribute("xformOp:translate").Set(Gf.Vec3d(-0.08, 0.02, 0.04))
    UsdGeom.SetStageMetersPerUnit(variant, 1)
    variant.GetRootLayer().Save()
    camera = load_robot_cameras(tmp_path / "variant.usda", {"head"})["head_cam"]
    np.testing.assert_allclose(camera.link_from_camera[:3, 3], [-0.08, 0.02, 0.04])
    np.testing.assert_allclose(camera.link_from_camera[:3, :3], np.diag([1, -1, -1]))
    assert camera.resolution == (640, 480)
    assert camera.link_name == "head"


def test_missing_mount_is_not_silently_replaced_by_observer(camera_usd):
    with pytest.raises(ValueError, match="挂载连杆"):
        load_robot_cameras(camera_usd, {"other"})


@pytest.mark.parametrize("kind", ["reflection", "reset_stack", "projective"])
def test_unsupported_mount_is_rejected(camera_usd, kind):
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(camera_usd))
    mount = UsdGeom.Xformable(stage.GetPrimAtPath("/robot/head/head_cam"))
    if kind == "reflection":
        mount.AddScaleOp().Set(Gf.Vec3f(-1, 1, 1))
    elif kind == "reset_stack":
        mount.SetResetXformStack(True)
    else:
        matrix = Gf.Matrix4d(1)
        matrix[0, 3] = 0.5
        mount.AddTransformOp().Set(matrix)
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="挂载变换"):
        load_robot_cameras(camera_usd, {"head"})


@pytest.mark.parametrize("value", [0, -1, float("nan")])
def test_invalid_intrinsics_are_rejected(camera_usd, value):
    from pxr import Usd

    stage = Usd.Stage.Open(str(camera_usd))
    stage.GetPrimAtPath("/robot/head/head_cam").GetAttribute("omni:lensdistortion:opencvPinhole:fx").Set(value)
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="标定无效"):
        load_robot_cameras(camera_usd, {"head"})


@pytest.fixture
def ray_sdk(monkeypatch):
    """Match the native float32 carrier and its signed axis permutations."""

    class Float3:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = map(float, np.asarray([x, y, z], dtype=np.float32))

    sdk = ModuleType("gs_nyx.nyx_py_sdk")
    sdk.float3 = Float3
    sdk.float2 = lambda x, y: tuple(map(float, np.asarray([x, y], dtype=np.float32)))
    sdk.float3_z_up_to_y_up_a = lambda p: Float3(p.y, p.z, p.x)
    sdk.float3_y_up_a_to_z_up = lambda p: Float3(p.z, p.x, p.y)
    renderer = ModuleType("gs_nyx.nyx_py_renderer")
    renderer.SceneReference = object
    package = ModuleType("gs_nyx")
    package.nyx_py_sdk, package.nyx_py_renderer = sdk, renderer
    for name, module in (("gs_nyx", package), (sdk.__name__, sdk), (renderer.__name__, renderer)):
        monkeypatch.setitem(sys.modules, name, module)
    return sdk


@pytest.mark.parametrize("angle", [0.0, 0.45, -1.2])
def test_sample_depth_is_optical_z_in_metres_with_sparse_holes(ray_sdk, angle):
    from jiuwensymbiosis.simulators.genesis.rgbd import sample_depth

    camera = SimpleNamespace(
        resolution=(17, 13), intrinsic=np.array([[12, 0, 8], [0, 12, 6], [0, 0, 1]]), clipping=(0.1, 4.0)
    )
    transform = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    transform[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    transform[:3, 3] = [1.3, -2.4, 0.7]
    calls = []

    def trace(origin, direction, limits, hit, reference):
        world_origin = ray_sdk.float3_y_up_a_to_z_up(origin)
        world_direction = ray_sdk.float3_y_up_a_to_z_up(direction)
        vector = np.array([world_direction.x, world_direction.y, world_direction.z])
        optical_z = float(vector @ transform[:3, 2])
        np.testing.assert_allclose(limits, np.array(camera.clipping) / optical_z, atol=1e-6)
        origin_array = np.array([world_origin.x, world_origin.y, world_origin.z])
        np.testing.assert_allclose(origin_array, transform[:3, 3], atol=1e-6)
        calls.append(1)
        if len(calls) == 2:
            return False
        point = origin_array + vector * (2.0 / optical_z)
        native_point = ray_sdk.float3_z_up_to_y_up_a(ray_sdk.float3(*point))
        hit.x, hit.y, hit.z = native_point.x, native_point.y, native_point.z
        return True

    depth = sample_depth(SimpleNamespace(trace_ray=trace), camera, transform, stride=4, check=lambda: None)
    assert len(calls) == 20
    assert depth.dtype == np.float32
    assert np.isfinite(depth).sum() == 19
    assert np.isnan(depth[0, 4]) and np.isnan(depth[1, 1])
    np.testing.assert_allclose(depth[np.isfinite(depth)], 2.0, atol=5e-7)


def test_sample_depth_cancellation_remains_bounded_between_ray_blocks(ray_sdk):
    from jiuwensymbiosis.simulators.genesis.rgbd import sample_depth

    camera = SimpleNamespace(resolution=(65, 65), intrinsic=np.eye(3), clipping=(0.1, 4.0))
    calls, checks = [], []

    def check():
        checks.append(1)
        if len(checks) == 2:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        sample_depth(SimpleNamespace(trace_ray=lambda *args: calls.append(1)), camera, np.eye(4), stride=4, check=check)
    assert len(calls) == 32


def test_validated_fov_correction_and_unknown_versions_fail_closed():
    focal = effective_focal((684, 524), math.degrees(1.1832457862453918), "0.1.7", "0.1.9")
    assert focal == pytest.approx(389.7874463923982)
    with pytest.raises(ValueError, match="validation"):
        effective_focal((684, 524), 60, "0.2.0", "0.1.9")


def test_rectified_grid_roundtrips_pinhole_pixels_without_distortion():
    camera = SimpleNamespace(resolution=(640, 480), intrinsic=np.array([[390, 0, 332], [0, 390, 252], [0, 0, 1]]))
    focal = effective_focal((684, 524), math.degrees(1.1832457862453918), "0.1.7", "0.1.9")
    grid = rectified_grid(camera, (684, 524), focal)
    rays = grid.astype(float) * [684, 524] / (2 * focal)
    pixels = rays * [390, 390] + [332, 252]
    expected = np.stack(np.meshgrid(np.arange(640), np.arange(480)), axis=-1)
    np.testing.assert_allclose(pixels, expected, atol=3e-5)


def test_live_base_transform_converts_metres_to_mm_and_body_forward_axes():
    world_camera = np.eye(4)
    world_camera[:3, 3] = [1, 3, 1.2]
    result = base_from_camera(world_camera, {"position_m": [1, 2, 0.2], "body_yaw_rad": math.pi / 2})
    np.testing.assert_allclose(result[:3, 3], [1000, 0, 1000], atol=1e-10)
    np.testing.assert_allclose(result[:3, :3] @ [0, 1, 0], [1, 0, 0], atol=1e-10)
    np.testing.assert_allclose(result[3], [0, 0, 0, 1])


def test_body_envelope_is_robot_geometry_in_base_metres():
    result = base_body_bounds(
        np.array([[0.7, 1.6, 0.1], [1.3, 2.4, 2.1]]), {"position_m": [1, 2, 0.2], "body_yaw_rad": math.pi / 2}
    )
    np.testing.assert_allclose(result, [[-0.4, -0.3, -0.1], [0.4, 0.3, 1.9]], atol=1e-10)


@pytest.mark.parametrize(
    "camera,stride", [("observer", 8), ("head_cam", True), ("head_cam", 3), ("head_cam", 33), ("head_cam", 8.0)]
)
def test_invalid_rgbd_request_is_rejected_before_worker_access(tmp_path, camera, stride):
    preview = SimulationPreview(state_dir=tmp_path)
    with pytest.raises(ValueError, match="robot camera and sampling stride"):
        preview.capture_image(camera, include_depth=True, depth_stride=stride)
