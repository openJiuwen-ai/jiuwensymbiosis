"""Synthetic detections and base-drive recording for Cruzr approach tests."""

from types import SimpleNamespace


def grasp_approach_config(**overrides):
    values = {
        "grasp_target_forward_m": 0.40,
        "grasp_forward_min_m": 0.30,
        "grasp_forward_max_m": 0.50,
        "base_pos_tol_m": 0.05,
        "base_yaw_tol_rad": 0.08,
        "approach_converge_iters": 4,
        "approach_forward_step_m": 0.25,
        "grasp_approach_forward_reserve_m": 0.15,
        "approach_k_rot": 1.5,
        "approach_k_rot_slow_rad": 0.5,
        "approach_k_fwd": 0.8,
        "grasp_square_tol_rad": 0.26,
        "grasp_arc_enabled": False,
        "grasp_arc_standoff_m": 0.10,
        "grasp_face_flatness_max": 0.15,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def box_detection(x_mm, y_mm=0.0, *, label="box", **measurements):
    return {"ok": True, "center_mm": [x_mm, y_mm, 780.0], "object": label, **measurements}


def script_grasp_detections(api, detections):
    frames = iter(detections)
    api.locate_for_grasp = lambda object_name="box", reference=None, relation="on": next(frames)


def script_surface_detections(api, detections):
    frames = iter(detections)
    api.locate_for_place = lambda object_name="table", reference=None, relation="on": next(frames)
    # Seed the cache as a completed search-and-face pass would.
    api._last_surface = {"ok": True}


def surface_detection(front_x_mm, cy_mm=0.0, yaw_rad=0.0, long_mm=0.0, short_mm=0.0):
    return {
        "ok": True,
        "front_x_mm": front_x_mm,
        "center_mm": [front_x_mm + 100.0, cy_mm, 0.0],
        "surface_z_mm": 600.0,
        "yaw_rad": yaw_rad,
        "long_mm": long_mm,
        "short_mm": short_mm,
    }


def surface_edge_detection(
    front_x_mm,
    cy_mm=0.0,
    edge_normal=None,
    edge_quality=0.05,
    edge_len_mm=600.0,
    yaw_rad=0.0,
    long_mm=800.0,
    short_mm=500.0,
):
    detection = surface_detection(front_x_mm, cy_mm, yaw_rad, long_mm, short_mm)
    if edge_normal is not None:
        detection.update(
            edge_normal=list(edge_normal),
            edge_quality=edge_quality,
            edge_len_mm=edge_len_mm,
            edge_midpoint_mm=[front_x_mm, cy_mm],
        )
    return detection


class ServoDriveRecorder:
    """Record the order of continuous drive operations and keep stop results configurable."""

    def __init__(self, *, stop_result):
        self.ops = []
        self.start_calls = []
        self.drive_result = stop_result
        self._running = True

    def start_base_drive(self, *, k_fwd=None, fwd_max_m=None):
        self.start_calls.append({"k_fwd": k_fwd, "fwd_max_m": fwd_max_m})
        self.ops.append(("start", k_fwd, fwd_max_m))
        return "H"

    def base_drive_running(self, handle):
        return self._running

    def steer_base_drive(self, handle, bearing_rad):
        self.ops.append(("steer", round(float(bearing_rad), 4)))

    def hold_base_drive(self, handle):
        self.ops.append(("hold",))

    def stop_base_drive(self, handle):
        self.ops.append(("stop",))
        self._running = False
        return dict(self.drive_result)

    @property
    def steers(self):
        return [op[1] for op in self.ops if op[0] == "steer"]

    @property
    def n_holds(self):
        return sum(1 for op in self.ops if op[0] == "hold")

    @property
    def n_stops(self):
        return sum(1 for op in self.ops if op[0] == "stop")
