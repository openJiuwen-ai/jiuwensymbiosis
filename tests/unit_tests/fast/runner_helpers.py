"""A recording arm and action index shared by Fast runner tests."""

import types


class _FakeApi:
    """Records arm calls; returns canned detections."""

    def __init__(self, objects, fail_goto_at=None):
        self.calls = []
        self.objects = objects
        self.fail_goto_at = fail_goto_at  # raise on the Nth goto (1-based) if set
        self._n_goto = 0

    def home(self):
        self.calls.append(("home",))

    def goto_xyzr(self, x, y, z, r=None, orientation_policy="top_down"):
        self._n_goto += 1
        if self.fail_goto_at is not None and self._n_goto == self.fail_goto_at:
            raise RuntimeError("EXCEEDS_LIMIT")
        self.calls.append(("goto", round(x, 1), round(y, 1), round(z, 1)))

    def open_gripper(self):
        self.calls.append(("open",))
        return {"ok": True}

    def close_gripper(self):
        self.calls.append(("close",))
        return {"ok": True, "grasp_confirmed": True}

    def get_grasp_info_simple(self, object_name):
        return self.objects.get(object_name, {"ok": False, "reason": "not_found"})


def _session(api):
    return types.SimpleNamespace(api=api, env=None)


def _index(api):
    return {
        "home": api.home,
        "goto_xyzr": api.goto_xyzr,
        "open_gripper": api.open_gripper,
        "close_gripper": api.close_gripper,
        "get_grasp_info_simple": api.get_grasp_info_simple,
    }


_GRASP_OBJ = {"box": {"ok": True, "position": [250.0, 90.0, 70.0], "grasp_z": 50.0, "place_z": 80.0, "score": 0.9}}
