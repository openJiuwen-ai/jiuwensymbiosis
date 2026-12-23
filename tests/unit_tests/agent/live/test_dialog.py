# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise the live dialog's camera-to-plan-to-motion path with an in-memory body."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.agent.live import LiveDialog, SceneObject

from .fakes import FakeJev, make_session, wait_until


def test_a_sentence_uses_the_camera_inventory_and_the_executor_places_its_target(live_config):
    session = make_session()
    token = CancelToken()
    ready, placed = threading.Event(), threading.Event()
    events = []
    outcomes = []
    message = "把香蕉放进盒子"

    class Decision(FakeJev):
        closed = False

        def noul(self, state, instructions):
            return float(instructions == "Could other objects on the table be put into the box (o2)?")

        def close(self):
            self.closed = True

    class Cloud:
        closed = False

        def complete(self, _prompt, *, image_uri=None, max_tokens=600):
            if image_uri is not None:
                return '[{"name":"banana","box":[300,300,450,450]},{"name":"box","box":[650,200,950,600]}]'
            return '{"ids":["o1"],"ordered":false}'

        def close(self):
            self.closed = True

    def emit(tag, data):
        events.append((tag, data))
        if tag == "live_done":
            placed.set()

    decision = Decision(ops={message: "replace"}, firsts={message: ("o1", {"o1": 0.95})})
    cloud = Cloud()
    dialog = LiveDialog(session, live_config, ModelSpec(), emit=emit, token=token, jev=decision, cloud=cloud)

    def run():
        try:
            dialog.run(on_ready=ready.set)
        except RunCancelled:
            outcomes.append("cancelled")

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert ready.wait(2)
        assert wait_until(lambda: dialog.belief.view.destination == "o2")
        dialog.submit(message)
        assert placed.wait(5)
        assert [name for name, _ in session.api.events] == ["open", "close", "open"]
        assert any(tag == "live_decision" and data["op"] == "replace" for tag, data in events)
    finally:
        token.set()
        worker.join(2)
    assert not worker.is_alive() and outcomes == ["cancelled"]
    assert decision.closed and cloud.closed


def test_instruction_waiting_on_a_failed_observation_cannot_use_the_old_coordinates(live_config):
    entered, release = threading.Event(), threading.Event()
    session = make_session()
    token = CancelToken()
    message = "把香蕉入盒"
    decision = FakeJev(ops={message: "replace"}, firsts={message: ("o1", {"o1": 0.9})})
    decision.close = lambda: None
    events = []

    def failed_look(_describe):
        entered.set()
        if not release.wait(2):
            raise RuntimeError("test did not release observation")
        raise RuntimeError("camera disconnected")

    session.api.locate_inventory = failed_look
    dialog = LiveDialog(
        session,
        live_config,
        ModelSpec(),
        emit=lambda tag, data: events.append((tag, data)),
        token=token,
        jev=decision,
        cloud=SimpleNamespace(close=lambda: None),
    )
    dialog.belief.update(scene=_OLD_SCENE, destination="o2", perception_needed=True)
    with _running_dialog(dialog, token, release):
        assert entered.wait(2)
        dialog.submit(message)
        assert wait_until(lambda: dialog.belief.view.message_seq == 1)
        release.set()
        assert wait_until(lambda: ("live_error", {"error": "没能看清桌面，无法执行这条指令"}) in events)
        assert not dialog.belief.view.scene
        assert not dialog.belief.view.targets
        assert not session.arm.commands


def test_cancel_during_reidentification_does_not_restore_failed_targets(live_config):
    comparing, release = threading.Event(), threading.Event()
    session = make_session()
    token = CancelToken()
    message = "取消"
    events = []

    class Decision(FakeJev):
        def noul(self, state, instructions):
            return float("put into the box" in instructions)

        def choice(self, state, instructions, criteria):
            if instructions.startswith("Which object on the table now"):
                comparing.set()
                if not release.wait(2):
                    raise RuntimeError("test did not release reidentification")
                return "o1", {"o1": 0.99}
            return super().choice(state, instructions, criteria)

        def close(self):
            pass

    class Cloud:
        def complete(self, _prompt, **_options):
            return '[{"name":"banana","box":[300,300,450,450]},{"name":"box","box":[650,200,950,600]}]'

        def close(self):
            pass

    dialog = LiveDialog(
        session,
        live_config,
        ModelSpec(),
        emit=lambda tag, data: events.append((tag, data)),
        token=token,
        jev=Decision(ops={message: "cancel"}),
        cloud=Cloud(),
    )
    dialog.belief.update(
        scene=_OLD_SCENE,
        destination="o2",
        containers=frozenset({"o2"}),
        failed=frozenset({"o1"}),
        targets=("o1",),
        perception_needed=True,
    )
    with _running_dialog(dialog, token, release):
        assert comparing.wait(2)
        dialog.submit(message)
        assert wait_until(lambda: any(tag == "live_decision" and data["op"] == "cancel" for tag, data in events))
        release.set()
        assert wait_until(lambda: any(tag == "live_scene" for tag, _ in events))
        assert dialog.belief.view.scene
        assert not dialog.belief.view.targets
        assert not any(tag == "live_plan" for tag, _ in events)
        assert not session.arm.commands


_OLD_SCENE = (
    SceneObject("o1", "banana", "", "middle center", grasp=(330, 60, 40)),
    SceneObject("o2", "box", "", "middle right", place=(360, -150, 190)),
)


@contextmanager
def _running_dialog(dialog, token, release):
    cancelled = threading.Event()

    def run():
        try:
            dialog.run(on_ready=lambda: None)
        except RunCancelled:
            cancelled.set()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        yield
    finally:
        token.set()
        release.set()
        worker.join(2)
        assert not worker.is_alive() and cancelled.is_set()
