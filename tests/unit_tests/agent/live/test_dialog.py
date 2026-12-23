# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise the live dialog's camera-to-plan-to-motion path with an in-memory body."""

import threading

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.agent.live import LiveDialog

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
