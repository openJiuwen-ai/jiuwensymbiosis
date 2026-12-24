# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Decision rules (Decider) and the systemone client's failure surface (JevClient)."""

from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.live import Decider, JevClient, SceneObject
from jiuwensymbiosis.errors import InferenceServiceError

from .fakes import FakeJev

SCENE = [SceneObject("o1", "banana", "yellow", "top center"), SceneObject("o3", "tape", "yellow", "middle center")]


def _decider(best, probabilities):
    return Decider(FakeJev(ops={}, firsts={"m": (best, probabilities)}))


def test_the_current_object_is_kept_while_it_keeps_a_real_share():
    first = _decider("o1", {"o1": 0.8, "o3": 0.15, "none": 0.05}).first_target(SCENE, "o3", "m", "replace")
    assert (first.kind, first.target) == ("keep", "o3")


def test_the_arm_turns_when_the_current_object_lost_its_share():
    first = _decider("o1", {"o1": 0.95, "o3": 0.01}).first_target(SCENE, "o3", "m", "replace")
    assert (first.kind, first.target) == ("go", "o1")


@pytest.mark.parametrize(("current", "expected"), [("o3", ("keep", "o3")), (None, ("go", "o1"))])
def test_all_keeps_the_current_object_or_takes_the_most_likely(current, expected):
    first = _decider("all", {"all": 0.7, "o1": 0.2, "o3": 0.1}).first_target(SCENE, current, "m", "replace")
    assert (first.kind, first.target) == expected


def test_all_winning_for_a_kind_the_object_in_hand_is_not_does_not_keep_it():
    # Bench: "先把笔捡到盒子里吧" with two pens on the table and a banana in hand.
    first = _decider("all", {"all": 0.894, "o1": 0.062, "o3": 0.002}).first_target(SCENE, "o3", "m", "replace")
    assert (first.kind, first.target) == ("go", "o1")


@pytest.mark.parametrize(("p_none", "confident"), [(0.9, True), (0.3, False)])
def test_only_a_confident_none_counts_as_missing_from_the_scene(p_none, confident):
    decider = _decider("none", {"none": p_none})
    first = decider.first_target(SCENE, None, "m", "replace")
    assert first.kind == "none" and decider.none_is_confident(first) is confident


def test_the_scene_is_described_by_generic_attributes_only():
    jev = FakeJev(ops={}, firsts={"m": ("o1", {"o1": 1.0})})
    Decider(jev).first_target(SCENE, None, "m", "replace")
    state, _question, criteria = jev.asked[0]
    assert "o1: yellow banana, top center" in state
    assert set(criteria) == {"o1", "o3", "all", "none"}


def test_an_object_is_offered_by_its_kind_with_the_cameras_colour_after_it():
    # 2026-12-02: offered as "the purple roll of tape", the user's "black tape" read as nothing on the table.
    jev = FakeJev(ops={}, firsts={"m": ("o1", {"o1": 1.0})})
    scene = [SceneObject("o1", "purple roll of tape", "purple", "middle center"), SceneObject("o2", "pen", "", "top")]
    Decider(jev).first_target(scene, None, "m", "replace")
    _state, _question, criteria = jev.asked[0]
    assert criteria["o1"] == "the roll of tape (purple), middle center"
    assert criteria["o2"] == "the pen, top"


def _client(handler):
    return JevClient("http://decision.test", "m", transport=httpx.MockTransport(handler))


def test_an_option_the_request_did_not_offer_is_a_protocol_error():
    client = _client(lambda req: httpx.Response(200, json={"answers": {"q": {"choice": "zzz", "probabilities": {}}}}))
    with pytest.raises(InferenceServiceError) as err:
        client.choice("s", "q", {"a": "A"})
    assert err.value.code == "inference_protocol_error"


@pytest.mark.parametrize(
    "handler",
    [
        lambda req: httpx.Response(503, text="busy"),
        lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused")),
        lambda req: httpx.Response(200, json={"unexpected": True}),
    ],
)
def test_service_failures_raise_instead_of_returning_an_answer(handler):
    with pytest.raises(InferenceServiceError):
        _client(handler).noul("s", "q")


def test_a_question_is_one_systemone_request():
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path, json.loads(req.content)))
        return httpx.Response(200, json={"answers": {"q": {"choice": "b", "probabilities": {"a": 0.2, "b": 0.8}}}})

    client = JevClient("http://decision.test/", "m", transport=httpx.MockTransport(handler))
    assert client.choice("st", "which?", {"a": "A", "b": "B"}) == ("b", {"a": 0.2, "b": 0.8})
    question = {"type": "choice", "instructions": "which?", "criteria": {"a": "A", "b": "B"}}
    assert seen == [("POST", "/v1/systemone", {"model": "m", "state": "st", "questions": {"q": question}})]


def _in_thread(call, outcomes):
    def run():
        try:
            outcomes.append(call())
        except Exception as exc:  # the outcome under test
            outcomes.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_ending_the_run_cancels_a_decision_request_in_flight():
    entered, token, outcomes = threading.Event(), CancelToken(), []

    async def handle(req):
        entered.set()
        await asyncio.sleep(30)

    client = JevClient(
        "http://decision.test", "m", timeout_s=30.0, cancel_token=token, transport=httpx.MockTransport(handle)
    )
    try:
        thread = _in_thread(lambda: client.noul("s", "q"), outcomes)
        assert entered.wait(2)
        token.set()
        thread.join(1.0)
        assert not thread.is_alive() and isinstance(outcomes[0], RunCancelled)
        assert token.wait_for_idle(2)  # the request itself was cancelled, not only the wait for it
    finally:
        client.close()


def test_concurrent_questions_wait_their_turn_instead_of_failing_busy():
    # The arbiter, the look (containers, robot parts) and the heartbeat share one client.
    async def handle(req):
        await asyncio.sleep(0.05)
        return httpx.Response(200, json={"answers": {"q": {"noul": 0.25}}})

    client = JevClient("http://decision.test", "m", transport=httpx.MockTransport(handle))
    outcomes: list = []
    try:
        threads = [_in_thread(lambda: client.noul("s", "q"), outcomes) for _ in range(3)]
        for thread in threads:
            thread.join(2.0)
        assert outcomes == [0.25, 0.25, 0.25]
    finally:
        client.close()


def test_the_heartbeat_ends_quietly_with_the_run():
    hits, token = [], CancelToken()
    token.set()
    client = JevClient(
        "http://decision.test",
        "m",
        cancel_token=token,
        transport=httpx.MockTransport(lambda req: hits.append(1) or httpx.Response(200, json={})),
    )
    client.ping(idle_s=0.0)
    assert not hits


def test_the_heartbeat_stays_quiet_right_after_a_real_request():
    hits = []
    client = _client(lambda req: hits.append(1) or httpx.Response(200, json={"answers": {"q": {"noul": 0.5}}}))
    client.noul("s", "q")
    client.ping(idle_s=10.0)
    assert len(hits) == 1
    client.ping(idle_s=0.0)
    assert len(hits) == 2


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (("o3", {"o3": 0.93, "none": 0.07}), "o3"),
        (("o3", {"o3": 0.55, "none": 0.45}), None),
        (("none", {"none": 0.9}), None),
    ],
)
def test_an_object_of_an_earlier_look_is_recognised_only_with_confidence(answer, expected):
    # A wrong match would put another object into the destination; a missed one is only given up.
    earlier = SceneObject("o1", "tape", "yellow", "bottom right")
    decider = Decider(FakeJev(ops={}, same={"yellow tape": answer}))
    assert decider.same_object(SCENE, earlier) == expected


def test_a_thing_judged_a_container_that_can_hold_nothing_on_the_table_is_no_destination():
    # Bench 2026-11-12: the wrist camera named a pink charger "pink box"; seen whole, 56 x 27 mm,
    # it was the only container and the arm carried its banana there.
    from jiuwensymbiosis.agent.live.decide import can_hold

    banana = SceneObject("o1", "banana", "yellow", "", extent_mm=(153.6, 59.4, 34.9))
    charger = SceneObject("o3", "box", "pink", "", extent_mm=(56.4, 26.8, 38.8))
    box = SceneObject("o4", "box", "brown", "", extent_mm=(207.6, 155.2, 66.2))
    part = SceneObject("o5", "box", "brown", "", extent_mm=(174.4, 6.6, 34.4), cut_edges=frozenset({"left"}))
    scene, containers = [banana, charger, box, part], {"o3", "o4", "o5"}
    assert not can_hold(charger, scene, containers)
    assert can_hold(box, scene, containers)
    assert can_hold(part, scene, containers)  # seen in part: its size is not known
    assert Decider(FakeJev(ops={}, destination="o3")).destination([banana, charger], {"o3"}) is None
