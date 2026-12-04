# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Deliver a browser event to one workbench control through its NiceGUI client."""

import json


def dispatch_event(element, event_type: str, *args) -> None:
    listeners = [item for item in element._event_listeners.values() if item.type.split(".")[0] == event_type]
    assert len(listeners) == 1, f"expected one {event_type} listener on {element.tag}, found {len(listeners)}"
    element.client.handle_event(
        {"id": element.id, "listener_id": listeners[0].id, "args": [json.dumps(arg) for arg in args]}
    )
