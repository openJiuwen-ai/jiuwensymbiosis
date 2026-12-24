# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Whole-frame object inventory from a vision-language model, grounded on detector masks.

A VLM names every object in one frame (name / colour / box); an open-vocabulary detector
segments the same frame with all names in one caption. Associating the two by box overlap
— never by label text — is what keeps a colour word from pulling a detection onto the
wrong object ("yellow tape" grounded on a banana). Body-agnostic: an adapter grabs the
frame and projects the matched masks with its own geometry.

See ``design/live-dialog.md`` §4.1.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any, NamedTuple, NotRequired, TypedDict

from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "INVENTORY_PROMPT",
    "ROBOT_FINGER",
    "RegionHint",
    "associate",
    "associate_regions",
    "box_bounds",
    "box_iou",
    "coarse_position",
    "detector_caption",
    "parse_inventory",
]

# Asks for 0-1000 normalised boxes: the convention Qwen-VL and DeepSeek-VL models
# follow anyway (they return normalised coordinates even when asked for pixels).
#
# The gripper fingers are LISTED under a fixed name (``ROBOT_FINGER``) so callers can drop them,
# rather than asked to be left out: told to ignore them, the model still listed the open right
# finger in the frame's corner as a "black box" (3/3 on the bench frame); asked to name them, it
# labelled both fingers every time on that frame and on five others, open and closed (18/18),
# with every real object still listed.
ROBOT_FINGER = "robot gripper finger"
INVENTORY_PROMPT = (
    "You are the eyes of a robot arm looking down at a table through a camera on its wrist. The robot's own two "
    "gripper fingers are always in view: dark shapes rising from the bottom edge of the image (in the bottom "
    "corners when the gripper is open, near the bottom centre when it is closed). List them too, each with the "
    f'name "{ROBOT_FINGER}", so they can be told apart from objects. Then list every separate physical object '
    "on the table, including containers such as boxes, bowls or trays even if they are only partly visible at the "
    "image edge. List each object once: the walls, inside, rim, shadow or dark side of a container are part of that "
    "container. Do not list shadows, reflections, light spots, stains, or the table cloth. For each entry output "
    '{"name": a short everyday English noun phrase an object detector understands (e.g. "box", not its role), '
    '"color": its main colour(s), "bbox_2d": [x1, y1, x2, y2] normalised to 0-1000}. Answer with a JSON array only.'
)

Box = tuple[float, float, float, float]


class RegionHint(TypedDict):
    """One object the VLM reported, in pixel coordinates of the frame it saw."""

    id: str
    name: str
    color: str
    box: Box
    position: str
    alternate_box: NotRequired[Box]
    clipped_pixel_box: NotRequired[Box]  # an out-of-frame pixel interpretation needs detector evidence


def parse_inventory(text: str, width: int, height: int) -> list[RegionHint]:
    """Parse a VLM inventory reply into region hints with pixel boxes.

    The prompt requests 0–1000 boxes. Where the reported numbers can also be pixels,
    keep both interpretations for association with the same-frame detector. A clipped
    pixel alternative can be matched but does not make an unmatched hint ambiguous.
    Entries without a usable name or box are dropped and logged.
    """
    if width <= 0 or height <= 0:
        raise ValueError("frame size must be positive")
    match = re.search(r"\[.*\]", text or "", re.S)
    if match is None:
        raise ValueError("inventory reply contains no JSON array")
    raw = json.loads(match.group(0))
    if not isinstance(raw, list):
        raise ValueError("inventory reply is not a JSON array")
    hints: list[RegionHint] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        raw_box = _coordinates(item.get("bbox_2d") or item.get("bbox") or item.get("box"))
        if not name or raw_box is None:
            logger.debug("[inventory] dropped unusable entry: %r", item)
            continue
        pixels = _clipped_box(raw_box, width, height)
        scaled = None
        if max(raw_box) <= 1000:
            left, top, right, bottom = raw_box
            scaled = _clipped_box(
                (left * width / 1000, top * height / 1000, right * width / 1000, bottom * height / 1000), width, height
            )
        box = scaled if scaled is not None else pixels
        if box is None:
            logger.debug("[inventory] dropped degenerate box for %s", name)
            continue
        hint: RegionHint = {
            "id": f"o{len(hints) + 1}",
            "name": name,
            "color": str(item.get("color") or "").strip(),
            "box": box,
            "position": coarse_position(box, width, height),
        }
        if pixels is not None and pixels != box:
            left, top, right, bottom = raw_box
            fits_width = 0 <= min(left, right) and max(left, right) <= width
            fits_height = 0 <= min(top, bottom) and max(top, bottom) <= height
            if fits_width and fits_height:
                hint["alternate_box"] = pixels
            else:
                hint["clipped_pixel_box"] = pixels
        hints.append(hint)
    return hints


def _coordinates(value: Any) -> Box | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    return x1, y1, x2, y2


def _clipped_box(box: Box, width: int, height: int) -> Box | None:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((min(max(x1, 0.0), width), min(max(x2, 0.0), width)))
    y1, y2 = sorted((min(max(y1, 0.0), height), min(max(y2, 0.0), height)))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return x1, y1, x2, y2


def coarse_position(box: Box, width: int, height: int) -> str:
    """Box centre as words in image coordinates (not necessarily the user's left/right)."""
    cx = (box[0] + box[2]) / 2.0 / width
    cy = (box[1] + box[3]) / 2.0 / height
    horizontal = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    vertical = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")
    return f"{vertical} {horizontal}"


def detector_caption(hints: Sequence[RegionHint]) -> str:
    """One open-vocabulary caption naming every hinted object once."""
    names = list(dict.fromkeys(h["name"].lower() for h in hints))
    return " . ".join(names)


def box_bounds(a: Box, b: Sequence[float]) -> Box:
    """The outer bounds of both boxes, in the same pixel frame."""
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two xyxy boxes (0 when either is degenerate)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class RegionMatch(NamedTuple):
    """A detection and the resolved hint box."""

    detection_index: int
    box: Box


def associate(
    hints: Sequence[RegionHint],
    detections: Sequence[dict[str, Any]],
    *,
    min_iou: float = 0.3,
) -> dict[str, int]:
    """Match each hint to at most one detection in the same pixel frame."""
    matches = associate_regions(hints, detections, min_iou=min_iou)
    return {hint_id: match.detection_index for hint_id, match in matches.items()}


def associate_regions(
    hints: Sequence[RegionHint],
    detections: Sequence[dict[str, Any]],
    *,
    min_iou: float = 0.3,
) -> dict[str, RegionMatch]:
    """Match by IoU, keeping the coordinate interpretation used by the assignment."""
    detector_boxes = []
    for index, detection in enumerate(detections):
        box = _coordinates(detection.get("box"))
        if box is not None:
            detector_boxes.append((index, box))
    pairs: list[tuple[float, str, RegionMatch]] = []
    for hint in hints:
        box = hint["box"]
        scores = [(box_iou(box, det), index) for index, det in detector_boxes]
        alternate_box = hint.get("alternate_box") or hint.get("clipped_pixel_box")
        if alternate_box is not None:
            alternate = [(box_iou(alternate_box, det), index) for index, det in detector_boxes]
            best_primary = max(scores, default=(0.0, -1))
            best_alternate = max(alternate, default=(0.0, -1))
            if best_alternate[0] > best_primary[0]:
                box = alternate_box
                scores = alternate
            if detector_boxes and min(best_primary[0], best_alternate[0]) >= min_iou:
                if best_primary[1] != best_alternate[1]:
                    logger.debug("[inventory] ambiguous box units for %s", hint["id"])
                    continue
                # Both interpretations support this detection. Restrict the assignment
                # to it and keep the coordinate interpretation with stronger overlap.
                scores = [max(best_primary, best_alternate)]
        pairs.extend((overlap, hint["id"], RegionMatch(index, box)) for overlap, index in scores if overlap >= min_iou)
    matched: dict[str, RegionMatch] = {}
    used: set[int] = set()
    for _, hint_id, match in sorted(pairs, key=lambda pair: -pair[0]):
        if hint_id in matched or match.detection_index in used:
            continue
        matched[hint_id] = match
        used.add(match.detection_index)
    return matched
