# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""VLM inventory parsing and box association (perception/inventory.py)."""

import pytest

from jiuwensymbiosis.perception.inventory import (
    associate,
    associate_regions,
    box_iou,
    coarse_position,
    detector_caption,
    parse_inventory,
)

W, H = 1280, 720


class TestParseInventory:
    def test_normalised_boxes_are_scaled_to_pixels(self):
        hints = parse_inventory('[{"name": "tape roll", "color": "yellow", "bbox_2d": [460, 283, 505, 516]}]', W, H)
        assert hints[0]["box"] == pytest.approx((588.8, 203.76, 646.4, 371.52))
        assert hints[0]["id"] == "o1"
        assert hints[0]["position"] == "middle center"

    def test_pixel_boxes_in_the_same_reply_are_kept_as_pixels(self):
        # Models occasionally mix conventions within one reply; judge per object.
        text = (
            '```json\n[{"name": "banana", "color": "yellow", "bbox_2d": [264, 0, 594, 158]},'
            ' {"name": "box", "color": "white", "bbox_2d": [936, 136, 1280, 720]}]\n```'
        )
        hints = parse_inventory(text, W, H)
        assert hints[0]["box"] == pytest.approx((337.92, 0.0, 760.32, 113.76))
        assert hints[1]["box"] == pytest.approx((936.0, 136.0, 1280.0, 720.0))

    def test_unusable_entries_are_dropped_and_ids_stay_dense(self):
        text = (
            '[{"name": "", "bbox_2d": [1, 2, 300, 400]}, {"name": "pen", "bbox_2d": "x"},'
            ' {"name": "cup", "bbox_2d": [10, 10, 10, 10]},'
            ' {"name": "mug", "color": "blue", "bbox_2d": [0, 0, 500, 500]}]'
        )
        hints = parse_inventory(text, W, H)
        assert [(h["id"], h["name"]) for h in hints] == [("o1", "mug")]

    def test_reply_without_a_json_array_is_an_error(self):
        with pytest.raises(ValueError):
            parse_inventory("I see a banana.", W, H)


class TestAssociate:
    def test_hint_takes_the_detection_it_overlaps_not_the_best_scored(self):
        # The "yellow tape" failure: label text cannot tell which box is which; overlap can.
        hints = parse_inventory(
            '[{"name": "banana", "bbox_2d": [265, 0, 592, 161]},'
            ' {"name": "yellow tape", "bbox_2d": [461, 282, 505, 515]}]',
            W,
            H,
        )
        detections = [
            {"box": [334, 1, 765, 118], "score": 0.82, "label": "banana . yellow tape"},
            {"box": [588, 201, 649, 373], "score": 0.67, "label": "banana . yellow tape"},
        ]
        assert associate(hints, detections) == {"o1": 0, "o2": 1}

    def test_one_detection_is_never_shared(self):
        hints = parse_inventory(
            '[{"name": "a", "bbox_2d": [0, 0, 500, 500]}, {"name": "b", "bbox_2d": [0, 0, 480, 480]}]', 1000, 1000
        )
        assert associate(hints, [{"box": [0, 0, 500, 500]}]) == {"o1": 0}

    def test_low_overlap_leaves_the_hint_unmatched(self):
        hints = parse_inventory('[{"name": "a", "bbox_2d": [0, 0, 100, 100]}]', 1000, 1000)
        assert associate(hints, [{"box": [80, 80, 300, 300]}]) == {}


def test_box_iou_and_caption():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    hints = parse_inventory(
        '[{"name": "Banana", "bbox_2d": [0, 0, 100, 100]}, {"name": "banana", "bbox_2d": [200, 0, 300, 100]},'
        ' {"name": "tape", "bbox_2d": [400, 0, 500, 100]}]',
        W,
        H,
    )
    assert detector_caption(hints) == "banana . tape"
    assert coarse_position((0, 0, 100, 100), W, H) == "top left"


@pytest.mark.parametrize(("width", "height"), [(640, 480), (1280, 720)])
def test_small_pixel_box_is_disambiguated_against_the_detector(width, height):
    box = [330, 210, 400, 260]
    hints = parse_inventory('[{"name": "pen", "bbox_2d": [330,210,400,260]}]', width, height)
    match = associate_regions(hints, [{"box": box}])["o1"]
    assert match.detection_index == 0
    assert match.box == tuple(box)


def test_ambiguous_units_do_not_select_either_physical_object():
    hints = parse_inventory('[{"name": "pen", "bbox_2d": [400, 300, 450, 350]}]', 640, 480)
    detections = [{"box": [400, 300, 450, 350]}, {"box": [256, 144, 288, 168]}]
    assert associate(hints, detections) == {}


def test_ambiguous_units_do_not_fall_back_to_another_object():
    hints = parse_inventory('[{"name":"pen","box":[0,0,500,500]},{"name":"box","box":[0,0,600,600]}]', 800, 800)
    detections = [{"box": [0, 0, 400, 400]}, {"box": [20, 20, 310, 310]}]

    assert associate(hints, detections) == {"o1": 0}
