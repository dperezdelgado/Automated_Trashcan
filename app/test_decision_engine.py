"""Expanded tests for the Smart Trashcan decision engine.

Run from the project root:
    py -3.14 .\app\test_decision_engine.py

These tests preserve the current routing rules; they do not change model
thresholds, matching thresholds, or sorting behavior.
"""
import unittest
from types import SimpleNamespace

from decision_engine import (
    BATTERY_CLASSES,
    GENERAL_CLASSES,
    choose_destination,
    classify_objects,
)


class Box:
    def __init__(self, class_id, confidence, xyxy):
        self.cls = [SimpleNamespace(item=lambda: class_id)]
        self.conf = [SimpleNamespace(item=lambda: confidence)]
        self.xyxy = [SimpleNamespace(tolist=lambda: xyxy)]


class Result:
    def __init__(self, boxes=None):
        self.boxes = boxes if boxes is not None else []


def general(class_id, confidence=0.90, xyxy=(10, 10, 100, 100)):
    return Box(class_id, confidence, list(xyxy))


def battery(class_id, confidence=0.90, xyxy=(10, 10, 100, 100)):
    return Box(class_id, confidence, list(xyxy))


class DecisionEngineTests(unittest.TestCase):
    def test_all_general_classes_have_expected_destinations(self):
        expected = {
            0: "Recycling",  # plastic
            1: "Recycling",  # paper
            2: "Recycling",  # cardboard
            3: "Recycling",  # metal
            4: "Recycling",  # glass
            5: "Trash",       # organic
            6: "Manual Review",  # battery requires second-model confirmation
            7: "Trash",       # e_waste
            8: "Trash",       # cloth
            9: "Trash",       # other_waste
        }
        self.assertEqual(set(GENERAL_CLASSES), set(expected))
        for class_id, destination in expected.items():
            with self.subTest(class_id=class_id, label=GENERAL_CLASSES[class_id]):
                result = classify_objects(
                    Result([general(class_id)]), Result([])
                )
                self.assertEqual(result[0]["destination"], destination)

    def test_choose_destination_fallbacks(self):
        self.assertEqual(choose_destination("plastic"), "Recycling")
        self.assertEqual(choose_destination("organic"), "Trash")
        self.assertEqual(choose_destination("battery"), "Battery Collection")
        self.assertEqual(choose_destination("unknown"), "Manual Review")

    def test_battery_class_names_and_order(self):
        self.assertEqual(
            BATTERY_CLASSES,
            {0: "cylindric", 1: "pouch", 2: "prismatic"},
        )

    def test_each_battery_subtype_can_be_confirmed(self):
        for class_id, subtype in BATTERY_CLASSES.items():
            with self.subTest(subtype=subtype):
                result = classify_objects(
                    Result([general(6, 0.95)]),
                    Result([battery(class_id, 0.92)]),
                )
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]["destination"], "Battery Collection")
                self.assertEqual(result[0]["subtype"], subtype)

    def test_both_models_confirm_battery(self):
        result = classify_objects(
            Result([general(6, 0.95)]),
            Result([battery(1, 0.92)]),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["destination"], "Battery Collection")
        self.assertEqual(result[0]["status"], "Both models confirmed battery")

    def test_general_battery_without_battery_confirmation_goes_to_review(self):
        result = classify_objects(Result([general(6, 0.91)]), Result([]))
        self.assertEqual(result[0]["destination"], "Manual Review")

    def test_battery_model_only_goes_to_review(self):
        result = classify_objects(Result([]), Result([battery(1, 0.90)]))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["destination"], "Manual Review")

    def test_non_battery_general_class_conflicting_with_battery_goes_to_review(self):
        result = classify_objects(
            Result([general(0, 0.95)]),
            Result([battery(0, 0.88)]),
        )
        self.assertEqual(result[0]["destination"], "Manual Review")

    def test_general_confidence_below_threshold_goes_to_review(self):
        result = classify_objects(
            Result([general(0, 0.499)]), Result([])
        )
        self.assertEqual(result[0]["destination"], "Manual Review")

    def test_general_confidence_exactly_at_threshold_is_accepted(self):
        result = classify_objects(
            Result([general(0, 0.50)]), Result([])
        )
        self.assertEqual(result[0]["destination"], "Recycling")

    def test_general_confidence_above_threshold_is_accepted(self):
        result = classify_objects(
            Result([general(0, 0.501)]), Result([])
        )
        self.assertEqual(result[0]["destination"], "Recycling")

    def test_battery_confidence_below_threshold_goes_to_review(self):
        result = classify_objects(
            Result([general(6, 0.95)]),
            Result([battery(0, 0.499)]),
        )
        self.assertEqual(result[0]["destination"], "Manual Review")

    def test_battery_confidence_exactly_at_threshold_is_accepted(self):
        result = classify_objects(
            Result([general(6, 0.50)]),
            Result([battery(0, 0.50)]),
        )
        self.assertEqual(result[0]["destination"], "Battery Collection")

    def test_battery_confidence_above_threshold_is_accepted(self):
        result = classify_objects(
            Result([general(6, 0.80)]),
            Result([battery(0, 0.80)]),
        )
        self.assertEqual(result[0]["destination"], "Battery Collection")

    def test_non_overlapping_battery_detection_is_not_matched(self):
        result = classify_objects(
            Result([general(1, 0.90, (0, 0, 40, 40))]),
            Result([battery(2, 0.90, (200, 200, 240, 240))]),
        )
        self.assertEqual(len(result), 2)
        destinations = sorted(item["destination"] for item in result)
        self.assertEqual(destinations, ["Manual Review", "Recycling"])

    def test_multiple_distinct_batteries_are_kept_separate(self):
        result = classify_objects(
            Result([
                general(6, 0.95, (0, 0, 50, 50)),
                general(6, 0.94, (100, 100, 150, 150)),
            ]),
            Result([
                battery(0, 0.93, (0, 0, 50, 50)),
                battery(2, 0.92, (100, 100, 150, 150)),
            ]),
        )
        self.assertEqual(len(result), 2)
        self.assertTrue(
            all(item["destination"] == "Battery Collection" for item in result)
        )
        self.assertEqual(
            {item["subtype"] for item in result},
            {"cylindric", "prismatic"},
        )

    def test_duplicate_general_boxes_are_suppressed(self):
        result = classify_objects(
            Result([
                general(0, 0.95, (10, 10, 100, 100)),
                general(0, 0.80, (12, 12, 98, 98)),
            ]),
            Result([]),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["destination"], "Recycling")

    def test_duplicate_battery_boxes_are_suppressed(self):
        result = classify_objects(
            Result([general(6, 0.95)]),
            Result([
                battery(1, 0.95, (10, 10, 100, 100)),
                battery(1, 0.80, (12, 12, 98, 98)),
            ]),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["destination"], "Battery Collection")

    def test_paper_false_battery_detection_never_routes_to_battery_collection(self):
        result = classify_objects(
            Result([general(1, 0.85)]),
            Result([
                battery(2, 0.755),
                battery(2, 0.716, (12, 12, 98, 98)),
            ]),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["destination"], "Manual Review")

    def test_object_ids_are_sequential(self):
        result = classify_objects(
            Result([
                general(0, 0.90, (0, 0, 40, 40)),
                general(3, 0.91, (100, 100, 140, 140)),
            ]),
            Result([]),
        )
        self.assertEqual(
            [item["object_id"] for item in result], [1, 2]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
