"""Offline regression checks. No serial connection or robot driver is used."""
from pathlib import Path
import unittest
import numpy as np
from run import build_paths, check_bounds

CLOCK = str(Path(__file__).resolve().parent / "media" / "clock.png")


class PlanningTest(unittest.TestCase):
    def test_clock_paths(self):
        distances = []
        for outline in (False, True):
            strokes = build_paths(CLOCK, 100, 200, 0, 0, False, 2, 80, outline, 4)
            self.assertTrue(strokes)
            check_bounds(strokes)
            distance = 0.0
            for stroke in strokes:
                self.assertGreaterEqual(len(stroke), 2)
                self.assertTrue(np.isfinite(stroke).all())
                distance += np.linalg.norm(np.diff(stroke, axis=0), axis=1).sum()
            distances.append(distance)
            mode = "outline" if outline else "centre line"
            print(f"{mode}: {len(strokes)} strokes, {distance:.0f} mm")
        self.assertGreater(distances[0], 0)
        self.assertLess(distances[0], distances[1])

    def test_rejects_out_of_bounds(self):
        with self.assertRaises(ValueError):
            check_bounds([np.array([[200, 0], [300, 0]])])


if __name__ == "__main__":
    unittest.main()
