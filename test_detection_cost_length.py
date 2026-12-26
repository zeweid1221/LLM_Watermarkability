import unittest

import numpy as np

from analyze_detection_cost_length import crossing_times, paired_stats


class CostLengthTests(unittest.TestCase):
    def test_last_token_crossing_is_not_censoring(self):
        reached, times = crossing_times([[0, 1, 2], [0, 1, 1.9]], 2)
        np.testing.assert_array_equal(reached, [True, False])
        np.testing.assert_array_equal(times, [3, 3])

    def test_eos_included_later_crossings_excluded(self):
        reached, times = crossing_times([[0, 2, 3], [0, 1, 3]], 2, [2, 2])
        np.testing.assert_array_equal(reached, [True, False])
        np.testing.assert_array_equal(times, [2, 2])

    def test_nonmonotone_cost_rejected(self):
        with self.assertRaises(ValueError):
            crossing_times([[0, 2, 1]], 2)

    def test_signed_and_absolute_errors(self):
        result = paired_stats([2, 4, 6], [1, 6, 6])
        self.assertEqual(result["paired_n"], 3)
        self.assertAlmostEqual(result["mean_TC_minus_T"], 1 / 3)
        self.assertEqual(result["mean_abs_error"], 1)


if __name__ == "__main__":
    unittest.main()
