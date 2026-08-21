import unittest

import numpy as np

from scripts.vla.compute_norm_stats import _statistics


class NormStatsTest(unittest.TestCase):
    def test_weighted_statistics_follow_sampler_probability(self):
        values = np.asarray([[0.0], [0.0], [10.0], [20.0]], dtype=np.float64)
        weights = np.asarray([0.125, 0.125, 0.25, 0.5], dtype=np.float64)

        stats = _statistics(values, weights)

        self.assertAlmostEqual(stats["mean"][0], 12.5)
        self.assertAlmostEqual(stats["std"][0], np.sqrt(68.75))

    def test_weight_validation_rejects_nonpositive_values(self):
        with self.assertRaisesRegex(ValueError, "finite, positive"):
            _statistics(np.asarray([[1.0], [2.0]]), np.asarray([1.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
