import math
import unittest

import numpy as np
import torch

from run_detection_pilot import first_exit, project_distribution, summarize
from analyze_detection_pilot import decisions_before_end


class DetectionPilotTest(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor([[.3, -.2, .8, -.4]], dtype=torch.float64)
        self.mask = torch.tensor([[True, False, True, False]])

    def test_projection_and_both_conditional_identities(self):
        s = project_distribution(self.logits, self.mask, .9)
        self.assertAlmostEqual(float(s["q"].sum()), 1.0, places=13)
        self.assertAlmostEqual(float((s["q"] * self.mask).sum()), .9, places=13)
        self.assertAlmostEqual(float((s["p"] * s["log_e"].exp()).sum()), 1.0, places=13)
        self.assertAlmostEqual(float((s["q"] * (-s["log_e"]).exp()).sum()), 1.0, places=13)
        self.assertAlmostEqual(float((s["q"] * s["log_e"]).sum()), float(s["cost"]), places=13)
        biased = torch.softmax(self.logits + self.mask * s["delta"][:, None], -1)
        torch.testing.assert_close(biased, s["q"], rtol=1e-12, atol=1e-12)

    def test_inactive_request_has_zero_evidence(self):
        s = project_distribution(self.logits, self.mask, .1)
        torch.testing.assert_close(s["p"], s["q"])
        self.assertEqual(float(s["cost"]), 0.0)
        self.assertTrue(bool((s["log_e"] == 0).all()))

    def test_temperature_is_applied_before_control(self):
        s = project_distribution(self.logits, self.mask, .9, temperature=.75)
        torch.testing.assert_close(s["p"], torch.softmax(self.logits / .75, -1))
        self.assertAlmostEqual(float((s["q"] * self.mask).sum()), .9, places=13)

    def test_feasible_alternative_has_greater_drift(self):
        s = project_distribution(self.logits, self.mask, .9)
        m = s["mass"][:, None]
        q = s["p"] * torch.where(self.mask, .95 / m, .05 / (1 - m))
        expected = s["cost"] + s["delta"] * .05
        torch.testing.assert_close((q * s["log_e"]).sum(-1), expected)
        self.assertLess(float((q * (-s["log_e"]).exp()).sum()), 1)

    def test_extreme_mass_is_not_clamped(self):
        s = project_distribution(torch.tensor([[-100.0, 0.0]]), torch.tensor([[True, False]]), .99)
        self.assertGreater(float(s["delta"]), 100)
        self.assertAlmostEqual(float(s["q"][0, 0]), .99, places=12)

    def test_invalid_target_and_tau(self):
        for tau in (0, 1, float("nan")):
            with self.assertRaises(ValueError):
                project_distribution(self.logits, self.mask, tau)
        with self.assertRaises(ValueError):
            project_distribution(self.logits, torch.ones_like(self.mask), .9)

    def test_first_crossing_and_censoring(self):
        scores = np.array([[0, 4, -4], [0, -4, 4], [0, .1, -.1]])
        decision, observed = first_exit(scores, .05, .05)
        np.testing.assert_array_equal(decision, [1, 0, -1])
        np.testing.assert_array_equal(observed, [2, 2, 3])

    def test_exact_boundary_counts(self):
        decision, _ = first_exit([[math.log(20)], [math.log(.05)]], .05, .05)
        np.testing.assert_array_equal(decision, [1, 0])

    def test_eos_censors_later_decisions_but_includes_eos_token(self):
        scores = np.array([[0., 4, 5], [0., -4, -5], [0., 0, 0]])
        decision, observed = decisions_before_end(scores, .05, .05, [1, 2, 2])
        np.testing.assert_array_equal(decision, [-1, 0, -1])
        np.testing.assert_array_equal(observed, [1, 2, 2])

    def test_summary_does_not_treat_undecided_as_negative(self):
        trace = dict(log_e=np.array([[4., 0], [-4., 0], [0., 0]]),
                     cost=np.ones((3, 2)), mass=np.full((3, 2), .5), target_hit=np.ones((3, 2)))
        result = summarize(trace, "qstar", .05, .05)
        self.assertEqual(result["correct_count"], 1)
        self.assertEqual(result["wrong_count"], 1)
        self.assertEqual(result["undecided_count"], 1)
        self.assertAlmostEqual(result["mean_observed_tokens"], 4 / 3)


if __name__ == "__main__":
    unittest.main()
