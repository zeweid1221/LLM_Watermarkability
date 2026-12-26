import unittest
import numpy as np
import torch

from run_detection_full import KEY, ROOT, RULES, Requests, binary_terms
from run_detection_pilot import project_distribution
from targets import Partition, TargetRegistry, RULE_IDS, kgw_row_seed, make_rule_schedule, stable_seed
from analyze_detection_full import confidence, evaluate, increments


class FullDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partition = Partition.load(ROOT / "assets/atomic16/opt-125m-lfqa5000-v1")
        cls.vocab_size = int(cls.partition.metadata["tokenizer_vocab_size"])
        cls.requests = Requests(cls.partition, cls.vocab_size, torch.device("cpu"), 512, 4)
        cls.registry = TargetRegistry(cls.partition, [KEY], torch.zeros(cls.partition.vocab_size, 1))

    def test_atom_targets_match_original_registry(self):
        generated = np.random.default_rng(42).integers(0, self.vocab_size, size=(4, 512))
        for step in (0, 1, 2, 7, 95, 511):
            selected = self.requests.selectors(RULES, list(range(4)), step, generated)
            for j, rule in enumerate(RULES):
                seeds = [kgw_row_seed(x[:step], key=KEY, seed_count=1, seed_offset=3779) for x in generated]
                expected = self.registry.mixed_masks(torch.zeros(4, dtype=torch.long),
                    torch.tensor(self.requests.codes[rule][:, step].astype(np.int64)),
                    torch.full((4,), RULE_IDS[rule]), torch.tensor(seeds), device=torch.device("cpu"))[:, :self.vocab_size]
                actual = selected[:, j].index_select(1, self.requests.group_ids)
                self.assertTrue(torch.equal(actual, expected), (rule, step))

    def test_first_96_codes_match_ppl_experiment(self):
        for rule in RULES:
            _, codes = make_rule_schedule(rule, 4, 96, seed=stable_seed(20260810, "held-out-eval", rule), key_count=1)
            np.testing.assert_array_equal(codes, self.requests.codes[rule][:, :96])

    def test_group_mass_and_score_match_full_vocabulary_projection(self):
        generator = torch.Generator().manual_seed(2)
        logits = torch.randn((4, self.vocab_size), dtype=torch.float64, generator=generator)
        p = torch.softmax(logits / .75, -1)
        masses = p @ self.requests.onehot
        selected = self.requests.selectors(RULES, list(range(4)), 2, np.zeros((4, 512), dtype=int))
        for j, rule in enumerate(RULES):
            mask = selected[:, j].index_select(1, self.requests.group_ids)
            m = (masses * selected[:, j]).sum(-1)
            outside = (masses * ~selected[:, j]).sum(-1)
            for tau in (.1, .75, .9, .99):
                reference = project_distribution(logits, mask, tau, .75)
                hit, miss, cost = binary_terms(m.log(), outside.log(), tau)
                torch.testing.assert_close(hit, reference["hit_log_e"], atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(miss, reference["miss_log_e"], atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(cost, reference["cost"], atol=1e-12, rtol=1e-12)
                q = p * torch.where(mask, hit[:, None], miss[:, None]).exp()
                torch.testing.assert_close(q, reference["q"], atol=1e-12, rtol=1e-12)

    def test_numpy_scores_match_torch(self):
        m = np.array([[.2, .8, .999], [.6, .4, .5]])
        membership = np.array([[1, 0, 1], [0, 1, 0]])
        for tau in (.75, .9, .99):
            ell, cost = increments(np.log(m), np.log1p(-m), membership, tau)
            hit, miss, expected_cost = binary_terms(torch.tensor(np.log(m)), torch.tensor(np.log1p(-m)), tau)
            np.testing.assert_allclose(ell, np.where(membership, hit, miss), atol=1e-12)
            np.testing.assert_allclose(cost, expected_cost, atol=1e-12)

    def test_outcomes_keep_undecided_and_original_decision(self):
        scores = np.array([[0., 4, 4], [0., -4, 4], [0., 0, 0]])
        row, decision, observed = evaluate(scores, np.array([1, 3, 3]), "qstar", .05, 3, True)
        np.testing.assert_array_equal(decision, [-1, 0, -1])
        self.assertEqual(row["correct_count"], 0)
        self.assertEqual(row["wrong_count"], 1)
        self.assertEqual(row["undecided_count"], 2)
        self.assertIsNone(row["tokens_for_90pct_correct"])

    def test_zero_error_confidence_bound(self):
        low, high, upper = confidence(0, 4096)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(upper, 1 - .05 ** (1 / 4096), places=12)
        self.assertGreater(high, upper)

    def test_n99_uses_all_samples_and_first_decision(self):
        scores = np.zeros((256, 4))
        scores[:244, 0:] = 5
        scores[244:253, 1:] = 5
        scores[253, 2:] = 5
        scores[254, :] = [-5, 5, 5, 5]
        ends = np.full(256, 4)
        row, _, _ = evaluate(scores, ends, "qstar", .01, 4, False)
        self.assertEqual(row["tokens_for_95pct_correct"], 1)
        self.assertEqual(row["tokens_for_99pct_correct"], 3)
        self.assertEqual(row["correct_count"], 254)
        self.assertEqual(row["wrong_count"], 1)
        self.assertEqual(row["undecided_count"], 1)
        short, _, _ = evaluate(scores, ends, "qstar", .01, 2, False)
        self.assertIsNone(short["tokens_for_99pct_correct"])
        ends[253] = 2
        censored, _, _ = evaluate(scores, ends, "qstar", .01, 4, True)
        self.assertIsNone(censored["tokens_for_99pct_correct"])


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
