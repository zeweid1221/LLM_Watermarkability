"""CPU tests: no pretrained weights or long GPU runs."""
import unittest
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from transformers import OPTConfig, OPTForCausalLM, Qwen3Config, Qwen3ForCausalLM

from run_tau_tradeoff import GRID, generation_plan, owned, score_jobs, score_tokens
from analyze_tau_tradeoff import summarize_ppl, load_condition
from analyze_detection_full import evaluate
from pathlib import Path


class TauTradeoffTests(unittest.TestCase):
    def test_grid_and_four_shard_coverage(self):
        for batch_size in (2, 32):
            jobs = generation_plan(dict(taus=[.75, .9, .99], core_count=256, batch_size=batch_size))
            self.assertEqual(sum(j["count"] for j in jobs), 12288)
            self.assertEqual(len({j["file"] for j in jobs}), len(jobs))
            self.assertEqual({j["tau"] for j in jobs}, set(GRID) - {.75, .9, .99})
            names = [j["file"] for rank in range(4) for j in owned(jobs, rank, 4)]
            self.assertEqual(sorted(names), sorted(j["file"] for j in jobs))
            self.assertEqual(len(owned(jobs, 0, 4)), len(jobs) // 4)

    def test_score_owner_matches_generation(self):
        entry = dict(config=dict(core_count=256), old_dir="unused", old_records=[],
                     new_jobs=generation_plan(dict(taus=[.75, .9, .99], core_count=256, batch_size=2)))
        for rank in range(4):
            tasks = score_jobs(entry, Path("unused_new"), rank, 4)
            self.assertEqual([t[1] for t in tasks], owned(entry["new_jobs"], rank, 4))

    def check_model(self, model, qwen):
        model.eval()
        prompts = [[2, 4, 5], [2, 6, 7, 8, 9, 10, 11]]
        tokens = np.array([[12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
                           [22, 23, 24, 25, 26, 27, 28, 29, 30, 31]], dtype=np.int32)
        actual = score_tokens(model, prompts, tokens, 1, torch.device("cpu"), qwen, chunk_size=4)
        with torch.inference_mode():
            for i, prompt in enumerate(prompts):
                ids = torch.tensor([prompt + tokens[i].tolist()])
                logits = model(input_ids=ids, use_cache=False).logits[0, len(prompt)-1:-1]
                expected = F.cross_entropy(logits.float(), torch.tensor(tokens[i], dtype=torch.long), reduction="none")
                np.testing.assert_allclose(actual[i], expected.numpy(), atol=2e-5, rtol=2e-5)

    def test_opt_ppl_matches_full_teacher_forcing(self):
        torch.manual_seed(41)
        config = OPTConfig(vocab_size=64, hidden_size=32, word_embed_proj_dim=32,
            ffn_dim=64, num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=128,
            dropout=0, attention_dropout=0, pad_token_id=1)
        self.check_model(OPTForCausalLM(config), False)

    def test_qwen_ppl_matches_full_teacher_forcing(self):
        torch.manual_seed(42)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=128, attention_dropout=0, pad_token_id=1)
        self.check_model(Qwen3ForCausalLM(config), True)

    def test_ppl_uses_fixed_length_not_detection_stop(self):
        nll = np.array([[1., 3., 6.], [2., 4., 8.]])
        ends = np.array([1, 3])
        fixed = summarize_ppl(nll, ends, 2, False)
        self.assertAlmostEqual(fixed["mean_nll"], 2.5)
        eos = summarize_ppl(nll, ends, 2, True)
        self.assertAlmostEqual(eos["mean_nll"], 7/3)

    def test_n95_is_unconditional_and_unattained_is_missing(self):
        scores = np.array([[6., 6., 6.], [0., 0., 0.], [-6., -6., -6.]])
        row, _, _ = evaluate(scores, np.full(3, 3), "qstar", .01, 3, False)
        self.assertEqual(row["correct_count"], 1)
        self.assertEqual(row["wrong_count"], 1)
        self.assertEqual(row["undecided_count"], 1)
        self.assertIsNone(row["tokens_for_95pct_correct"])

    def test_saved_scores_align_with_core_and_null_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.npz"
            score = Path(directory) / "ppl.npz"
            tokens = np.full((3, 8), 10, dtype=np.int32)
            tokens[0, 3] = 2
            np.savez(path, tokens=tokens, sample_indices=np.arange(3),
                log_m=np.full((3, 8, 1), np.log(.5)),
                log_out=np.full((3, 8, 1), np.log(.5)), target_hit=np.ones((3, 8, 1)))
            np.savez(score, sample_indices=np.arange(2), nll=np.full((2, 8), 3.))
            rec = dict(group="base", rules=["ecc"], tau=None)
            entry = dict(config=dict(core_count=2, extra_count=1))
            core = load_condition([(path, score, rec)], entry, "ecc", None, "core", 2)
            self.assertEqual(core["ends"].tolist(), [4, 8])
            self.assertEqual(core["nll"].shape, (2, 8))
            extra = load_condition([(path, score, rec)], entry, "ecc", None, "extra", 2)
            self.assertEqual(extra["ids"].tolist(), [2])
            self.assertNotIn("nll", extra)
            np.savez(score, sample_indices=np.array([1, 0]), nll=np.full((2, 8), 3.))
            with self.assertRaisesRegex(RuntimeError, "alignment"):
                load_condition([(path, score, rec)], entry, "ecc", None, "core", 2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
