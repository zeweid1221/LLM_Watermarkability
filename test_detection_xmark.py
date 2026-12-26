"""CPU tests: native XMark masks, actual HF caches, metrics and shard integrity."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from transformers import OPTConfig, OPTForCausalLM, Qwen3Config, Qwen3ForCausalLM

from analyze_detection_full import evaluate, increments
from analyze_detection_xmark import analyze, collect
from reproducibility import sha256_file
from run_detection_xmark import (ROOT, TAUS, Forward, check_replay, ensure_contract,
    SOURCES, plan, receipt, run_batch, save_json, save_npz)
from xmark_requests import KEYS, distribution, message_for, reference_mask, target_mask


class XMarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(20261202)
        cls.config = dict(core_count=3, extra_count=1, batch_size=2, horizon=8,
            temperature=.75, vocab_size=67, pad_token_id=1, eos_token_id=2,
            model="tiny-random-test", rules=["xmark"], taus=list(TAUS))
        cls.rows = [dict(sample_index=i, source_id=str(i), cohort="core" if i < 3 else "extra",
            input_ids=[2, 4, 6, 9][-2-i%3:], message=message_for(str(i))) for i in range(4)]
        cfg = OPTConfig(vocab_size=72, hidden_size=16, word_embed_proj_dim=16,
            num_hidden_layers=1, num_attention_heads=2, ffn_dim=32, max_position_embeddings=128,
            pad_token_id=1, eos_token_id=2, dropout=0., attention_dropout=0.)
        cfg._attn_implementation = "eager"
        cls.opt = Forward(OPTForCausalLM(cfg).eval())
        cfg = Qwen3Config(vocab_size=72, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, pad_token_id=1, eos_token_id=2, max_position_embeddings=128)
        cfg._attn_implementation = "eager"
        cls.qwen = Forward(Qwen3ForCausalLM(cfg).eval(), True)

    def test_messages_are_stable_unique_and_rng_independent(self):
        state = torch.random.get_rng_state()
        messages = [message_for(str(i)) for i in range(4352)]
        self.assertEqual(len(set(messages)), 4352)
        self.assertEqual(messages, [message_for(str(i)) for i in range(4352)])
        self.assertNotEqual(message_for("1"), message_for("1", seed=3))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_all_shards_remainders_and_zero_history(self):
        state = torch.random.get_rng_state()
        for vocab in (8, 9, 10, 11, 67, 101):
            for prev in ([0, 0], [1, 2], [vocab-1, 2]):
                for symbol in range(4):
                    message = format(symbol, "02b") * 16
                    mask, block, value = target_mask(vocab, prev, message)
                    self.assertTrue(torch.equal(mask, reference_mask(vocab, prev, message)))
                    self.assertEqual(value, symbol)
                    self.assertEqual(block, sum(prev) % 16)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_projection_is_uniform_bias_and_expected_evidence(self):
        logits = torch.randn(3, 67, dtype=torch.float64) * 3
        mask = torch.stack([target_mask(67, [4, 7], r["message"])[0] for r in self.rows[:3]])
        for tau in (.01, *TAUS):
            q, lm, lo, cost, delta, error = distribution(logits, mask, tau)
            p = torch.softmax(logits / .75, -1)
            biased = torch.softmax(logits / .75 + mask * delta[:, None], -1)
            torch.testing.assert_close(q, biased, rtol=1e-12, atol=1e-14)
            torch.testing.assert_close((q * (q.log() - p.log())).sum(-1), cost)
            self.assertLess(float(error), 1e-12)
            e = q / p
            torch.testing.assert_close((p * e).sum(-1), torch.ones(3, dtype=torch.float64))
            # A stricter generator still satisfies the inverse-e supermartingale inequality.
            stronger, *_ = distribution(logits, mask, max(tau, .995))
            self.assertTrue(((stronger / e).sum(-1) <= 1 + 1e-12).all())

    def test_bad_inputs_rejected(self):
        for message in ("0", "2" * 32):
            with self.assertRaises(ValueError):
                target_mask(67, [1, 2], message)
        with self.assertRaises(ValueError):
            target_mask(67, [-1, 2], "0" * 32)
        with self.assertRaises(ValueError):
            distribution(torch.zeros(1, 67), torch.ones(1, 67, dtype=torch.bool), .9)

    def test_opt_and_qwen_cached_replay_all_taus(self):
        for model in (self.opt, self.qwen):
            for tau in (None, *TAUS):
                a = run_batch(model, self.rows[:2], self.config, "cpu", tau=tau, seed=11)
                error = check_replay(model, self.rows[0], a, self.config, "cpu", tau)
                self.assertLess(error, 1e-5)
                self.assertLess(a["tokens"].max(), 67)
                repeated = run_batch(model, self.rows[:2], self.config, "cpu", tau=tau, seed=11)
                np.testing.assert_array_equal(a["tokens"], repeated["tokens"])
                replay = run_batch(model, self.rows[:2], self.config, "cpu", tau=tau, forced=a["tokens"], reference=True)
                np.testing.assert_allclose(a["log_m"], replay["log_m"], rtol=0, atol=1e-10)
                np.testing.assert_array_equal(a["target_hit"], replay["target_hit"])

    def test_probability_changes_with_known_message(self):
        a = run_batch(self.opt, self.rows[:1], self.config, "cpu", tau=None, seed=7)
        changed = [dict(self.rows[0], message="".join("1" if x == "0" else "0" for x in self.rows[0]["message"]))]
        b = run_batch(self.opt, changed, self.config, "cpu", tau=None, forced=a["tokens"])
        self.assertFalse(np.array_equal(a["log_m"], b["log_m"]))
        np.testing.assert_array_equal(a["tokens"], b["tokens"])

    def test_first_exit_eos_and_unconditional_n99(self):
        S = np.array([[5, -6, -6], [-5, 6, 6], [0, 0, 0], [0, 0, 5]], dtype=float)
        row, d, T = evaluate(S, np.array([3, 3, 3, 2]), "qstar", .01, 3, False)
        np.testing.assert_array_equal(d, [1, 0, -1, 1])
        self.assertEqual(row["correct_rate"], .5)
        self.assertIsNone(row["tokens_for_99pct_correct"])
        row, d, _ = evaluate(S, np.array([3, 3, 3, 2]), "qstar", .01, 3, True)
        np.testing.assert_array_equal(d, [1, 0, -1, -1])
        S = np.full((256, 3), 5.)
        S[254:] = 0
        row, _, _ = evaluate(S, np.full(256, 3), "qstar", .01, 3, False)
        self.assertEqual(row["tokens_for_99pct_correct"], 1)
        S[253] = 0
        row, _, _ = evaluate(S, np.full(256, 3), "qstar", .01, 3, False)
        self.assertIsNone(row["tokens_for_99pct_correct"])

    def test_four_shards_match_serial_and_no_duplicate_jobs(self):
        cfg = dict(self.config, core_count=256, extra_count=4096, batch_size=2)
        all_jobs = plan(cfg)
        shards = [j for rank in range(4) for j in plan(cfg, rank, 4)]
        self.assertEqual(len(all_jobs), 2560)
        self.assertEqual(set(all_jobs), set(shards))
        self.assertEqual(len(shards), len(set(shards)))

    def build_workers(self, root):
        cfg = self.config
        text = "".join(json.dumps(r) + "\n" for r in self.rows)
        for rank in range(2):
            folder = root / f"worker_{rank}"
            signature = dict(config=cfg, inputs_sha256="test", source_sha256={},
                manifest_sha256=hashlib.sha256(text.encode()).hexdigest(), python="test", torch="test",
                transformers="test", execution=dict(num_shards=2, shard_index=rank))
            ensure_contract(folder, signature)
            with (folder / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            save_json(folder / "runtime.json", {"gpu": "CPU-test"})
            (folder / "chunks").mkdir()
            for job in plan(cfg, rank, 2):
                name, tau, offset, count = job
                a = run_batch(self.opt, self.rows[offset:offset+count], cfg, "cpu", tau=tau, seed=offset)
                path = folder / "chunks" / f"{name}_{offset:05d}.npz"
                save_npz(path, **a)
                record = dict(file=path.name, group=name, tau=tau, rules=["xmark"], offset=offset, count=count,
                    sha256=sha256_file(path), max_conditional_error=float(a["conditional_errors"].max()), replay_error=0., seconds=0.)
                save_json(path.with_suffix(".json"), record)
                self.assertEqual(receipt(path, job), record)
            save_json(folder / "progress.json", dict(status="complete", completed_batches=len(plan(cfg, rank, 2)), total_batches=len(plan(cfg, rank, 2))))

    def test_end_to_end_analysis_and_corruption_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_workers(root)
            rows = analyze(root, root / "analysis", 2)
            for r in rows:
                self.assertEqual(r["correct_count"] + r["wrong_count"] + r["undecided_count"], r["n"])
                self.assertEqual(r["n"], 1 if r["cohort"] == "extra" else 3)
            self.assertTrue((root / "analysis/cost_length_pairs.csv").exists())
            artifact = next((root / "worker_0/chunks").glob("*.npz"))
            with artifact.open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(RuntimeError):
                collect(root, 2)

    def test_resume_contract_rejects_changed_tau_or_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ensure_contract(root, {"tau": .9, "source": "a"})
            ensure_contract(root, {"tau": .9, "source": "a"})
            with self.assertRaises(RuntimeError):
                ensure_contract(root, {"tau": .99, "source": "a"})
            with self.assertRaises(RuntimeError):
                ensure_contract(root, {"tau": .9, "source": "b"})


if __name__ == "__main__":
    unittest.main()
