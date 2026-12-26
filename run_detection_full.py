"""Resumable OPT detection experiment; base trajectories are shared across detectors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproducibility import encode_prompt, sha256_file, validate_tokenizer_identity
from run_detection_pilot import ROOT
from targets import Partition, RULE_IDS, TargetRegistry, kgw_row_seed, make_rule_schedule, stable_seed

RULES = ("ecc", "binary", "cw_abcd", "unigram", "atomic_kgw", "atomic_kgw25")
TAUS = (.75, .9, .99)
KEY = 900000
SOURCE_FILES = ("run_detection_full.py", "targets.py", "reproducibility.py", "build_manifest.py")


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding="utf-8")
    tmp.replace(path)


def save_npz(path, arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def utc_now():
    return datetime.now(timezone.utc)


def check_deadline(deadline):
    if deadline is not None and utc_now() >= deadline:
        raise TimeoutError("Wall-clock deadline reached; completed batches are preserved.")


def prepare_manifest(output, tokenizer, args):
    from build_manifest import acceptable, clean, digest
    source = ROOT / "data/lfqa_prompts_5756.jsonl"
    old = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    used_ids = {r["source_id"] for r in old}
    used_text = {digest(r["prompt"]) for r in old}
    used_inputs = {tuple(encode_prompt(tokenizer, r["prompt"], max_length=160)) for r in old}
    core = [dict(r, cohort="core") for r in old if r["split"] == "test"][:args.core_count]
    if len(core) != args.core_count:
        raise ValueError("Requested more core prompts than the original test split.")
    pool = []
    count = 0
    shard_hashes = {}
    if args.extra_count:
        from datasets import Dataset
        from build_lfqa_manifest import discover_train_arrows
        shards = discover_train_arrows()
        if not shards:
            raise FileNotFoundError("LFQA train Arrow files must be cached locally.")
        rng = random.Random(args.seed)
        seen_text, seen_ids = set(used_text), set(used_ids)
        capacity = max(args.extra_count * 2, args.extra_count + 1024)
        for shard in shards:
            shard_hashes[str(shard)] = sha256_file(shard)
            ds = Dataset.from_file(str(shard)).select_columns(["q_id", "title", "selftext"])
            for batch in ds.iter(batch_size=2048):
                for qid, title, context in zip(batch["q_id"], batch["title"], batch["selftext"]):
                    title, context = clean(title), clean(context)
                    prompt = title if not context else f"{title} Context: {context}"
                    if not acceptable(prompt):
                        continue
                    key = digest(prompt)
                    sid = str(qid or key)
                    if key in seen_text or sid in seen_ids:
                        continue
                    seen_text.add(key)
                    seen_ids.add(sid)
                    count += 1
                    row = dict(source="lfqa", source_id=sid, prompt=prompt,
                               split="detection_extra", cohort="extra")
                    if len(pool) < capacity:
                        pool.append(row)
                    else:
                        index = rng.randrange(count)
                        if index < capacity:
                            pool[index] = row
            del ds
        rng.shuffle(pool)
    extra = []
    truncated_duplicates = 0
    for row in pool:
        ids = tuple(encode_prompt(tokenizer, row["prompt"], max_length=160))
        if ids in used_inputs:
            truncated_duplicates += 1
            continue
        used_inputs.add(ids)
        extra.append(row)
        if len(extra) == args.extra_count:
            break
    if len(extra) != args.extra_count:
        raise RuntimeError("Not enough distinct additional tokenized prompts in reservoir.")
    rows = core + extra
    for i, row in enumerate(rows):
        row["sample_index"] = i
        row["input_ids"] = encode_prompt(tokenizer, row["prompt"], max_length=160)
    path = output / "manifest.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    report = dict(original_manifest_sha256=sha256_file(source), new_manifest_sha256=sha256_file(path),
                  original_core_manifest_indices=[r["manifest_index"] for r in core],
                  core_count=len(core), extra_count=len(extra), eligible_unused_source_count=count,
                  rejected_truncated_duplicates=truncated_duplicates, cached_source_sha256=shard_hashes,
                  core_unique_tokenized_inputs=len({tuple(r["input_ids"]) for r in core}),
                  extra_overlap_with_existing=0, sampling="seeded reservoir then tokenized-input deduplication")
    save_json(output / "manifest_audit.json", report)
    print(f"Manifest: {len(core)} original test + {len(extra)} new LFQA prompts", flush=True)
    return rows


class Requests:
    """Exact native target sets, compressed to 16 atoms plus excluded tokens."""
    def __init__(self, partition, vocab_size, device, horizon, count):
        self.partition, self.device = partition, device
        ids = partition.leaf_ids[:vocab_size].astype(np.int64).copy()
        ids[ids < 0] = 16
        banned = partition.banned_ids[partition.banned_ids < vocab_size]
        ids[banned] = 16
        self.group_ids = torch.tensor(ids, device=device)
        self.onehot = torch.nn.functional.one_hot(self.group_ids, 17).double()
        self.codes = {
            rule: make_rule_schedule(rule, count, horizon,
                seed=stable_seed(20260810, "held-out-eval", rule), key_count=1)[1]
            for rule in RULES
        }
        self.groups = {
            "ecc": (partition.ecc_payload_0_atoms, partition.ecc_payload_1_atoms,
                    tuple(partition.ecc_payload_0_atoms) + tuple(partition.ecc_payload_1_atoms),
                    partition.ecc_boundary_atoms),
            "binary": (partition.binary_0_atoms, partition.binary_1_atoms),
            "unigram": (partition.binary_0_atoms,), "cw_abcd": partition.cw_atoms,
        }
        self.key_offset = (3779 + (stable_seed("kgw-key", KEY) & 0xFFFFFFFF)) & 0xFFFFFFFF

    @staticmethod
    @lru_cache(maxsize=8192)
    def dynamic_atoms(seed, cardinality):
        return tuple(np.random.default_rng(seed & 0xFFFFFFFF).choice(16, cardinality, replace=False))

    def selectors(self, rules, sample_indices, step, generated):
        result = np.zeros((len(sample_indices), len(rules), 17), dtype=bool)
        for j, rule in enumerate(rules):
            for row, sample in enumerate(sample_indices):
                if rule in ("atomic_kgw", "atomic_kgw25"):
                    # Preserve the paper's seed_count=1 convention: excludes the newest token.
                    suffix = int(generated[row, step - 2]) if step >= 2 else 0
                    atoms = self.dynamic_atoms(self.key_offset + suffix, 8 if rule == "atomic_kgw" else 4)
                else:
                    code = int(self.codes[rule][sample, step])
                    atoms = self.groups[rule][code]
                result[row, j, list(atoms)] = True
        return torch.from_numpy(result).to(self.device)


def binary_terms(log_m, log_out, tau):
    active = log_m < math.log(tau)
    hit = torch.where(active, math.log(tau) - log_m, 0.0)
    miss = torch.where(active, math.log1p(-tau) - log_out, 0.0)
    cost = torch.where(active, tau * hit + (1 - tau) * miss, 0.0)
    return hit, miss, cost


@torch.inference_mode()
def run_batch(model, tokenizer, requests, rows, rules, tau, config, seed, deadline):
    n, horizon = len(rows), config["horizon"]
    device = requests.device
    width = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((n, width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        prompt = row["input_ids"]
        ids[i, -len(prompt):] = torch.tensor(prompt, device=device)
        attention[i, -len(prompt):] = 1
    sample_indices = np.array([r["sample_index"] for r in rows])
    generated = np.zeros((n, horizon), dtype=np.int32)
    stats = torch.empty((n, horizon, len(rules), 3), dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    errors = torch.zeros(4, dtype=torch.float64, device=device)
    past = None
    started = time.monotonic()
    for step in range(horizon):
        if step % 16 == 0:
            check_deadline(deadline)
        out = model(input_ids=ids, attention_mask=attention, past_key_values=past,
                    use_cache=True, return_dict=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :len(tokenizer)].double() / config["temperature"]
        p = torch.softmax(logits, dim=-1)
        masses = p @ requests.onehot
        selected = requests.selectors(rules, sample_indices, step, generated)
        m = (masses[:, None, :] * selected).sum(-1)
        outside = (masses[:, None, :] * ~selected).sum(-1)
        log_m, log_out = m.log(), outside.log()
        distribution = p
        if tau is not None:
            hit, miss, cost = binary_terms(log_m[:, 0], log_out[:, 0], tau)
            token_mask = selected[:, 0, :].index_select(1, requests.group_ids)
            log_factor = torch.where(token_mask, hit[:, None], miss[:, None])
            distribution = p * log_factor.exp()
            r = torch.maximum(m[:, 0], torch.tensor(tau, dtype=m.dtype, device=device))
            checks = torch.stack([
                (distribution.sum(-1) - 1).abs().max(),
                ((distribution * token_mask).sum(-1) - r).abs().max(),
                ((distribution * log_factor).sum(-1) - cost).abs().max(),
                ((distribution * (-log_factor).exp()).sum(-1) - 1).abs().max(),
            ])
            errors = torch.maximum(errors, checks)
        tokens = torch.multinomial(distribution, 1, generator=generator)
        groups = requests.group_ids[tokens[:, 0]]
        membership = selected.gather(2, groups[:, None, None].expand(-1, len(rules), 1)).squeeze(-1)
        stats[:, step] = torch.stack((log_m, log_out, membership.double()), dim=-1)
        generated[:, step] = tokens[:, 0].cpu().numpy()
        ids = tokens
        attention = torch.cat((attention, torch.ones_like(tokens)), dim=1)
    values = stats.cpu().numpy()
    err = errors.cpu().numpy()
    if not np.isfinite(values).all() or err.max() > 1e-9:
        raise RuntimeError(f"Invalid sampling statistics or projection: {err}")
    return dict(tokens=generated, log_m=values[..., 0], log_out=values[..., 1],
                target_hit=values[..., 2].astype(np.uint8), sample_indices=sample_indices,
                conditional_errors=err, seconds=np.array(time.monotonic() - started))


@torch.inference_mode()
def replay(model, tokenizer, partition, row, arrays, rules, config, requests):
    """Use the original full-vocabulary registry as an independent target implementation."""
    device = requests.device
    registry = TargetRegistry(partition, [KEY], model.get_input_embeddings().weight)
    ids = torch.tensor([row["input_ids"]], device=device)
    past = None
    generated = arrays["tokens"][0]
    error = 0.0
    for step in range(min(config["horizon"], 96)):
        out = model(input_ids=ids, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        logp = torch.log_softmax(out.logits[:, -1, :len(tokenizer)].double() / config["temperature"], -1)
        codes = [int(requests.codes[r][row["sample_index"], step]) for r in rules]
        seed = kgw_row_seed(generated[:step].tolist(), key=KEY, seed_count=1, seed_offset=3779)
        masks = registry.mixed_masks(torch.zeros(len(rules), dtype=torch.long), torch.tensor(codes),
            torch.tensor([RULE_IDS[r] for r in rules]), torch.full((len(rules),), seed), device=device)[:, :len(tokenizer)]
        lm = torch.logsumexp(logp.expand(len(rules), -1).masked_fill(~masks, -torch.inf), -1)
        lo = torch.logsumexp(logp.expand(len(rules), -1).masked_fill(masks, -torch.inf), -1)
        error = max(error, float(np.max(np.abs(lm.cpu().numpy() - arrays["log_m"][0, step]))),
                    float(np.max(np.abs(lo.cpu().numpy() - arrays["log_out"][0, step]))))
        hit = masks[:, int(generated[step])].cpu().numpy()
        if not np.array_equal(hit, arrays["target_hit"][0, step]):
            raise RuntimeError("Independent target membership replay disagrees.")
        ids = torch.tensor([[int(generated[step])]], device=device)
    if error > 1e-3:
        raise RuntimeError(f"Independent log-mass replay error {error}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--core-count", type=int, default=256)
    parser.add_argument("--extra-count", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--temperature", type=float, default=.75)
    parser.add_argument("--deadline-utc", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-new-batches", type=int, default=None)
    args = parser.parse_args()
    if min(args.core_count, args.horizon, args.batch_size) < 1 or args.extra_count < 0 or args.horizon % 8:
        parser.error("Positive counts and a horizon divisible by eight are required.")
    deadline = datetime.fromisoformat(args.deadline_utc) if args.deadline_utc else None
    if deadline is not None and deadline.tzinfo is None:
        parser.error("Deadline must include a timezone.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = dict(core_count=args.core_count, extra_count=args.extra_count, horizon=args.horizon,
                  batch_size=args.batch_size, seed=args.seed, temperature=args.temperature,
                  model="facebook/opt-125m", dtype="float32", probability_dtype="float64",
                  rules=list(RULES), taus=list(TAUS), key=KEY, max_prompt_tokens=160,
                  reference_error_levels=[.05, .01, .001], protocol_version=1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    contract_path = output / "contract.json"
    hashes = {name: sha256_file(ROOT / name) for name in SOURCE_FILES}
    partition_dir = ROOT / "assets/atomic16/opt-125m-lfqa5000-v1"
    partition_hashes = {p.name: sha256_file(p) for p in sorted(partition_dir.iterdir()) if p.is_file()}
    if contract_path.exists():
        contract = json.loads(contract_path.read_text())
        if contract["config"] != config or contract["source_sha256"] != hashes or contract["partition_sha256"] != partition_hashes:
            raise RuntimeError("Resume contract differs; do not mix protocols or modified code.")
        if sha256_file(output / "manifest.jsonl") != contract["manifest_sha256"]:
            raise RuntimeError("Saved manifest changed.")
        rows = [json.loads(s) for s in (output / "manifest.jsonl").read_text().splitlines()]
    else:
        rows = prepare_manifest(output, tokenizer, args)
        contract = dict(config=config, source_sha256=hashes, partition_sha256=partition_hashes,
            manifest_sha256=sha256_file(output / "manifest.jsonl"), python=platform.python_version(),
            torch=torch.__version__, transformers=transformers.__version__, created_utc=utc_now().isoformat(),
            protocol={
                "null": "Specified OPT distribution at temperature 0.75; not arbitrary human text.",
                "alternative": "Exact minimum-KL controller applied after temperature; no LoRA.",
                "length": "Fixed horizon, including continuations after EOS; EOS-censored results reported separately.",
                "support": "All tokenizer IDs; extra output rows excluded before normalization.",
                "precision": "float32 model for verifier stability; original PPL experiments used float16.",
                "reuse": "A single base trajectory per prompt is shared across all 18 detectors; never pooled as independent trials.",
                "schedules": "Same keys, native definitions and core ECC prefix schedule as the PPL protocol.",
                "scope": "No attacks, splice experiments, or adapter evaluation.",
            })
        save_json(contract_path, contract)
    if args.prepare_only:
        return
    check_deadline(deadline)
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires local CUDA.")
    model = AutoModelForCausalLM.from_pretrained(config["model"], local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="eager").to("cuda").eval()
    partition = Partition.load(partition_dir)
    validate_tokenizer_identity(partition.metadata, tokenizer, context="OPT detection")
    requests = Requests(partition, len(tokenizer), torch.device("cuda"), args.horizon, len(rows))
    jobs = [("base", list(RULES), None, rows)]
    jobs += [(f"{rule}_tau{tau:g}", [rule], tau, rows[:args.core_count]) for rule in RULES for tau in TAUS]
    chunks = output / "chunks"
    chunks.mkdir(exist_ok=True)
    complete = []
    new_batches = 0
    status = "running"
    start = time.monotonic()
    total_batches = sum(math.ceil(len(batch_rows) / args.batch_size) for _, _, _, batch_rows in jobs)
    try:
        for name, rules, tau, job_rows in jobs:
            for offset in range(0, len(job_rows), args.batch_size):
                name_file = f"{name}_{offset:05d}.npz"
                path = chunks / name_file
                done_path = path.with_suffix(".json")
                if path.exists() and done_path.exists():
                    done = json.loads(done_path.read_text())
                    if sha256_file(path) != done["sha256"]:
                        raise RuntimeError(f"Chunk checksum mismatch: {name_file}")
                    complete.append(done)
                    continue
                check_deadline(deadline)
                selected_rows = job_rows[offset:offset + args.batch_size]
                arrays = run_batch(model, tokenizer, requests, selected_rows, rules, tau, config,
                                   stable_seed("full-detection", args.seed, name, offset), deadline)
                replay_error = replay(model, tokenizer, partition, selected_rows[0], arrays, rules, config, requests) if offset == 0 else None
                save_npz(path, arrays)
                done = dict(file=name_file, group=name, rules=rules, tau=tau,
                    count=len(selected_rows), offset=offset, sha256=sha256_file(path),
                    seconds=float(arrays["seconds"]), replay_error=replay_error,
                    max_conditional_error=float(arrays["conditional_errors"].max()))
                save_json(done_path, done)
                complete.append(done)
                new_batches += 1
                elapsed = time.monotonic() - start
                mean = elapsed / new_batches
                remaining = (total_batches - len(complete)) * mean
                progress = dict(status="running", completed_batches=len(complete), total_batches=total_batches,
                    last_chunk=name_file, elapsed_this_process_seconds=elapsed,
                    rough_remaining_seconds=remaining, updated_utc=utc_now().isoformat())
                save_json(output / "progress.json", progress)
                print(f"[{len(complete)}/{total_batches}] {name_file}: {float(arrays['seconds']):.1f}s "
                      f"remaining~{remaining/60:.1f}min", flush=True)
                if args.max_new_batches and new_batches >= args.max_new_batches:
                    status = "benchmark_paused"
                    raise StopIteration
        status = "complete"
    except StopIteration:
        pass
    except TimeoutError as exc:
        print(str(exc), flush=True)
        status = "time_budget_exhausted"
    save_json(output / "progress.json", dict(status=status, completed_batches=len(complete),
        total_batches=total_batches, updated_utc=utc_now().isoformat(),
        elapsed_this_process_seconds=time.monotonic() - start))
    print(f"Status: {status}; {len(complete)}/{total_batches} batches", flush=True)


if __name__ == "__main__":
    main()
