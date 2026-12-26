"""Incremental tau sweep and resumable base-model PPL scoring; old runs are read-only."""
from __future__ import annotations

import argparse
import gc
import json
import math
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from analyze_detection_full import validate_run
from reproducibility import sha256_file, validate_tokenizer_identity
from run_detection_full import (ROOT, RULES, TAUS as OLD_TAUS, Requests,
    check_deadline, replay, run_batch, save_json, save_npz, utc_now)
from run_detection_qwen import QwenForward, replay_qwen
from targets import Partition, stable_seed

GRID = (.50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .99)
DEFAULT_OUTPUT = ROOT / "outputs/tau_tradeoff_20261115"
MODELS = {
    "opt": ("outputs/detection_full_opt125m_20261102", "assets/atomic16/opt-125m-lfqa5000-v1"),
    "qwen": ("outputs/detection_full_qwen3_8b_parallel4", "assets/atomic16/qwen3-8b-lfqa5000-v1"),
}
SOURCES = ("run_tau_tradeoff.py", "analyze_tau_tradeoff.py", "run_detection_full.py",
    "run_detection_qwen.py", "run_detection_pilot.py", "targets.py", "reproducibility.py",
    "analyze_detection_full.py", "build_manifest.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hashes():
    return {name: sha256_file(ROOT / name) for name in SOURCES}


def generation_plan(config):
    plan = []
    for rule in RULES:
        for tau in GRID:
            if tau in config["taus"]:
                continue
            group = f"{rule}_tau{tau:g}"
            for offset in range(0, config["core_count"], config["batch_size"]):
                plan.append(dict(group=group, file=f"{group}_{offset:05d}.npz",
                    rules=[rule], tau=tau, offset=offset,
                    count=min(config["batch_size"], config["core_count"] - offset)))
    return plan


def owned(items, rank, shards):
    return items[rank::shards]


def prepare(output, shards=4):
    if shards != 4:
        raise ValueError("This handoff uses exactly four workers.")
    spec = dict(version=1, grid=list(GRID), num_shards=shards, source_sha256=source_hashes(),
        scoring=dict(model="frozen base model", temperature=1.0, adapters=False,
            normalization="all model output rows, as in score_base_nll",
            aggregation="exp(mean generated-token NLL); prompt tokens excluded",
            lengths=[96, 512], eos_policy="fixed horizon and first-EOS inclusive",
            score_batch_size=2, score_chunk_size=32), models={})
    for name, (old_rel, partition_rel) in MODELS.items():
        old = ROOT / old_rel
        contract, records = validate_run(old)
        config = contract["config"]
        if (config["core_count"] != 256 or config["extra_count"] != 4096
                or config["horizon"] != 512 or config["temperature"] != .75
                or config["taus"] != list(OLD_TAUS) or config["rules"] != list(RULES)):
            raise ValueError(f"Unexpected legacy protocol for {name}.")
        rows = [json.loads(s) for s in (old / "manifest.jsonl").read_text().splitlines()]
        if [r["sample_index"] for r in rows] != list(range(len(rows))):
            raise ValueError("Noncanonical manifest ordering.")
        # Check per-condition IDs, not just total counts.
        actual = {}
        for rec in records:
            with np.load(old / "chunks" / rec["file"], allow_pickle=False) as z:
                actual.setdefault(rec["group"], []).extend(z["sample_indices"].tolist())
        for group, indices in actual.items():
            count = len(rows) if group == "base" else config["core_count"]
            if sorted(indices) != list(range(count)):
                raise ValueError(f"Missing/duplicate IDs: {name}/{group}")
        partition_hashes = {p.name: sha256_file(p) for p in (ROOT / partition_rel).iterdir() if p.is_file()}
        if partition_hashes != contract["partition_sha256"]:
            raise ValueError(f"Partition differs from legacy run: {name}")
        spec["models"][name] = dict(old_dir=old_rel, partition=partition_rel, config=config,
            old_contract_sha256=sha256_file(old / "contract.json"),
            manifest_sha256=sha256_file(old / "manifest.jsonl"),
            partition_sha256=partition_hashes, old_records=records,
            new_jobs=generation_plan(config))
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        if read_json(path) != spec:
            raise RuntimeError("Plan changed; do not resume into this output directory.")
    else:
        save_json(path, spec)
    for name, entry in spec["models"].items():
        print(f"{name}: {len(entry['new_jobs'])} new batches, "
              f"{sum(j['count'] for j in entry['new_jobs'])} new sequences; legacy data validated.", flush=True)


def load_plan(output):
    spec = read_json(output / "plan.json")
    if spec["source_sha256"] != source_hashes():
        raise RuntimeError("Source changed since prepare; use a new run or restore the prepared source.")
    for entry in spec["models"].values():
        old = ROOT / entry["old_dir"]
        if sha256_file(old / "contract.json") != entry["old_contract_sha256"]:
            raise RuntimeError("Legacy contract changed.")
        if sha256_file(old / "manifest.jsonl") != entry["manifest_sha256"]:
            raise RuntimeError("Legacy manifest changed.")
        for name, digest in entry["partition_sha256"].items():
            if sha256_file(ROOT / entry["partition"] / name) != digest:
                raise RuntimeError("Partition changed.")
    return spec


def check_chunk(path, expected):
    rec = read_json(path.with_suffix(".json"))
    for key in ("file", "group", "rules", "tau", "count", "offset"):
        if rec[key] != expected[key]:
            raise RuntimeError(f"Chunk metadata mismatch: {path}, {key}")
    if sha256_file(path) != rec["sha256"]:
        raise RuntimeError(f"Chunk checksum mismatch: {path}")
    if "sha256" in expected and rec["sha256"] != expected["sha256"]:
        raise RuntimeError(f"Legacy chunk changed: {path}")
    with np.load(path, allow_pickle=False) as z:
        if z["tokens"].shape != (rec["count"], 512):
            raise RuntimeError(f"Unexpected trajectory shape: {path}")
        if not np.array_equal(z["sample_indices"], np.arange(rec["offset"], rec["offset"] + rec["count"])):
            raise RuntimeError(f"Unexpected sample IDs: {path}")
        for key in ("log_m", "log_out", "target_hit"):
            if z[key].shape != (rec["count"], 512, len(rec["rules"])) or not np.isfinite(z[key]).all():
                raise RuntimeError(f"Invalid trace: {path}/{key}")
        if not np.isin(z["target_hit"], (0, 1)).all():
            raise RuntimeError("Invalid target membership.")
        if np.max(np.abs(np.exp(z["log_m"]) + np.exp(z["log_out"]) - 1)) > 1e-10:
            raise RuntimeError("Invalid target masses.")
    return rec


@torch.inference_mode()
def score_tokens(model, prompt_ids, tokens, pad_id, device, is_qwen, chunk_size=32):
    """Teacher-force in short chunks to avoid a full [batch, length, vocab] tensor."""
    n, horizon = tokens.shape
    starts = np.array([len(p) - 1 for p in prompt_ids])
    lengths = [len(p) + horizon - 1 for p in prompt_ids]
    ids = torch.full((n, max(lengths)), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for row, prompt in enumerate(prompt_ids):
        seq = prompt + tokens[row, :-1].tolist()
        ids[row, :len(seq)] = torch.tensor(seq, device=device)
        mask[row, :len(seq)] = 1
    result = np.full((n, horizon), np.nan, dtype=np.float32)
    past = None
    for start in range(0, ids.shape[1], chunk_size):
        end = min(start + chunk_size, ids.shape[1])
        kwargs = {}
        if is_qwen:
            positions = mask[:, :end].cumsum(-1) - 1
            positions.masked_fill_(mask[:, :end] == 0, 0)
            kwargs["position_ids"] = positions[:, start:end]
        out = model(input_ids=ids[:, start:end], attention_mask=mask[:, :end],
            past_key_values=past, use_cache=True, return_dict=True, **kwargs)
        past = out.past_key_values
        for row, first in enumerate(starts):
            left, right = max(start, first), min(end, first + horizon)
            if left >= right:
                continue
            labels = torch.tensor(tokens[row, left-first:right-first], device=device, dtype=torch.long)
            loss = F.cross_entropy(out.logits[row, left-start:right-start].float(), labels, reduction="none")
            result[row, left-first:right-first] = loss.cpu().numpy()
        del out
    if not np.isfinite(result).all():
        raise RuntimeError("PPL scorer produced missing/nonfinite token losses.")
    return result


def score_jobs(entry, model_output, rank, shards):
    # Keep new job ownership identical to generation; no cross-worker waiting.
    tasks = [(model_output / "chunks" / j["file"], j) for j in owned(entry["new_jobs"], rank, shards)]
    old = ROOT / entry["old_dir"]
    prior = [r for r in entry["old_records"] if r["group"] != "base" or r["offset"] < entry["config"]["core_count"]]
    tasks += [(old / "chunks" / j["file"], j) for j in owned(prior, rank, shards)]
    return tasks


def worker(output, name, rank, deadline=None, smoke=False):
    spec = load_plan(output)
    entry, shards = spec["models"][name], spec["num_shards"]
    if not 0 <= rank < shards:
        raise ValueError("Invalid worker rank.")
    config = entry["config"]
    old = ROOT / entry["old_dir"]
    rows = [json.loads(s) for s in (old / "manifest.jsonl").read_text().splitlines()]
    dest = output / name
    for directory in (dest / "chunks", dest / "ppl", dest / "workers"):
        directory.mkdir(parents=True, exist_ok=True)
    state_path = dest / "workers" / f"{rank}.json"
    state = dict(status="running", rank=rank, started=utc_now().isoformat())
    save_json(state_path, state)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU allocation required; do not run on a login node.")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    is_qwen = name == "qwen"
    if is_qwen and torch.cuda.mem_get_info()[0] < 38 * 1024**3:
        raise RuntimeError("Qwen float32 requires at least 38 GiB free VRAM.")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("revision"), local_files_only=True)
    partition = Partition.load(ROOT / entry["partition"])
    validate_tokenizer_identity(partition.metadata, tokenizer, context="tau sweep")
    model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config.get("revision"),
        local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager").to("cuda").eval()
    runtime = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        transformers=__import__("transformers").__version__, model_revision=model.config._commit_hash,
        dtype=str(next(model.parameters()).dtype), eos_token_id=tokenizer.eos_token_id,
        vocabulary_size=len(tokenizer), output_vocabulary_size=model.get_output_embeddings().weight.shape[0])
    runtime_path = dest / "workers" / f"runtime_{rank}.json"
    if runtime_path.exists():
        previous = read_json(runtime_path)
        if any(previous[k] != value for k, value in runtime.items() if k != "gpu"):
            raise RuntimeError("Worker runtime changed; avoid mixing inference environments on resume.")
    save_json(runtime_path, runtime)
    forward = QwenForward(model) if is_qwen else model
    requests = Requests(partition, len(tokenizer), torch.device("cuda"), config["horizon"], len(rows))
    jobs = owned(entry["new_jobs"], rank, shards)
    tasks = score_jobs(entry, dest, rank, shards)
    if smoke:
        jobs, tasks = jobs[:1], tasks[:1]
    try:
        for i, job in enumerate(jobs):
            path = dest / "chunks" / job["file"]
            if path.exists() and path.with_suffix(".json").exists():
                check_chunk(path, job)
                continue
            check_deadline(deadline)
            selected = rows[job["offset"]:job["offset"]+job["count"]]
            arrays = run_batch(forward, tokenizer, requests, selected, job["rules"], job["tau"], config,
                stable_seed("full-detection", config["seed"], job["group"], job["offset"]), deadline)
            replay_fn = replay_qwen if is_qwen else replay
            error = replay_fn(forward, tokenizer, partition, selected[0], arrays, job["rules"], config, requests) if i == 0 else None
            save_npz(path, arrays)
            save_json(path.with_suffix(".json"), dict(job, sha256=sha256_file(path),
                seconds=float(arrays["seconds"]), replay_error=error,
                max_conditional_error=float(arrays["conditional_errors"].max())))
            print(f"{name} generation [{i+1}/{len(jobs)}] {path.name}: {float(arrays['seconds']):.1f}s", flush=True)
            state.update(generation_completed=i+1, generation_total=len(jobs))
            save_json(state_path, state)
        del requests, forward
        torch.cuda.empty_cache()
        for i, (path, expected) in enumerate(tasks):
            rec = check_chunk(path, expected)
            target = dest / "ppl" / path.name
            metadata = dict(input_sha256=rec["sha256"], scoring=spec["scoring"],
                source_sha256=spec["source_sha256"], model_revision=runtime["model_revision"])
            if target.exists() and target.with_suffix(".json").exists():
                saved = read_json(target.with_suffix(".json"))
                if any(saved[k] != v for k, v in metadata.items()) or sha256_file(target) != saved["sha256"]:
                    raise RuntimeError(f"Score cache mismatch: {target}")
                continue
            check_deadline(deadline)
            started = time.monotonic()
            with np.load(path, allow_pickle=False) as z:
                indices, tokens = z["sample_indices"].copy(), z["tokens"].copy()
            if rec["group"] == "base":
                select = indices < config["core_count"]
                indices, tokens = indices[select], tokens[select]
            losses = []
            for offset in range(0, len(indices), spec["scoring"]["score_batch_size"]):
                check_deadline(deadline)
                selected = indices[offset:offset+spec["scoring"]["score_batch_size"]]
                losses.append(score_tokens(model, [rows[int(j)]["input_ids"] for j in selected],
                    tokens[offset:offset+len(selected)], tokenizer.pad_token_id, torch.device("cuda"),
                    is_qwen, spec["scoring"]["score_chunk_size"]))
            elapsed = time.monotonic() - started
            save_npz(target, dict(sample_indices=indices, nll=np.concatenate(losses), seconds=np.array(elapsed)))
            save_json(target.with_suffix(".json"), dict(metadata, sha256=sha256_file(target), seconds=elapsed))
            print(f"{name} PPL [{i+1}/{len(tasks)}] {path.name}: {elapsed:.1f}s", flush=True)
            state.update(scoring_completed=i+1, scoring_total=len(tasks))
            save_json(state_path, state)
        state["status"] = "smoke_complete" if smoke else "complete"
        if smoke:
            save_json(dest / "workers" / f"smoke_pass_{rank}.json", dict(
                status="passed", plan_sha256=sha256_file(output / "plan.json"),
                runtime=runtime, updated=utc_now().isoformat()))
    except Exception:
        state["status"] = "failed_or_interrupted"
        raise
    finally:
        state["updated"] = utc_now().isoformat()
        save_json(state_path, state)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "worker"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", choices=tuple(MODELS))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--deadline-utc")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output_dir.resolve())
    else:
        if not args.model:
            parser.error("worker requires --model")
        deadline = datetime.fromisoformat(args.deadline_utc) if args.deadline_utc else None
        if deadline is not None and deadline.tzinfo is None:
            parser.error("Deadline must include timezone.")
        worker(args.output_dir.resolve(), args.model, args.rank, deadline, args.smoke)


if __name__ == "__main__":
    main()
