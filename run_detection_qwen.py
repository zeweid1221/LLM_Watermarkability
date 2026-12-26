"""Qwen3 detection runner using the OPT cohort and sampling/evaluation protocol.

Prepare locally without loading weights; run real-model smoke/full jobs on a GPU.
The OPT generation source stays unchanged to preserve its resume contract.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import platform
import time

from run_detection_full import (
    KEY, ROOT, RULES, TAUS, Requests, check_deadline, run_batch, save_json,
    save_npz, utc_now,
)
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproducibility import encode_prompt, sha256_file, validate_tokenizer_identity
from targets import Partition, RULE_IDS, TargetRegistry, kgw_row_seed, stable_seed

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PARTITION = ROOT / "assets/atomic16/qwen3-8b-lfqa5000-v1"
SOURCES = ("run_detection_qwen.py", "run_detection_full.py", "run_detection_pilot.py",
           "targets.py", "reproducibility.py", "build_manifest.py")


def batch_plan(config, shard_index=0, num_shards=1):
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard index/count.")
    groups = [("base", list(RULES), None, config["core_count"] + config["extra_count"])]
    groups += [(f"{r}_tau{t:g}", [r], t, config["core_count"]) for r in RULES for t in TAUS]
    plan, index = [], 0
    for name, rules, tau, count in groups:
        for offset in range(0, count, config["batch_size"]):
            if index % num_shards == shard_index:
                plan.append((name, rules, tau, offset, min(config["batch_size"], count - offset)))
            index += 1
    return plan


class QwenForward:
    """Use per-sequence positions under left padding and only materialize last logits."""

    def __init__(self, model):
        self.model = model

    def __call__(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is not None:
            positions = attention_mask.long().cumsum(-1) - 1
            positions.masked_fill_(attention_mask == 0, 0)
            kwargs["position_ids"] = positions[:, -input_ids.shape[1]:]
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          logits_to_keep=1, **kwargs)


def matched_rows(source, tokenizer, core_count, extra_count):
    original = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    core = [r for r in original if r["cohort"] == "core"][:core_count]
    extra = [r for r in original if r["cohort"] == "extra"][:extra_count]
    if len(core) != core_count or len(extra) != extra_count:
        raise ValueError("The reference manifest does not contain the requested cohort sizes.")
    rows = []
    for index, row in enumerate(core + extra):
        row = dict(row, reference_sample_index=row["sample_index"], sample_index=index)
        row["input_ids"] = encode_prompt(tokenizer, row["prompt"], max_length=160)
        rows.append(row)
    if len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate LFQA source IDs in reference cohort.")
    if len({tuple(r["input_ids"]) for r in rows}) != len(rows):
        raise ValueError("Qwen truncation produces duplicate prompts; review cohort before running.")
    # Do not silently substitute other questions if Qwen has different truncation collisions.
    old = [json.loads(s) for s in (ROOT / "data/lfqa_prompts_5756.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    old_inputs = {tuple(encode_prompt(tokenizer, r["prompt"], max_length=160)) for r in old}
    old_core = [r for r in old if r["split"] == "test"][:core_count]
    if [r["source_id"] for r in core] != [r["source_id"] for r in old_core]:
        raise ValueError("Core cohort differs from the PPL test order.")
    if any(tuple(r["input_ids"]) in old_inputs for r in rows[core_count:]):
        raise ValueError("Extra prompts overlap old inputs after Qwen tokenization.")
    return rows


@torch.inference_mode()
def replay_qwen(model, tokenizer, partition, row, arrays, rules, config, requests):
    # Target masks do not depend on embeddings; avoid a multi-GB summary calculation.
    registry = TargetRegistry(partition, [KEY], torch.zeros(partition.vocab_size, 1))
    device = requests.device
    ids = torch.tensor([row["input_ids"]], device=device)
    past, error = None, 0.0
    generated = arrays["tokens"][0]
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
        if not np.array_equal(masks[:, int(generated[step])].cpu().numpy(), arrays["target_hit"][0, step]):
            raise RuntimeError("Independent target membership replay disagrees.")
        ids = torch.tensor([[int(generated[step])]], device=device)
    if error > 1e-3:
        raise RuntimeError(f"Independent log-mass replay error {error}; do not relax tolerance silently.")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--core-count", type=int, default=256)
    parser.add_argument("--extra-count", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--max-new-batches", type=int)
    parser.add_argument("--deadline-utc")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Require 0 <= shard-index < num-shards.")
    if min(args.core_count, args.horizon, args.batch_size) < 1 or args.extra_count < 0 or args.horizon % 8:
        parser.error("Positive counts and a horizon divisible by eight are required.")
    if args.max_new_batches is not None and args.max_new_batches < 1:
        parser.error("max-new-batches must be positive.")
    deadline = datetime.fromisoformat(args.deadline_utc) if args.deadline_utc else None
    if deadline is not None and deadline.tzinfo is None:
        parser.error("Deadline must include a timezone.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=not args.allow_download)
    partition = Partition.load(PARTITION)
    validate_tokenizer_identity(partition.metadata, tokenizer, context="Qwen detection")
    rows = matched_rows(args.reference_manifest, tokenizer, args.core_count, args.extra_count)
    config = dict(core_count=args.core_count, extra_count=args.extra_count, horizon=args.horizon,
        batch_size=args.batch_size, seed=args.seed, temperature=.75, model=MODEL, revision=REVISION,
        dtype="float32", probability_dtype="float64", rules=list(RULES), taus=list(TAUS), key=KEY,
        max_prompt_tokens=160, reference_error_levels=[.05, .01, .001], protocol_version="qwen_detection_v1",
        attention_implementation="eager", position_ids="attention_mask_cumulative", prompt_format="raw_no_chat_template")
    signature = dict(config=config, source_sha256={s: sha256_file(ROOT / s) for s in SOURCES},
        partition_sha256={p.name: sha256_file(p) for p in sorted(PARTITION.iterdir()) if p.is_file()},
        reference_manifest_sha256=sha256_file(args.reference_manifest))
    if args.num_shards > 1:
        signature["execution"] = dict(num_shards=args.num_shards, shard_index=args.shard_index,
                                      assignment="global_batch_index_modulo")
    contract_path = output / "contract.json"
    if contract_path.exists():
        contract = json.loads(contract_path.read_text())
        if any(contract[k] != v for k, v in signature.items()):
            raise RuntimeError("Resume contract changed; use a separate output directory.")
        if sha256_file(output / "manifest.jsonl") != contract["manifest_sha256"]:
            raise RuntimeError("Saved manifest changed.")
        saved = [json.loads(s) for s in (output / "manifest.jsonl").read_text().splitlines()]
        if saved != rows:
            raise RuntimeError("Retokenized inputs differ from saved inputs.")
    else:
        with (output / "manifest.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        contract = dict(signature, manifest_sha256=sha256_file(output / "manifest.jsonl"),
            python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
            created_utc=utc_now().isoformat(), protocol={
                "null": "Specified Qwen3-8B distribution at temperature 0.75; not arbitrary human text.",
                "alternative": "Minimum-KL control after temperature; float32 model, float64 probabilities; no LoRA.",
                "support": "All tokenizer IDs; extra model output rows excluded before normalization.",
                "length": "Continue after EOS and decisions; also analyze first-EOS censoring.",
                "reuse": "One base continuation per question, shared across detectors.",
                "cohort": "Same LFQA source IDs and order as OPT; retokenized with Qwen, no chat template.",
            })
        save_json(contract_path, contract)
    print(f"Prepared {len(rows)} Qwen inputs; no weights loaded yet.", flush=True)
    if args.prepare_only:
        return
    check_deadline(deadline)
    if not torch.cuda.is_available():
        raise RuntimeError("Run real Qwen inference on a CUDA GPU, not this CPU.")
    free, total = torch.cuda.mem_get_info()
    if free < 38 * 1024**3:
        raise RuntimeError(f"Need >=38 GiB free GPU memory for unquantized float32 smoke test; available {free/1024**3:.1f} GiB.")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
        local_files_only=not args.allow_download, torch_dtype=torch.float32,
        attn_implementation="eager", low_cpu_mem_usage=True).to("cuda").eval()
    forward = QwenForward(model)
    save_json(output / "runtime.json", dict(gpu=torch.cuda.get_device_name(), total_memory=total,
        torch=torch.__version__, transformers=transformers.__version__, model_revision=model.config._commit_hash,
        model_dtype=str(next(model.parameters()).dtype), started_utc=utc_now().isoformat()))
    requests = Requests(partition, len(tokenizer), torch.device("cuda"), args.horizon, len(rows))
    plan = batch_plan(config, args.shard_index, args.num_shards)
    chunks = output / "chunks"
    chunks.mkdir(exist_ok=True)
    complete, new_batches = [], 0
    total_batches = len(plan)
    start, status = time.monotonic(), "running"
    try:
        for name, rules, tau, offset, count in plan:
                path = chunks / f"{name}_{offset:05d}.npz"
                done_path = path.with_suffix(".json")
                if path.exists() and done_path.exists():
                    done = json.loads(done_path.read_text())
                    if sha256_file(path) != done["sha256"]:
                        raise RuntimeError("Chunk checksum mismatch.")
                    complete.append(done)
                    continue
                check_deadline(deadline)
                selected = rows[offset:offset + count]
                arrays = run_batch(forward, tokenizer, requests, selected, rules, tau, config,
                    stable_seed("full-detection", args.seed, name, offset), deadline)
                error = replay_qwen(forward, tokenizer, partition, selected[0], arrays, rules, config, requests) if offset == 0 else None
                save_npz(path, arrays)
                done = dict(file=path.name, group=name, rules=rules, tau=tau, count=len(selected), offset=offset,
                    sha256=sha256_file(path), seconds=float(arrays["seconds"]), replay_error=error,
                    max_conditional_error=float(arrays["conditional_errors"].max()))
                save_json(done_path, done)
                complete.append(done)
                new_batches += 1
                save_json(output / "progress.json", dict(status=status, completed_batches=len(complete),
                    total_batches=total_batches, updated_utc=utc_now().isoformat()))
                print(f"[{len(complete)}/{total_batches}] {path.name}: {float(arrays['seconds']):.1f}s", flush=True)
                if args.max_new_batches and new_batches >= args.max_new_batches:
                    status = "benchmark_paused"
                    raise StopIteration
        status = "complete"
    except StopIteration:
        pass
    except TimeoutError:
        status = "time_budget_exhausted"
    finally:
        if status == "running":
            status = "failed"
        save_json(output / "progress.json", dict(status=status, completed_batches=len(complete),
            total_batches=total_batches, updated_utc=utc_now().isoformat(),
            elapsed_this_process_seconds=time.monotonic() - start))
    print(f"Status: {status}; {len(complete)}/{total_batches} batches", flush=True)


if __name__ == "__main__":
    main()
