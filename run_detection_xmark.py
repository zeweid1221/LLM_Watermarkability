"""Independent, resumable XMark+controller extension to the detection protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproducibility import encode_prompt, sha256_file, tokenizer_identity
from xmark_requests import BITS, KEYS, MESSAGE_SEED, distribution, message_for, reference_mask, target_mask

ROOT = Path(__file__).resolve().parent
TAUS = (.75, .90, .99)
MODELS = {"opt": ("facebook/opt-125m", "27dcfa74d334bc871f3234de431e71c6eeba5dd6"),
          "qwen": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")}
SOURCES = ("run_detection_xmark.py", "xmark_requests.py", "reproducibility.py")


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "big") % (2**63)


def plan(config, rank=0, shards=1):
    if shards < 1 or not 0 <= rank < shards:
        raise ValueError("Invalid worker index.")
    groups = [("base", None, config["core_count"] + config["extra_count"])]
    groups += [(f"xmark_tau{tau:g}", tau, config["core_count"]) for tau in TAUS]
    full = [(name, tau, start, min(config["batch_size"], count - start))
            for name, tau, count in groups for start in range(0, count, config["batch_size"])]
    return [job for index, job in enumerate(full) if index % shards == rank]


def load_inputs(folder):
    meta = json.loads((folder / "input_contract.json").read_text())
    for name, digest in meta["files"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Input checksum mismatch: {name}")
    rows = [json.loads(s) for s in (folder / "manifest.jsonl").read_text().splitlines()]
    with np.load(folder / "base_tokens.npz", allow_pickle=False) as z:
        tokens = z["tokens"].copy()
    if tokens.shape != (len(rows), meta["horizon"]):
        raise ValueError("Invalid base token archive.")
    return meta, rows, tokens


def prepare_inputs(source, destination, model_key):
    """Export only authenticated base token IDs, never old target probabilities."""
    if destination.exists():
        raise ValueError("Input export destination must be new.")
    contract = json.loads((source / "contract.json").read_text())
    progress = json.loads((source / "progress.json").read_text())
    config = contract["config"]
    model, revision = MODELS[model_key]
    if progress["status"] != "complete" or config["model"] != model:
        raise ValueError("Expected completed, model-matched legacy detection run.")
    if (config["core_count"], config["extra_count"], config["horizon"], config["temperature"],
            config["dtype"], config["probability_dtype"]) != (256, 4096, 512, .75, "float32", "float64"):
        raise ValueError("Source is not the agreed full detection protocol.")
    manifest = source / "manifest.jsonl"
    if sha256_file(manifest) != contract["manifest_sha256"]:
        raise ValueError("Changed source manifest.")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    if len(rows) != 4352 or len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected or duplicate cohort.")
    messages = set()
    for index, row in enumerate(rows):
        if row["sample_index"] != index or row["cohort"] != ("core" if index < 256 else "extra"):
            raise ValueError("Changed cohort ordering.")
        if row["input_ids"] != encode_prompt(tokenizer, row["prompt"], max_length=160):
            raise ValueError("Tokenization differs from saved generation inputs.")
        if len(row["input_ids"]) < 2:
            raise ValueError("XMark needs two history tokens.")
        row["message"] = message_for(row["source_id"])
        if row["message"] in messages:
            raise ValueError("32-bit message collision; review before running, do not silently resample.")
        messages.add(row["message"])
    tokens = np.empty((len(rows), 512), dtype=np.int32)
    seen, sources = set(), {}
    for path in sorted((source / "chunks").glob("base_*.json")):
        record = json.loads(path.read_text())
        artifact = source / "chunks" / record["file"]
        if record["group"] != "base" or record["tau"] is not None or sha256_file(artifact) != record["sha256"]:
            raise ValueError("Invalid base chunk receipt.")
        with np.load(artifact, allow_pickle=False) as z:
            indices, value = z["sample_indices"], z["tokens"]
            if value.shape != (record["count"], 512) or not np.array_equal(indices, np.arange(record["offset"], record["offset"] + record["count"])):
                raise ValueError("Invalid base chunk assignment.")
            if set(map(int, indices)) & seen or (indices < 0).any() or (indices >= len(rows)).any():
                raise ValueError("Duplicate/out-of-range base sample.")
            if (value < 0).any() or (value >= len(tokenizer)).any():
                raise ValueError("Invalid generated token.")
            tokens[indices] = value
            seen.update(map(int, indices))
        sources[path.name] = record["sha256"]
    if seen != set(range(len(rows))):
        raise ValueError("Missing base samples.")
    destination.mkdir(parents=True)
    (destination / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    save_npz(destination / "base_tokens.npz", tokens=tokens)
    save_json(destination / "input_contract.json", dict(model=model, revision=revision,
        tokenizer=tokenizer_identity(tokenizer), eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, core_count=256, extra_count=4096, horizon=512,
        temperature=.75, message_seed=MESSAGE_SEED, bits=BITS, keys=list(KEYS),
        source_contract=contract, source_contract_sha256=sha256_file(source / "contract.json"),
        source_base_chunks=sources, files={n: sha256_file(destination / n) for n in ("manifest.jsonl", "base_tokens.npz")}))
    print(f"Exported {len(rows)} base trajectories and assigned messages: {destination}")


class Forward:
    def __init__(self, model, qwen=False):
        self.model, self.qwen = model, qwen

    def __call__(self, ids, attention, past):
        kwargs = {}
        if self.qwen:
            positions = attention.cumsum(-1) - 1
            positions.masked_fill_(attention == 0, 0)
            kwargs = dict(position_ids=positions[:, -ids.shape[1]:], logits_to_keep=1)
        return self.model(input_ids=ids, attention_mask=attention, past_key_values=past,
                          use_cache=True, return_dict=True, **kwargs)


@torch.inference_mode()
def run_batch(forward, rows, config, device, forced=None, tau=None, seed=0, reference=False, deadline=None):
    n, h, vocab = len(rows), config["horizon"], config["vocab_size"]
    width = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((n, width), config["pad_token_id"], dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    previous = []
    for i, row in enumerate(rows):
        prompt = row["input_ids"]
        ids[i, -len(prompt):] = torch.tensor(prompt, device=device)
        attention[i, -len(prompt):] = 1
        previous.append(prompt[-2:])
    if forced is not None and forced.shape != (n, h):
        raise ValueError("Forced-token shape mismatch.")
    if forced is not None and ((forced < 0).any() or (forced >= vocab).any()):
        raise ValueError("Forced token outside vocabulary.")
    stats = torch.empty((n, h, 5), dtype=torch.float64, device=device)
    tokens = np.empty((n, h), dtype=np.int32)
    blocks = np.empty((n, h), dtype=np.uint8)
    generator = torch.Generator(device=device).manual_seed(seed)
    past, max_error, started = None, 0., time.monotonic()
    for step in range(h):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Time budget reached; completed chunks preserved.")
        masks = []
        for i, row in enumerate(rows):
            if reference:
                mask = reference_mask(vocab, previous[i], row["message"])
                block = sum(previous[i]) % 16
            else:
                mask, block, _ = target_mask(vocab, previous[i], row["message"])
            masks.append(mask)
            blocks[i, step] = block
        mask = torch.stack(masks).to(device)
        out = forward(ids, attention, past)
        past = out.past_key_values
        q, lm, lo, cost, delta, error = distribution(out.logits[:, -1, :vocab], mask, tau, config["temperature"])
        max_error = max(max_error, float(error))
        chosen = torch.multinomial(q, 1, generator=generator) if forced is None else torch.as_tensor(forced[:, step:step+1].copy(), device=device, dtype=torch.long)
        hit = mask.gather(1, chosen).squeeze(1)
        stats[:, step] = torch.stack((lm, lo, hit.double(), cost, delta), -1)
        token = chosen[:, 0].cpu().numpy()
        tokens[:, step] = token
        previous = [[p[-1], int(v)] for p, v in zip(previous, token)]
        ids = chosen
        attention = torch.cat((attention, torch.ones_like(chosen)), 1)
    values = stats.cpu().numpy()
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite trajectory.")
    return dict(tokens=tokens, log_m=values[:, :, 0:1], log_out=values[:, :, 1:2],
        target_hit=values[:, :, 2:3].astype(np.uint8), cost=values[:, :, 3], delta=values[:, :, 4],
        message_blocks=blocks, sample_indices=np.array([r["sample_index"] for r in rows]),
        conditional_errors=np.array([max_error]), seconds=np.array(time.monotonic() - started))


def check_replay(forward, row, arrays, config, device, tau):
    h = min(config["horizon"], 96)
    replay = run_batch(forward, [row], dict(config, horizon=h), device,
                       forced=arrays["tokens"][:1, :h], tau=tau, reference=True)
    if not np.array_equal(replay["target_hit"], arrays["target_hit"][:1, :h]):
        raise RuntimeError("Independent membership replay failed.")
    error = max(float(np.max(np.abs(replay[k] - arrays[k][:1, :h]))) for k in ("log_m", "log_out"))
    if error > 1e-3:
        raise RuntimeError(f"Independent log-mass replay failed: {error}")
    return error


def receipt(path, job):
    name, tau, offset, count = job
    meta = path.with_suffix(".json")
    if not path.exists() or not meta.exists():
        return None
    r = json.loads(meta.read_text())
    if (r["group"], r["tau"], r["offset"], r["count"], r["file"]) != (name, tau, offset, count, path.name) or sha256_file(path) != r["sha256"]:
        raise RuntimeError("Chunk receipt/checksum mismatch.")
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["sample_indices"], np.arange(offset, offset + count)):
            raise RuntimeError("Wrong sample IDs in chunk.")
    return r


def ensure_contract(output, signature):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "contract.json"
    if path.exists():
        if json.loads(path.read_text()) != signature:
            raise RuntimeError("Resume contract changed; use a new output directory.")
    else:
        save_json(path, signature)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--source-run", type=Path)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--max-new-batches", type=int)
    p.add_argument("--hours", type=float, default=22.)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--core-count", type=int, default=256)
    p.add_argument("--extra-count", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=512)
    args = p.parse_args()
    if args.prepare_only:
        if args.source_run is None:
            p.error("--prepare-only requires --source-run")
        prepare_inputs(args.source_run, args.inputs, args.model)
        return
    if args.output_dir is None:
        p.error("--output-dir is required")
    batch = args.batch_size or (32 if args.model == "opt" else 2)
    if not (1 <= args.core_count <= 256 and 0 <= args.extra_count <= 4096 and 1 <= args.horizon <= 512 and batch > 0 and args.hours > 0):
        p.error("Invalid sizes/time budget")
    if args.max_new_batches is not None and args.max_new_batches < 1:
        p.error("max-new-batches must be positive")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    meta, original, base = load_inputs(args.inputs)
    model_name, revision = MODELS[args.model]
    if (meta["model"], meta["revision"], meta["keys"], meta["bits"], meta["message_seed"]) != (model_name, revision, list(KEYS), BITS, MESSAGE_SEED):
        raise ValueError("Input protocol mismatch")
    indices = list(range(args.core_count)) + list(range(256, 256 + args.extra_count))
    rows = [dict(original[j], source_sample_index=j, sample_index=i) for i, j in enumerate(indices)]
    base = base[indices, :args.horizon]
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=not args.allow_download)
    identity = tokenizer_identity(tokenizer)
    if any(identity[k] != meta["tokenizer"][k] for k in ("tokenizer_vocab_size", "tokenizer_vocab_sha256")):
        raise ValueError("Tokenizer changed")
    config = dict(model=model_name, revision=revision, core_count=args.core_count, extra_count=args.extra_count,
        horizon=args.horizon, batch_size=batch, temperature=.75, vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, bits=BITS, keys=list(KEYS),
        message_seed=MESSAGE_SEED, generation_seed=20261202, rules=["xmark"], taus=list(TAUS),
        dtype="float32", probability_dtype="float64", protocol="xmark_known_message_v1")
    jobs = plan(config, args.shard_index, args.num_shards)
    signature = dict(config=config, inputs_sha256=sha256_file(args.inputs / "input_contract.json"),
        source_sha256={s: sha256_file(ROOT / s) for s in SOURCES},
        execution=dict(num_shards=args.num_shards, shard_index=args.shard_index),
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__)
    manifest_text = "".join(json.dumps(r) + "\n" for r in rows)
    signature["manifest_sha256"] = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    output = args.output_dir
    ensure_contract(output, signature)
    manifest = output / "manifest.jsonl"
    if manifest.exists() and manifest.read_text() != manifest_text:
        raise ValueError("Saved worker manifest changed")
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(manifest_text)
    chunks = output / "chunks"
    chunks.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU for this production runner.")
    if args.model == "qwen" and torch.cuda.mem_get_info()[0] < 38 * 1024**3:
        raise RuntimeError("Qwen float32 requires at least 38 GiB free GPU memory.")
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision,
        local_files_only=not args.allow_download, torch_dtype=torch.float32,
        attn_implementation="eager").to("cuda").eval()
    forward = Forward(model, args.model == "qwen")
    runtime = dict(gpu=torch.cuda.get_device_name(), model_revision=model.config._commit_hash,
                   model_dtype=str(next(model.parameters()).dtype))
    runtime_path = output / "runtime.json"
    if runtime_path.exists() and json.loads(runtime_path.read_text()) != runtime:
        raise RuntimeError("Inference runtime changed; use a new output directory.")
    save_json(runtime_path, runtime)
    completed, added, status = 0, 0, "running"
    deadline = time.monotonic() + args.hours * 3600
    try:
        for job in jobs:
            name, tau, offset, count = job
            path = chunks / f"{name}_{offset:05d}.npz"
            if receipt(path, job) is not None:
                completed += 1
                continue
            selected = rows[offset:offset+count]
            arrays = run_batch(forward, selected, config, "cuda", tau=tau,
                forced=base[offset:offset+count] if tau is None else None,
                seed=seed_for(config["generation_seed"], args.model, name, offset), deadline=deadline)
            error = check_replay(forward, selected[0], arrays, config, "cuda", tau) if added == 0 or offset == 0 else None
            save_npz(path, **arrays)
            save_json(path.with_suffix(".json"), dict(file=path.name, group=name, tau=tau, rules=["xmark"],
                offset=offset, count=count, sha256=sha256_file(path), replay_error=error,
                max_conditional_error=float(arrays["conditional_errors"].max()), seconds=float(arrays["seconds"])))
            completed += 1
            added += 1
            print(f"[{completed}/{len(jobs)}] {path.name}: {float(arrays['seconds']):.1f}s", flush=True)
            save_json(output / "progress.json", dict(status=status, completed_batches=completed, total_batches=len(jobs)))
            if args.max_new_batches and added >= args.max_new_batches:
                status = "benchmark_paused"
                break
        else:
            status = "complete"
    except TimeoutError:
        status = "time_budget_exhausted"
    finally:
        if status == "running":
            status = "failed"
        save_json(output / "progress.json", dict(status=status, completed_batches=completed, total_batches=len(jobs)))
    print(f"Status: {status}")
    if status not in ("complete", "benchmark_paused"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
