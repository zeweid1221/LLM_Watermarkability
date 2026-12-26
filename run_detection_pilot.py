"""Local, inference-only test of Section 4 against a specified base-model null."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproducibility import encode_prompt, sha256_file, validate_tokenizer_identity
from targets import Partition, RULE_IDS, TargetRegistry, make_rule_schedule, stable_seed

ROOT = Path(__file__).resolve().parent
STATIC_RULES = ("binary", "unigram", "cw_abcd", "ecc")


def project_distribution(logits, mask, tau, temperature=1.0):
    """Project the actual sampling distribution, without clipping mass or bias."""
    if not 0 < tau < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Require 0 < tau < 1 and a positive finite temperature.")
    if mask.shape != logits.shape or mask.dtype != torch.bool:
        raise ValueError("The boolean target mask must match the logits.")
    if not bool((mask.any(-1) & (~mask).any(-1)).all()):
        raise ValueError("Each target must be a nonempty proper set.")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Logits on the common vocabulary must be finite.")
    log_p = torch.log_softmax(logits.double() / temperature, dim=-1)
    log_m = torch.logsumexp(log_p.masked_fill(~mask, -torch.inf), dim=-1)
    log_out = torch.logsumexp(log_p.masked_fill(mask, -torch.inf), dim=-1)
    active = log_m < math.log(tau)
    hit = torch.where(active, math.log(tau) - log_m, 0.0)
    miss = torch.where(active, math.log1p(-tau) - log_out, 0.0)
    log_e = torch.where(mask, hit[:, None], miss[:, None])
    p = log_p.exp()
    q = (log_p + log_e).exp()
    mass = log_m.exp()
    r = torch.where(active, tau, mass)
    cost = torch.where(active, tau * hit + (1 - tau) * miss, 0.0)
    return dict(p=p, q=q, log_p=log_p, log_e=log_e, mass=mass, r=r,
                cost=cost, delta=hit - miss, hit_log_e=hit, miss_log_e=miss)


def first_exit(scores, alpha, beta):
    """First boundary crossing; subsequent crossings do not change a decision."""
    values = np.asarray(scores, dtype=float)
    if not 0 < alpha < 1 or not 0 < beta < 1 or alpha + beta >= 1:
        raise ValueError("Require positive error levels whose sum is below one.")
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Scores must be a finite sequence-by-time matrix.")
    upper, lower = math.log(1 / alpha), math.log(beta)
    crossed = (values >= upper) | (values <= lower)
    decided = crossed.any(axis=1)
    index = crossed.argmax(axis=1)
    decision = np.full(len(values), -1, dtype=np.int8)
    decision[decided] = (values[np.arange(len(values)), index] >= upper)[decided]
    time_observed = np.where(decided, index + 1, values.shape[1])
    return decision, time_observed


def wilson_interval(successes, n):
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def summarize(trace, mode, alpha, beta):
    scores = np.cumsum(trace["log_e"], axis=1)
    costs = np.cumsum(trace["cost"], axis=1)
    decision, observed = first_exit(scores, alpha, beta)
    expected = 1 if mode == "qstar" else 0
    correct, wrong, censored = decision == expected, decision == 1 - expected, decision < 0
    n = len(decision)
    ci = wilson_interval(int(wrong.sum()), n)
    gap = scores[:, -1] - costs[:, -1]
    selected_costs = costs[np.arange(n), observed - 1]
    return dict(
        mode=mode, n=n, alpha=alpha, beta=beta, horizon=scores.shape[1],
        correct_count=int(correct.sum()), wrong_count=int(wrong.sum()),
        undecided_count=int(censored.sum()), correct_rate=float(correct.mean()),
        wrong_rate=float(wrong.mean()), undecided_rate=float(censored.mean()),
        wrong_rate_wilson95_low=ci[0], wrong_rate_wilson95_high=ci[1],
        mean_observed_tokens=float(observed.mean()),
        median_tokens_given_correct=float(np.median(observed[correct])) if correct.any() else None,
        mean_tokens_given_correct=float(observed[correct].mean()) if correct.any() else None,
        mean_accumulated_cost_at_observed_stop=float(selected_costs.mean()),
        mean_cost_per_token=float(trace["cost"].mean()),
        mean_log_e_per_token=float(trace["log_e"].mean()),
        mean_native_mass=float(trace["mass"].mean()),
        token_adherence=float(trace["target_hit"].mean()),
        mean_final_S=float(scores[:, -1].mean()), mean_final_C=float(costs[:, -1].mean()),
        mean_final_S_minus_C=float(gap.mean()),
        se_final_S_minus_C=float(gap.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_masks(registry, rule, vocab_size, device):
    codes = [0, 1, 2, 3] if rule in ("cw_abcd", "ecc") else [0, 1]
    n = len(codes)
    return registry.mixed_masks(
        torch.zeros(n, dtype=torch.long), torch.tensor(codes),
        torch.full((n,), RULE_IDS[rule]), torch.full((n,), -1), device=device,
    )[:, :vocab_size]


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, schedules, masks, args, mode, tau, seed):
    device = next(model.parameters()).device
    n = len(prompts)
    width = max(map(len, prompts))
    ids = torch.full((n, width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        ids[row, -len(prompt):] = torch.tensor(prompt, device=device)
        attention[row, -len(prompt):] = 1
    codes = torch.as_tensor(schedules, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    fields = ("mass", "cost", "log_e", "target_hit", "delta", "sample_target_mass")
    values = torch.empty((n, args.max_new_tokens, len(fields)), dtype=torch.float64, device=device)
    tokens = torch.empty((n, args.max_new_tokens), dtype=torch.long, device=device)
    max_errors = torch.zeros(4, dtype=torch.float64, device=device)
    past = None
    for step in range(args.max_new_tokens):
        out = model(input_ids=ids, attention_mask=attention, past_key_values=past,
                    use_cache=True, return_dict=True)
        past = out.past_key_values
        mask = masks[codes[:, step]]
        stats = project_distribution(out.logits[:, -1, :len(tokenizer)], mask,
                                     tau, args.temperature)
        distribution = stats["p"] if mode == "p0" else stats["q"]
        token = torch.multinomial(distribution, 1, generator=generator)
        hit = mask.gather(1, token).squeeze(1)
        increment = stats["log_e"].gather(1, token).squeeze(1)
        values[:, step] = torch.stack([
            stats["mass"], stats["cost"], increment, hit.double(), stats["delta"],
            stats["mass"] if mode == "p0" else stats["r"],
        ], dim=-1)
        tokens[:, step] = token.squeeze(1)
        # These are conditional identities, not a noisy sample mean of an e-process.
        errors = torch.stack([
            (stats["q"].sum(-1) - 1).abs().max(),
            ((stats["q"] * mask).sum(-1) - stats["r"]).abs().max(),
            ((stats["q"] * stats["log_e"]).sum(-1) - stats["cost"]).abs().max(),
            ((stats["q"] * (-stats["log_e"]).exp()).sum(-1) - 1).abs().max(),
        ])
        max_errors = torch.maximum(max_errors, errors)
        ids = token
        attention = torch.cat((attention, torch.ones_like(token)), dim=1)
    array = values.cpu().numpy()
    trace = {name: array[:, :, i] for i, name in enumerate(fields)}
    trace["tokens"] = tokens.cpu().numpy()
    return trace, max_errors.cpu().numpy()


@torch.inference_mode()
def replay_first(model, prompt, trace, schedules, masks, args, tau, vocab_size):
    """Re-score from observed tokens with a fresh cache, as a separate verifier."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt], device=device)
    past = None
    differences = []
    for step, token in enumerate(trace["tokens"][0]):
        out = model(input_ids=ids, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        mask = masks[[int(schedules[0, step])]]
        stats = project_distribution(out.logits[:, -1, :vocab_size], mask, tau, args.temperature)
        differences.append(abs(float(stats["log_e"][0, int(token)]) - trace["log_e"][0, step]))
        ids = torch.tensor([[int(token)]], device=device)
    return max(differences)


def plot_results(output, groups, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rules = list(dict.fromkeys(g["rule"] for g in groups))
    taus = sorted({g["tau"] for g in groups})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(len(rules), len(taus), squeeze=False,
                             figsize=(4.1 * len(taus), 2.9 * len(rules)), constrained_layout=True)
    for group in groups:
        if group["mode"] != "qstar":
            continue
        trace = np.load(output / group["trace_file"], allow_pickle=False)
        score = np.cumsum(trace["log_e"], axis=1)
        cost = np.cumsum(trace["cost"], axis=1)
        ax = axes[rules.index(group["rule"]), taus.index(group["tau"])]
        x = np.arange(1, score.shape[1] + 1)
        mean = score.mean(0)
        se = score.std(0, ddof=1) / math.sqrt(len(score)) if len(score) > 1 else np.zeros(len(x))
        ax.plot(x, cost.mean(0), color="#8b1e3f", label="Mean accumulated cost")
        ax.plot(x, mean, color="#186c82", linestyle="--", label="Mean log-evidence")
        ax.fill_between(x, mean - 1.96 * se, mean + 1.96 * se, color="#186c82", alpha=.15)
        ax.set(title=f"{group['rule']} | tau={group['tau']}", xlabel="Generated tokens", ylabel="Nats")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Minimum-cost sampler: expected evidence growth equals accumulated cost")
    fig.savefig(output / "cost_vs_evidence.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(rules), squeeze=False, figsize=(4.3 * len(rules), 3.5),
                             constrained_layout=True)
    for i, rule in enumerate(rules):
        ax = axes[0, i]
        for group in groups:
            if group["rule"] != rule or group["mode"] != "qstar":
                continue
            trace = np.load(output / group["trace_file"], allow_pickle=False)
            row = next(s for s in summaries if s["rule"] == rule and s["tau"] == group["tau"]
                       and s["mode"] == "qstar")
            decision, observed = first_exit(np.cumsum(trace["log_e"], axis=1), row["alpha"], row["beta"])
            x = np.arange(1, trace["log_e"].shape[1] + 1)
            rate = ((decision[:, None] == 1) & (observed[:, None] <= x)).mean(0)
            ax.plot(x, rate, label=f"tau={group['tau']}")
        ax.set(title=rule, xlabel="Generated tokens", ylabel="Correctly detected fraction", ylim=(0, 1.03))
        ax.legend(fontsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("First-exit detection: wrong decisions are not counted as later detections")
    fig.savefig(output / "detection_by_length.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/opt-125m")
    parser.add_argument("--partition-dir", type=Path, default=ROOT / "assets/atomic16/opt-125m-lfqa5000-v1")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/lfqa_prompts_5756.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rules", nargs="+", choices=STATIC_RULES, default=["binary", "cw_abcd", "ecc"])
    parser.add_argument("--taus", nargs="+", type=float, default=[.75, .9, .99])
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-prompt-tokens", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--beta", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    first_exit(np.zeros((1, 1)), args.alpha, args.beta)
    if any(not 0 < t < 1 for t in args.taus) or not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Invalid tau or temperature.")
    if min(args.num_prompts, args.max_new_tokens, args.max_prompt_tokens, args.batch_size) < 1:
        parser.error("Counts must be positive.")
    if "ecc" in args.rules and args.max_new_tokens % 8:
        parser.error("ECC needs a horizon divisible by eight.")
    if len(set(args.rules)) != len(args.rules) or len(set(args.taus)) != len(args.taus):
        parser.error("Rules and taus must be unique.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager",
    ).to(args.device).eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.max_prompt_tokens + args.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Requested sequence exceeds the model context length.")
    partition = Partition.load(args.partition_dir)
    validate_tokenizer_identity(partition.metadata, tokenizer, context="Detection partition")
    if partition.vocab_size != model.get_output_embeddings().weight.shape[0]:
        raise ValueError("Partition/model vocabulary mismatch.")
    registry = TargetRegistry(partition, [900000], model.get_input_embeddings().weight)
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [r for r in records if r["split"] == "test"]
    if args.num_prompts > len(records):
        raise ValueError("Not enough held-out test prompts.")
    order = np.random.default_rng(args.seed).permutation(len(records))[:args.num_prompts]
    records = [records[int(i)] for i in order]
    if len({r["prompt"] for r in records}) != len(records):
        raise ValueError("Duplicate selected prompts.")
    prompts = [encode_prompt(tokenizer, r["prompt"], max_length=args.max_prompt_tokens) for r in records]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    metadata = {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "model_commit": model.config._commit_hash,
        "git_head": revision.stdout.strip(), "device": str(next(model.parameters()).device),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "model_dtype": "float32", "probability_dtype": "float64", "key": 900000,
        "manifest_sha256": sha256_file(args.manifest),
        "source_sha256": {name: sha256_file(ROOT / name) for name in
                          ("run_detection_pilot.py", "targets.py", "reproducibility.py")},
        "partition_sha256": {p.name: sha256_file(p) for p in sorted(args.partition_dir.iterdir()) if p.is_file()},
        "selected_manifest_indices": [r["manifest_index"] for r in records],
        "protocol": {
            "null": "specified base model on the same observed prefix, not generic human text",
            "alternative": "minimum-KL controller only; no adapter or training",
            "support": "all tokenizer token IDs; unused output-embedding rows excluded before normalization",
            "sampling": "temperature applied before projection; no top-k/top-p, mass clamp, or bias cap",
            "horizon": "fixed token horizon; EOS is recorded but does not terminate this pilot",
            "stopping": "first exit of two-sided boundaries; uncrossed trajectories remain undecided",
            "continuation": "generation continues after the decision solely for fixed-horizon evidence curves",
            "request": "static schedules fixed before sampling; ECC payload known to verifier",
            "rng": "independent seed per rule/tau/mode/batch; batch size is part of reproducibility",
            "interpretation": "pilot only; no empirical certification of rare errors or general stopping-time bounds",
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    summaries, groups, diagnostics, sequence_rows = [], [], [], []
    for rule in args.rules:
        masks = build_masks(registry, rule, len(tokenizer), torch.device(args.device))
        _, schedules = make_rule_schedule(rule, len(prompts), args.max_new_tokens,
                                           seed=stable_seed("detection-schedule", args.seed, rule), key_count=1)
        for tau in args.taus:
            for mode in ("p0", "qstar"):
                label = f"{rule}_tau{tau:g}_{mode}"
                print(f"Starting {label}", flush=True)
                pieces = []
                errors = np.zeros(4)
                replay_error = None
                for offset in range(0, len(prompts), args.batch_size):
                    batch_prompts = prompts[offset:offset + args.batch_size]
                    batch_schedules = schedules[offset:offset + args.batch_size]
                    trace, local_errors = generate_batch(
                        model, tokenizer, batch_prompts, batch_schedules, masks, args, mode, tau,
                        stable_seed("detection-sampling", args.seed, rule, tau, mode, offset),
                    )
                    pieces.append(trace)
                    errors = np.maximum(errors, local_errors)
                    if offset == 0:
                        replay_error = replay_first(model, batch_prompts[0], trace, batch_schedules,
                                                    masks, args, tau, len(tokenizer))
                    print(f"  {min(offset + args.batch_size, len(prompts))}/{len(prompts)} sequences", flush=True)
                trace = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
                if not all(np.isfinite(v).all() for v in trace.values()):
                    raise RuntimeError(f"Nonfinite trace in {label}.")
                if errors.max() > 1e-9 or replay_error > 1e-3:
                    raise RuntimeError(f"Distribution/replay checks failed: {errors}, {replay_error}")
                np.savez_compressed(output / f"{label}.npz", **trace, target_codes=schedules,
                                    manifest_indices=np.array(metadata["selected_manifest_indices"]))
                group = dict(rule=rule, tau=tau, mode=mode, trace_file=f"{label}.npz")
                groups.append(group)
                row = dict(rule=rule, tau=tau, **summarize(trace, mode, args.alpha, args.beta))
                summaries.append(row)
                diagnostics.append(dict(rule=rule, tau=tau, mode=mode,
                    q_normalization_max_error=errors[0], target_mass_max_error=errors[1],
                    drift_cost_max_error=errors[2], reverse_factor_max_error=errors[3],
                    independent_replay_log_e_max_error=replay_error))
                decision, stop = first_exit(np.cumsum(trace["log_e"], axis=1), args.alpha, args.beta)
                for i, record in enumerate(records):
                    eos = np.flatnonzero(trace["tokens"][i] == tokenizer.eos_token_id)
                    sequence_rows.append(dict(rule=rule, tau=tau, mode=mode,
                        manifest_index=record["manifest_index"], decision=int(decision[i]),
                        observed_tokens=int(stop[i]), censored=bool(decision[i] < 0),
                        first_eos_token=int(eos[0] + 1) if len(eos) else None))
                write_csv(output / "summary.csv", summaries)
                write_csv(output / "diagnostics.csv", diagnostics)
                write_csv(output / "decisions.csv", sequence_rows)
                (output / "groups.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
                print(f"  correct={row['correct_count']} wrong={row['wrong_count']} "
                      f"undecided={row['undecided_count']} mean observed tokens={row['mean_observed_tokens']:.2f}", flush=True)
    plot_results(output, groups, summaries)
    metadata["elapsed_seconds"] = time.monotonic() - start
    metadata["status"] = "complete"
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Completed in {metadata['elapsed_seconds']:.1f}s: {output}", flush=True)


if __name__ == "__main__":
    main()
