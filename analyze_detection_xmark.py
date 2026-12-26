"""Strictly validate all XMark workers; use the existing detection estimands."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from analyze_detection_full import BUDGETS, LEVELS, evaluate, increments
from analyze_detection_cost_length import crossing_times, paired_stats
from run_detection_pilot import first_exit, write_csv
from run_detection_xmark import ROOT, TAUS, plan, receipt, save_json
from reproducibility import sha256_file


def collect(root, shards):
    contracts, records, runtimes = [], [], []
    traces = {}
    for rank in range(shards):
        folder = root / f"worker_{rank}"
        c = json.loads((folder / "contract.json").read_text())
        if c["execution"] != dict(num_shards=shards, shard_index=rank):
            raise ValueError("Wrong worker assignment")
        fields = ("config", "inputs_sha256", "source_sha256", "manifest_sha256", "python", "torch", "transformers")
        if contracts and any(c[k] != contracts[0][k] for k in fields):
            raise ValueError("Worker contracts differ")
        if sha256_file(folder / "manifest.jsonl") != c["manifest_sha256"]:
            raise ValueError("Manifest changed")
        runtime = json.loads((folder / "runtime.json").read_text())
        if runtimes and runtime != runtimes[0]:
            raise ValueError("Worker inference runtimes differ")
        runtimes.append(runtime)
        contracts.append(c)
        jobs = plan(c["config"], rank, shards)
        progress = json.loads((folder / "progress.json").read_text())
        if progress != dict(status="complete", completed_batches=len(jobs), total_batches=len(jobs)):
            raise ValueError("Worker is not complete")
        expected = {f"{name}_{offset:05d}" for name, _, offset, _ in jobs}
        for suffix in ("*.json", "*.npz"):
            if {p.stem for p in (folder / "chunks").glob(suffix)} != expected:
                raise ValueError("Missing or extra chunks")
        cfg = c["config"]
        for job in jobs:
            name, tau, offset, count = job
            path = folder / "chunks" / f"{name}_{offset:05d}.npz"
            r = receipt(path, job)
            if r is None or r["rules"] != ["xmark"] or r["max_conditional_error"] > 1e-9:
                raise ValueError("Invalid chunk validation")
            if r["replay_error"] is not None and r["replay_error"] > 1e-3:
                raise ValueError("Replay tolerance exceeded")
            with np.load(path, allow_pickle=False) as z:
                a = {k: z[k].copy() for k in ("tokens", "log_m", "log_out", "target_hit", "sample_indices", "cost", "delta", "message_blocks", "conditional_errors")}
            h = cfg["horizon"]
            if a["tokens"].shape != (count, h) or any(a[k].shape != (count, h, 1) for k in ("log_m", "log_out", "target_hit")):
                raise ValueError("Wrong trajectory shapes")
            if any(not np.isfinite(v).all() for v in a.values()):
                raise ValueError("Nonfinite trajectory")
            if (a["tokens"] < 0).any() or (a["tokens"] >= cfg["vocab_size"]).any() or not np.isin(a["target_hit"], (0, 1)).all():
                raise ValueError("Invalid token or membership")
            if np.max(np.abs(np.exp(a["log_m"]) + np.exp(a["log_out"]) - 1)) > 1e-10:
                raise ValueError("Probabilities not normalized")
            if float(a["conditional_errors"].max()) != r["max_conditional_error"]:
                raise ValueError("Validation receipt differs from chunk")
            if tau is not None:
                _, cost = increments(a["log_m"][:, :, 0], a["log_out"][:, :, 0], a["target_hit"][:, :, 0], tau)
                if not np.allclose(cost, a["cost"], rtol=0, atol=1e-10):
                    raise ValueError("Recorded cost disagrees with masses")
            traces.setdefault(name, []).append(a)
            records.append(r)
    full = {}
    for name, chunks in traces.items():
        data = {k: np.concatenate([a[k] for a in chunks]) for k in chunks[0] if k != "conditional_errors"}
        order = np.argsort(data["sample_indices"])
        data = {k: v[order] for k, v in data.items()}
        count = cfg["core_count"] + cfg["extra_count"] if name == "base" else cfg["core_count"]
        if not np.array_equal(data["sample_indices"], np.arange(count)):
            raise ValueError("Missing/duplicate condition samples")
        full[name] = data
    if set(full) != {"base", *(f"xmark_tau{t:g}" for t in TAUS)}:
        raise ValueError("Missing conditions")
    return contracts[0], full, records


def analyze(root, destination, shards):
    contract, full, records = collect(root, shards)
    config = contract["config"]
    destination.mkdir(parents=True, exist_ok=True)
    summary, decisions, curves, evidence, pairs, lengths = [], [], [], [], [], []
    horizon, core = config["horizon"], config["core_count"]
    budgets = sorted(set([b for b in BUDGETS if b <= horizon] + [horizon]))
    for tau in TAUS:
        for mode, cohort in (("qstar", "core"), ("p0", "core"), ("p0", "extra")):
            if cohort == "extra" and not config["extra_count"]:
                continue
            source = full["base" if mode == "p0" else f"xmark_tau{tau:g}"]
            select = source["sample_indices"] < core if cohort == "core" else source["sample_indices"] >= core
            a = {k: v[select] for k, v in source.items()}
            ell, cost = increments(a["log_m"][:, :, 0], a["log_out"][:, :, 0], a["target_hit"][:, :, 0], tau)
            S, C = ell.cumsum(1), cost.cumsum(1)
            eos = a["tokens"] == config["eos_token_id"]
            ends = np.where(eos.any(1), eos.argmax(1) + 1, horizon)
            n = len(S)
            for level in LEVELS:
                for budget in budgets:
                    for censor in (False, True):
                        row, d, T = evaluate(S, ends, mode, level, budget, censor)
                        row.update(mode=mode, cohort=cohort, rule="xmark", tau=tau,
                                   tpr=row["correct_rate"] if mode == "qstar" else None,
                                   fpr=row["wrong_rate"] if mode == "p0" else None)
                        summary.append(row)
                        if budget != horizon:
                            continue
                        for i in range(n):
                            decisions.append(dict(mode=mode, cohort=cohort, tau=tau, level=level,
                                policy=row["policy"], sample_index=int(a["sample_indices"][i]),
                                decision=int(d[i]), observed_tokens=int(T[i])))
                        if mode == "qstar":
                            bound = ends if censor else np.full(n, horizon)
                            reached, TC = crossing_times(C, math.log(1 / level), bound)
                            paired = (d == 1) & reached
                            stat = paired_stats(T[paired], TC[paired])
                            lengths.append(dict(tau=tau, level=level, policy=row["policy"], total=n,
                                wrong=int((d == 0).sum()), undecided=int((d < 0).sum()),
                                cost_unreached=int((~reached).sum()), correct_cost_unreached=int(((d == 1) & ~reached).sum()), **stat))
                            for i in range(n):
                                pairs.append(dict(tau=tau, level=level, policy=row["policy"],
                                    sample_index=int(a["sample_indices"][i]), decision=int(d[i]),
                                    T=int(T[i]), TC=int(TC[i]) if reached[i] else None, paired=bool(paired[i])))
                d, T = first_exit(S, level, level)
                for t in range(1, horizon + 1):
                    curves.append(dict(mode=mode, cohort=cohort, tau=tau, level=level, token=t,
                        positive_rate=float(((d == 1) & (T <= t)).mean()),
                        negative_rate=float(((d == 0) & (T <= t)).mean()),
                        undecided_rate=float(((d < 0) | (T > t)).mean())))
            if mode == "qstar":
                for t in range(horizon):
                    diff = S[:, t] - C[:, t]
                    evidence.append(dict(tau=tau, token=t+1, mean_C=float(C[:, t].mean()),
                        mean_S=float(S[:, t].mean()), mean_difference=float(diff.mean()),
                        paired_se=float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
                        mean_step_cost=float(cost[:, t].mean()), zero_cost_fraction=float((cost[:, t] == 0).mean())))
    for name, rows in (("metrics", summary), ("decisions", decisions), ("detection_curves", curves),
                       ("evidence_curves", evidence), ("cost_length_pairs", pairs), ("cost_length_summary", lengths)):
        # Some empty paired groups have fewer fields; use the union of keys.
        keys = list(dict.fromkeys(k for row in rows for k in row))
        write_csv(destination / f"{name}.csv", [{k: r.get(k) for k in keys} for r in rows])
    primary = [r for r in summary if r["alpha"] == .01 and r["budget"] == horizon and r["policy"] == "fixed_horizon"]
    write_csv(destination / "primary_results.csv", primary)
    save_json(destination / "analysis_audit.json", dict(model=config["model"], batch_count=len(records),
        sequence_count=sum(r["count"] for r in records), config=config,
        max_conditional_error=max(r["max_conditional_error"] for r in records),
        max_replay_error=max((r["replay_error"] or 0) for r in records),
        source_sha256={s: sha256_file(ROOT / s) for s in ("analyze_detection_xmark.py", "analyze_detection_full.py", "analyze_detection_cost_length.py", "run_detection_pilot.py")},
        scope="Known-message XMark+controller, not payload recovery or wrong-message attribution.",
        cost_length="Realized-prefix diagnostic; pairs condition on correct detection and cost crossing; no fit.",
        dependence="Same null texts and prompts reused across tau; do not pool as independent replications."))
    report = [f"{config['model']}: XMark+controller, known 32-bit messages", "",
        f"alpha=beta=0.01; horizon={horizon}. N95/N99 include ALL watermarked samples in denominator.",
        "tau | TPR | FPR extra | wrong WM | undecided WM | N95 | N99"]
    for tau in TAUS:
        q = next(r for r in primary if r["tau"] == tau and r["mode"] == "qstar")
        null = next((r for r in primary if r["tau"] == tau and r["mode"] == "p0" and r["cohort"] == "extra"), None)
        report.append(f"{tau} | {q['correct_count']}/{q['n']} | " +
            (f"{null['wrong_count']}/{null['n']}" if null else "not run") +
            f" | {q['wrong_count']} | {q['undecided_count']} | {q['tokens_for_95pct_correct']} | {q['tokens_for_99pct_correct']}")
    (destination / "RESULTS.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    make_plots(destination, curves, evidence, horizon)
    print("\n".join(report))
    return summary


def make_plots(destination, curves, evidence, horizon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for tau in TAUS:
        for ax, mode, cohort in ((axes[0], "qstar", "core"), (axes[1], "p0", "extra")):
            data = [r for r in curves if r["tau"] == tau and r["level"] == .01 and r["mode"] == mode and r["cohort"] == cohort]
            ax.plot([r["token"] for r in data], [r["positive_rate"] for r in data], label=f"tau={tau}")
        data = [r for r in evidence if r["tau"] == tau]
        line, = axes[2].plot([r["token"] for r in data], [r["mean_C"] for r in data], label=f"cost tau={tau}")
        axes[2].plot([r["token"] for r in data], [r["mean_S"] for r in data], linestyle="--", color=line.get_color())
    for ax, title in zip(axes, ("TPR", "FPR (extra null)", "Cost (solid) / evidence (dashed)")):
        ax.set(title=title, xlabel="Tokens", xlim=(1, horizon))
        ax.legend(fontsize=7)
    axes[0].set_ylim(0, 1.02)
    axes[1].axhline(.01, color="0.5", linestyle=":")
    fig.savefig(destination / "xmark_detection.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    args = parser.parse_args()
    analyze(args.worker_root, args.output_dir, args.num_shards)
