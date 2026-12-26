"""Validate and summarize the full detection run, including censored outcomes."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta

from run_detection_pilot import first_exit, write_csv
from run_detection_full import RULES, TAUS, save_json
from reproducibility import sha256_file

BUDGETS = (32, 64, 96, 128, 256, 512)
LEVELS = (.05, .01, .001)
LABELS = {"ecc": "Anchor-ECC", "binary": "Binary", "cw_abcd": "CW-ABCD",
          "unigram": "Unigram", "atomic_kgw": "Grouped-KGW50", "atomic_kgw25": "Grouped-KGW25"}


def increments(log_m, log_out, target_hit, tau):
    active = log_m < math.log(tau)
    hit = np.where(active, math.log(tau) - log_m, 0.0)
    miss = np.where(active, math.log1p(-tau) - log_out, 0.0)
    evidence = np.where(target_hit, hit, miss)
    cost = np.where(active, tau * hit + (1 - tau) * miss, 0.0)
    return evidence, cost


def confidence(k, n):
    low = float(beta.ppf(.025, k, n - k + 1)) if k else 0.0
    high = float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0
    upper = float(beta.ppf(.95, k + 1, n - k)) if k < n else 1.0
    return low, high, upper


def evaluate(scores, ends, mode, level, budget, eos_policy):
    decision, observed = first_exit(scores[:, :budget], level, level)
    if eos_policy:
        end = np.minimum(ends, budget)
        decision[observed > end] = -1
        observed = np.minimum(observed, end)
    expected = int(mode == "qstar")
    correct = decision == expected
    wrong = decision == 1 - expected
    undecided = decision < 0
    n = len(decision)
    low, high, upper = confidence(int(wrong.sum()), n)
    correct_times = observed[correct]
    def quantile(fraction):
        return float(np.quantile(correct_times, fraction)) if len(correct_times) else None
    def unconditional_budget(fraction):
        index = math.ceil(n * fraction) - 1
        return int(np.sort(correct_times)[index]) if len(correct_times) > index else None
    row = dict(n=n, alpha=level, beta=level, budget=budget,
        policy="eos_censored" if eos_policy else "fixed_horizon",
        correct_count=int(correct.sum()), wrong_count=int(wrong.sum()), undecided_count=int(undecided.sum()),
        correct_rate=float(correct.mean()), wrong_rate=float(wrong.mean()), undecided_rate=float(undecided.mean()),
        not_correctly_detected_rate=float(1 - correct.mean()) if mode == "qstar" else None,
        wrong_cp95_lower=low, wrong_cp95_upper=high, wrong_one_sided95_upper=upper,
        mean_observed_tokens=float(observed.mean()),
        mean_tokens_given_correct=float(correct_times.mean()) if len(correct_times) else None,
        median_tokens_given_correct=quantile(.5), p90_tokens_given_correct=quantile(.9),
        p95_tokens_given_correct=quantile(.95), tokens_for_90pct_correct=unconditional_budget(.9),
        tokens_for_95pct_correct=unconditional_budget(.95),
        tokens_for_99pct_correct=unconditional_budget(.99))
    return row, decision, observed


def load_group(output, chunk_records, rule, cohort, mode, eos_id):
    arrays = {k: [] for k in ("log_m", "log_out", "target_hit", "sample_indices", "ends")}
    core_count = json.loads((output / "contract.json").read_text())["config"]["core_count"]
    for record in chunk_records:
        if mode == "p0" and record["group"] != "base":
            continue
        if mode == "qstar" and record["rules"] != [rule]:
            continue
        column = record["rules"].index(rule)
        with np.load(output / "chunks" / record["file"], allow_pickle=False) as z:
            ids = z["sample_indices"]
            select = ids < core_count if cohort == "core" else ids >= core_count
            if not select.any():
                continue
            for k in ("log_m", "log_out", "target_hit"):
                arrays[k].append(z[k][select, :, column])
            arrays["sample_indices"].append(ids[select])
            token = z["tokens"][select]
            eos = token == eos_id
            ends = np.where(eos.any(1), eos.argmax(1) + 1, token.shape[1])
            arrays["ends"].append(ends)
    result = {k: np.concatenate(v) for k, v in arrays.items()}
    if len(np.unique(result["sample_indices"])) != len(result["sample_indices"]):
        raise RuntimeError("A condition contains duplicate sequence IDs.")
    return result


def validate_run(output):
    contract = json.loads((output / "contract.json").read_text())
    config = contract["config"]
    progress = json.loads((output / "progress.json").read_text())
    if progress["status"] != "complete":
        raise RuntimeError(f"Generation is not complete: {progress}")
    manifest_path = output / "manifest.jsonl"
    if sha256_file(manifest_path) != contract["manifest_sha256"]:
        raise RuntimeError("Manifest checksum mismatch.")
    records = []
    for path in sorted((output / "chunks").glob("*.json")):
        record = json.loads(path.read_text())
        artifact = output / "chunks" / record["file"]
        if sha256_file(artifact) != record["sha256"]:
            raise RuntimeError(f"Checksum mismatch: {artifact}")
        with np.load(artifact, allow_pickle=False) as z:
            n, horizon = z["tokens"].shape
            if n != record["count"] or horizon != config["horizon"]:
                raise RuntimeError("Unexpected trajectory shape.")
            if z["log_m"].shape != (n, horizon, len(record["rules"])):
                raise RuntimeError("Unexpected score shape.")
            if not np.isfinite(z["log_m"]).all() or not np.isfinite(z["log_out"]).all():
                raise RuntimeError("Nonfinite saved probabilities.")
            if np.max(np.abs(np.exp(z["log_m"]) + np.exp(z["log_out"]) - 1)) > 1e-10:
                raise RuntimeError("Saved target and complement masses do not sum to one.")
            if not np.isin(z["target_hit"], (0, 1)).all():
                raise RuntimeError("Invalid membership indicator.")
        records.append(record)
    if len(records) != progress["total_batches"]:
        raise RuntimeError("Missing or extra batch records.")
    expected = {"base": config["core_count"] + config["extra_count"]}
    expected.update({f"{r}_tau{t:g}": config["core_count"] for r in RULES for t in TAUS})
    actual = {}
    for r in records:
        actual[r["group"]] = actual.get(r["group"], 0) + r["count"]
    if actual != expected:
        raise RuntimeError(f"Incomplete conditions: {actual}")
    return contract, records


def make_plots(output, curves, evidence_rows, horizon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {0.75: "#216e87", 0.9: "#ad6632", 0.99: "#8c2044"}
    for limit in (min(96, horizon), horizon):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
        for ax, rule in zip(axes.flat, RULES):
            for tau in TAUS:
                rows = [r for r in curves if r["rule"] == rule and r["tau"] == tau
                        and r["alpha"] == .05 and r["token"] <= limit]
                ax.plot([r["token"] for r in rows], [r["correct_rate"] for r in rows],
                        label=f"tau={tau}", color=colors[tau])
            ax.set(title=LABELS[rule], xlabel="Generated tokens", ylabel="Correctly detected fraction", ylim=(0, 1.02))
            ax.spines[["right", "top"]].set_visible(False)
            ax.legend(fontsize=8)
        fig.suptitle("First-exit detection (alpha = beta = 0.05; fixed-horizon protocol)")
        fig.savefig(output / f"detection_by_length_{limit}.png", dpi=160)
        plt.close(fig)
    for tau in TAUS:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
        for ax, rule in zip(axes.flat, RULES):
            rows = [r for r in evidence_rows if r["rule"] == rule and r["tau"] == tau]
            ax.plot([r["token"] for r in rows], [r["mean_C"] for r in rows], label="Mean cost", color="#8c2044")
            ax.plot([r["token"] for r in rows], [r["mean_S"] for r in rows], label="Mean evidence", color="#216e87", linestyle="--")
            ax.set(title=LABELS[rule], xlabel="Generated tokens", ylabel="Nats")
            ax.spines[["right", "top"]].set_visible(False)
            ax.legend(fontsize=8)
        fig.suptitle(f"Accumulated cost and log-evidence under minimum-cost generation (tau={tau})")
        fig.savefig(output / f"cost_evidence_tau{tau:g}.png", dpi=160)
        plt.close(fig)


def write_report(output, config, summaries, evidence, audit):
    h = config["horizon"]
    qrows = [r for r in summaries if r["mode"] == "qstar" and r["budget"] == h
             and r["alpha"] == .05 and r["policy"] == "fixed_horizon"]
    nulls = {(r["rule"], r["tau"]): r for r in summaries if r["mode"] == "p0"
             and r["cohort"] == "extra" and r["budget"] == h and r["alpha"] == .05
             and r["policy"] == "fixed_horizon"}
    model_label = config["model"].split("/")[-1]
    lines = [f"# {model_label} Detection Results", "", "## Scope", "",
        f"{model_label}; {config['core_count']} original LFQA test prompts, {config['extra_count']} additional distinct LFQA prompts; "
        f"six native schedules; tau = 0.75/0.90/0.99; maximum {h} generated tokens; temperature 0.75.", "",
        "No LoRA, training, splicing, or attack experiments. The null is the specified base model, not arbitrary human text.", "",
        "The model uses float32 for verifier consistency (the original PPL experiment used float16). "
        "The controller acts after temperature, so tau constrains the actual sampling distribution. "
        "This differs from the legacy PPL controller/temperature ordering and is recorded, not hidden.", "",
        "## Watermarked And Base Outcomes", "",
        f"At alpha=beta=0.05 and a {h}-token budget. Mean observed length includes incorrect terminal decisions "
        "and caps undecided cases at the horizon; it is not an uncensored expected detection time.", "",
        "| Schedule | tau | Correct WM | Wrong WM | Undecided WM | Mean observed tokens | Extra-null false positives |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in qrows:
        null = nulls.get((r["rule"], r["tau"]))
        fp = f"{null['wrong_count']}/{null['n']}" if null else "not run"
        lines.append(f"| {LABELS[r['rule']]} | {r['tau']:.2f} | {r['correct_count']}/{r['n']} | "
                     f"{r['wrong_count']} | {r['undecided_count']} | {r['mean_observed_tokens']:.2f} | {fp} |")
    lines += ["", "## Detection Coverage Lengths", "",
              f"At alpha=beta=0.01 under the fixed-horizon protocol, with a maximum of {h} tokens. "
              "N90/N95/N99 are the earliest lengths correctly detecting at least 90%/95%/99% of ALL watermarked samples. "
              "Wrong decisions and undecided samples remain in the denominator. NR means not reached within the horizon; "
              "it is not a conditional-on-success percentile.", "",
              "| Schedule | tau | Correct WM | N90 | N95 | N99 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in summaries:
        if r["mode"] == "qstar" and r["budget"] == h and r["alpha"] == .01 and r["policy"] == "fixed_horizon":
            lengths = [str(r[f"tokens_for_{p}pct_correct"]) if r[f"tokens_for_{p}pct_correct"] is not None else "NR"
                       for p in (90, 95, 99)]
            lines.append(f"| {LABELS[r['rule']]} | {r['tau']:.2f} | {r['correct_count']}/{r['n']} | "
                         + " | ".join(lengths) + " |")
    lines += ["", "Complete budget/threshold results and exact binomial confidence intervals are in `metrics.csv`. "
              "Intervals are per-condition, not simultaneous. Shared null trajectories are not independent across detectors.", "",
              "## Evidence Check", "",
              "The next table compares sample means at the final token. The standard error uses paired per-sequence S-C differences. "
              "It is descriptive, not a proof, and individual trajectories need not agree.", "",
              "| Schedule | tau | Mean accumulated cost | Mean log-evidence | Mean difference | Paired SE |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in evidence:
        if r["token"] == h:
            lines.append(f"| {LABELS[r['rule']]} | {r['tau']:.2f} | {r['mean_C']:.3f} | {r['mean_S']:.3f} | "
                         f"{r['mean_S_minus_C']:.3f} | {r['se_S_minus_C']:.3f} |")
    lines += ["", "## EOS And Censoring", "",
        "The primary fixed-length protocol continues after EOS, as in the existing generation experiments. "
        "`metrics.csv` also reports results censored at the first EOS, with EOS itself scored. "
        "Cases that end before a boundary are undecided, never automatically negative.", "",
        "Conditional-on-correct stopping-time summaries are explicitly labeled. "
        "`tokens_for_90pct_correct`, `tokens_for_95pct_correct`, and `tokens_for_99pct_correct` instead require that fraction of all samples "
        "to have been correctly detected; blank means the requested fraction was not reached.", "",
        "## Validation", "",
        f"Validated {audit['batch_count']} batch checksums and {audit['sequence_count']} generated sequences. "
        f"Maximum conditional identity error: {audit['max_conditional_error']:.3g}; "
        f"maximum independent replay log-mass difference: {audit['max_replay_error']:.3g}.", "",
        "All six atom-level target implementations were tested against the original full-vocabulary registry. "
        "ECC's first 96 target positions match the PPL schedule. Expanded prompts exclude old source IDs, "
        "normalized prompt duplicates, and duplicates after model-specific tokenization/truncation.", "",
        "## Limits", "",
        "Finite stopping lengths here do not establish the uniform native-mass assumptions in the general stopping-time theorem. "
        "A post-generation average cost is not a guaranteed pre-generation token-budget forecast. "
        "The larger null set improves FPR precision; watermarked outcomes still use the original test prompts. "
        "Threshold sensitivity reuses the same samples and is not additional independent replication."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    contract, records = validate_run(output)
    config = contract["config"]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("revision"), local_files_only=True)
    summaries, curves, evidence_rows = [], [], []
    detail_path = output / "decisions_by_threshold.csv"
    detail_header_written = False
    budgets = [b for b in BUDGETS if b <= config["horizon"]]
    if config["horizon"] not in budgets:
        budgets.append(config["horizon"])
    for mode in ("p0", "qstar"):
        cohorts = ["core"] + (["extra"] if config["extra_count"] else []) if mode == "p0" else ["core"]
        for rule in RULES:
            for cohort in cohorts:
                shared = load_group(output, records, rule, cohort, mode, tokenizer.eos_token_id) if mode == "p0" else None
                for tau in TAUS:
                    details = []
                    selected = [r for r in records if r["tau"] == tau] if mode == "qstar" else records
                    trace = shared if shared is not None else load_group(output, selected, rule, cohort, mode, tokenizer.eos_token_id)
                    increment, cost = increments(trace["log_m"], trace["log_out"], trace["target_hit"], tau)
                    scores, costs = np.cumsum(increment, 1), np.cumsum(cost, 1)
                    n, horizon = scores.shape
                    expected_n = config["core_count"] if cohort == "core" else config["extra_count"]
                    if n != expected_n:
                        raise RuntimeError("Condition sample count mismatch.")
                    for level in LEVELS:
                        for budget in budgets:
                            for eos_policy in (False, True):
                                row, decision, observed = evaluate(scores, trace["ends"], mode, level, budget, eos_policy)
                                summaries.append(dict(mode=mode, cohort=cohort, rule=rule, tau=tau, **row))
                                if budget == horizon:
                                    for i in range(n):
                                        details.append(dict(mode=mode, cohort=cohort, rule=rule, tau=tau,
                                            alpha=level, beta=level, policy=row["policy"],
                                            sample_index=int(trace["sample_indices"][i]), decision=int(decision[i]),
                                            observed_tokens=int(observed[i])))
                        if mode == "qstar":
                            decision, observed = first_exit(scores, level, level)
                            for t in range(1, horizon + 1):
                                correct = float(((decision == 1) & (observed <= t)).mean())
                                wrong = float(((decision == 0) & (observed <= t)).mean())
                                curves.append(dict(rule=rule, tau=tau, alpha=level, token=t,
                                    correct_rate=correct, wrong_rate=wrong, undecided_rate=1 - correct - wrong))
                    if mode == "qstar":
                        for t in range(horizon):
                            difference = scores[:, t] - costs[:, t]
                            evidence_rows.append(dict(rule=rule, tau=tau, token=t + 1,
                                mean_C=float(costs[:, t].mean()), mean_S=float(scores[:, t].mean()),
                                mean_S_minus_C=float(difference.mean()), se_S_minus_C=float(difference.std(ddof=1) / np.sqrt(n)),
                                mean_step_cost=float(cost[:, t].mean()),
                                zero_cost_fraction=float((cost[:, t] == 0).mean())))
                    with detail_path.open("a" if detail_header_written else "w", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
                        if not detail_header_written:
                            writer.writeheader()
                        writer.writerows(details)
                    detail_header_written = True
                    print(f"Analyzed {mode}/{cohort}/{rule}/tau={tau}", flush=True)
    write_csv(output / "metrics.csv", summaries)
    write_csv(output / "detection_curves.csv", curves)
    write_csv(output / "evidence_curves.csv", evidence_rows)
    audit = dict(batch_count=len(records), sequence_count=sum(r["count"] for r in records),
        max_conditional_error=max(r["max_conditional_error"] for r in records),
        max_replay_error=max(r["replay_error"] or 0 for r in records),
        generation_seconds=sum(r["seconds"] for r in records), metric_rows=len(summaries),
        analysis_source_sha256=sha256_file(Path(__file__)),
        recorded_outcomes="Separate correct/wrong/undecided; exact Clopper-Pearson intervals per condition.")
    save_json(output / "analysis_audit.json", audit)
    make_plots(output, curves, evidence_rows, config["horizon"])
    write_report(output, config, summaries, evidence_rows, audit)
    print(f"Analysis complete: {output}", flush=True)


if __name__ == "__main__":
    main()
