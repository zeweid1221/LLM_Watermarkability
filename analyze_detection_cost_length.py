"""Post-process saved OPT traces: predictable cost crossing versus detection time.

No generation or parameter fitting. Cost is evaluated on each realized prefix;
the resulting crossing time is not a pre-generation length prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analyze_detection_full import LABELS, LEVELS, increments, load_group, validate_run
from run_detection_full import RULES, TAUS
from run_detection_pilot import first_exit, write_csv
from reproducibility import sha256_file


def crossing_times(cumulative, threshold, ends=None):
    cumulative = np.asarray(cumulative)
    if cumulative.ndim != 2 or not np.isfinite(cumulative).all():
        raise ValueError("Expected a finite sequence-by-time matrix.")
    if np.any(np.diff(cumulative, axis=1) < -1e-10):
        raise ValueError("Accumulated cost must be nondecreasing.")
    horizon = cumulative.shape[1]
    ends = np.full(len(cumulative), horizon) if ends is None else np.asarray(ends)
    crossed = (cumulative >= threshold) & (np.arange(1, horizon + 1)[None, :] <= ends[:, None])
    reached = crossed.any(1)
    # Keep reachability separately: hitting at the last token is not censoring.
    observed = np.where(reached, crossed.argmax(1) + 1, ends)
    return reached, observed


def paired_stats(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if not len(actual):
        return dict(paired_n=0)
    error = predicted - actual
    rho = float(spearmanr(actual, predicted).statistic) if len(np.unique(actual)) > 1 and len(np.unique(predicted)) > 1 else None
    return dict(paired_n=len(actual), mean_T=float(actual.mean()), mean_TC=float(predicted.mean()),
        mean_TC_minus_T=float(error.mean()), mean_abs_error=float(np.abs(error).mean()),
        median_abs_error=float(np.median(np.abs(error))), p90_abs_error=float(np.quantile(np.abs(error), .9)),
        within_2_tokens=float((np.abs(error) <= 2).mean()), within_5_tokens=float((np.abs(error) <= 5).mean()),
        spearman=rho)


def table(path, caption, label, columns, header, rows, placement="htbp"):
    lines = [r"\begin{table}[" + placement + "]", r"\centering", r"\caption{" + caption + "}",
        r"\label{" + label + "}", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{" + columns + "}", r"\toprule", header + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def export_tables(destination, original_metrics, summaries, model_label="OPT-125M"):
    def metric(mode, rule, tau, level, policy="fixed_horizon", budget=512):
        return next(r for r in original_metrics if r["mode"] == mode and r["rule"] == rule
                    and float(r["tau"]) == tau and float(r["alpha"]) == level and int(r["budget"]) == budget
                    and r["policy"] == policy and r["cohort"] == ("extra" if mode == "p0" else "core"))
    primary = []
    for rule in RULES:
        q, p = metric("qstar", rule, .99, .01, budget=96), metric("p0", rule, .99, .01)
        ci = f"[{100*float(p['wrong_cp95_lower']):.2f}, {100*float(p['wrong_cp95_upper']):.2f}]"
        primary.append([LABELS[rule], f"{100*float(q['correct_rate']):.2f}",
            q["wrong_count"], q["undecided_count"], q["tokens_for_95pct_correct"] or "---",
            f"{100*float(p['wrong_rate']):.2f} {ci}"])
    table(destination / "detection_primary.tex",
          "Sequential detection on " + model_label + r" at $\tau=0.99$ and $\varepsilon_0=\varepsilon_1=0.01$. "
          r"Watermarked outcomes use 256 prompts and a 96-token budget; Wrong and Undec. are counts. "
          r"$N_{95}$ is the smallest token budget correctly detecting at least $95\%$ of all 256 samples. "
          r"FPR uses 4,096 additional base-model continuations over 512 tokens; brackets give pointwise exact $95\%$ binomial intervals.",
          "tab:detection-primary", "lrrrrl", r"Schedule & TPR (\%) & Wrong & Undec. & $N_{95}$ & FPR (\%) [95\% CI]", primary)
    sensitivity = []
    for level in LEVELS:
        rows = []
        for rule in RULES:
            for tau in TAUS:
                q, p = metric("qstar", rule, tau, level), metric("p0", rule, tau, level)
                rows.append([LABELS[rule], f"{tau:.2f}", q["correct_count"], q["wrong_count"], q["undecided_count"],
                             f"{float(q['mean_observed_tokens']):.2f}", f"{p['wrong_count']}/4096"])
        name = f"detection_sensitivity_{level:g}.tex"
        table(destination / name,
              rf"Sequential detection at $\varepsilon_0=\varepsilon_1={level:g}$ over 512 tokens. "
              r"Watermarked counts use 256 samples; FP uses 4,096 base continuations. "
              r"Mean observed length $\overline T_H$ includes capped undecided cases.",
              f"tab:detection-level-{level:g}", "lrrrrrr", r"Schedule & $\tau$ & Correct & Wrong & Undec. & $\overline T_H$ & FP", rows)
        sensitivity.append(name)
    rows = []
    for s in summaries:
        if s["level"] == .01 and s["policy"] == "fixed_horizon":
            rows.append([LABELS[s["rule"]], f"{s['tau']:.2f}", str(s["paired_n"]),
                         f"{s['mean_T']:.2f}", f"{s['mean_TC']:.2f}",
                         f"{s['mean_abs_error']:.2f}", f"{s['spearman']:.2f}"])
    table(destination / "detection_cost_length.tex",
          r"Cost-crossing diagnostic at $\varepsilon_0=\varepsilon_1=0.01$. "
          r"$T_C$ first reaches $C_n\geq\log(100)$. Pairs include correct detections with both crossings observed by 512 tokens; "
          r"each condition has 256 samples before this restriction. MAE is the mean absolute difference $|T_C-T_{\mathrm{det}}|$ in tokens; "
          r"$\rho$ is within-condition Spearman correlation. These are realized-prefix diagnostics, not fitted forecasts.",
          "tab:detection-cost-length", "lrrrrrr", r"Schedule & $\tau$ & Pairs & Mean $T_{\mathrm{det}}$ & Mean $T_C$ & MAE & $\rho$", rows, placement="H")
    rows = []
    for rule in RULES:
        q = metric("qstar", rule, .99, .01, policy="eos_censored")
        p = metric("p0", rule, .99, .01, policy="eos_censored")
        rows.append([LABELS[rule], q["correct_count"], q["wrong_count"], q["undecided_count"],
                     q["tokens_for_95pct_correct"] or "---", f"{p['wrong_count']}/4096"])
    table(destination / "detection_eos.tex",
          r"First-EOS-censored outcomes at $\tau=0.99$, $\varepsilon_0=\varepsilon_1=0.01$, and at most 512 tokens. "
          r"The EOS token contributes its score. An earlier terminal decision is retained; reaching EOS before either boundary is undecided.",
          "tab:detection-eos", "lrrrrr", r"Schedule & Correct & Wrong & Undec. & $N_{95}$ & FP", rows, placement="H")


def plots(destination, summaries, evidence):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {.75: "#167D8D", .9: "#C65D32", .99: "#752638"}
    markers = dict(zip(RULES, ("o", "s", "^", "D", "P", "X")))
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.6), layout="constrained")
    for tau in TAUS:
        for rule in RULES:
            e = next(r for r in evidence if r["rule"] == rule and r["tau"] == tau and r["token"] == 96)
            axes[0].scatter(e["mean_C"], e["mean_S"], c=colors[tau], marker=markers[rule], s=38)
            s = next(r for r in summaries if r["rule"] == rule and r["tau"] == tau and r["level"] == .01 and r["policy"] == "fixed_horizon")
            axes[1].scatter(s["mean_TC"], s["mean_T"], c=colors[tau], marker=markers[rule], s=38)
    for ax in axes:
        lo = 0
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color="0.55", lw=1, ls="--", zorder=0)
        ax.set(xlim=(lo, hi), ylim=(lo, hi))
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set(xlabel="Mean accumulated cost at 96 tokens (nats)", ylabel="Mean log-evidence at 96 tokens (nats)", title="(a) Cost and accumulated evidence")
    axes[1].set(xlabel="Mean cost-crossing time (tokens)", ylabel="Mean correct-detection time (tokens)", title="(b) Cost crossing and detection length")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colors[t], marker="o", linestyle="", label=rf"$\tau={t:g}$") for t in TAUS]
    axes[0].legend(handles=handles, loc="upper left", frameon=False)
    handles = [Line2D([], [], color="0.3", marker=markers[r], linestyle="", label=LABELS[r]) for r in RULES]
    axes[1].legend(handles=handles, loc="upper left", frameon=False, fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(destination / f"detection_cost_information.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    contract, records = validate_run(output)
    destination = output / "cost_length_analysis"
    destination.mkdir(exist_ok=True)
    from transformers import AutoTokenizer
    eos_id = AutoTokenizer.from_pretrained(contract["config"]["model"],
        revision=contract["config"].get("revision"), local_files_only=True).eos_token_id
    summaries, details, evidence, pooled = [], [], [], []
    for rule in RULES:
        for tau in TAUS:
            trace = load_group(output, [r for r in records if r["tau"] == tau], rule, "core", "qstar", eos_id)
            ell, cost = increments(trace["log_m"], trace["log_out"], trace["target_hit"], tau)
            if np.min(cost) < -1e-10:
                raise RuntimeError("Negative KL cost.")
            S, C = np.cumsum(ell, 1), np.cumsum(cost, 1)
            n, horizon = S.shape
            for token in (32, 64, 96, 128, 256, 512):
                diff = S[:, token - 1] - C[:, token - 1]
                evidence.append(dict(rule=rule, tau=tau, token=token, mean_C=float(C[:, token-1].mean()),
                    mean_S=float(S[:, token-1].mean()), mean_S_minus_C=float(diff.mean()),
                    paired_se=float(diff.std(ddof=1) / np.sqrt(n))))
            for level in LEVELS:
                d, T = first_exit(S, level, level)
                for policy in ("fixed_horizon", "eos_censored"):
                    ends = trace["ends"] if policy == "eos_censored" else np.full(n, horizon)
                    decision = np.where(T > ends, -1, d)
                    observed = np.minimum(T, ends)
                    reached, TC = crossing_times(C, math.log(1 / level), ends)
                    pair = (decision == 1) & reached
                    stats = paired_stats(T[pair], TC[pair])
                    row = dict(rule=rule, tau=tau, level=level, policy=policy, n=n,
                        correct_count=int((decision == 1).sum()), wrong_count=int((decision == 0).sum()),
                        undecided_count=int((decision == -1).sum()), cost_unreached=int((~reached).sum()),
                        correct_cost_unreached=int(((decision == 1) & ~reached).sum()),
                        mean_T_capped=float(observed.mean()), mean_TC_capped=float(TC.mean()), **stats)
                    summaries.append(row)
                    for i in range(n):
                        item = dict(rule=rule, tau=tau, level=level, policy=policy, sample_index=int(trace["sample_indices"][i]),
                            decision=int(decision[i]), observed_T=int(observed[i]), cost_reached=int(reached[i]),
                            observed_TC=int(TC[i]), paired=int(pair[i]), C_at_observed_T=float(C[i, observed[i]-1]),
                            S_at_observed_T=float(S[i, observed[i]-1]))
                        details.append(item)
                        if policy == "fixed_horizon" and level == .01 and pair[i]:
                            pooled.append(item)
            print(f"Cost-length analysis: {rule}/tau={tau}", flush=True)
    write_csv(destination / "cost_length_summary.csv", summaries)
    write_csv(destination / "cost_length_per_sequence.csv", details)
    write_csv(destination / "cost_evidence_summary.csv", evidence)
    primary = [s for s in summaries if s["level"] == .01 and s["policy"] == "fixed_horizon"]
    audit = dict(source_sha256=sha256_file(Path(__file__)), manifest_sha256=contract["manifest_sha256"],
        rule_tau_conditions=len(primary), sample_count=contract["config"]["core_count"],
        threshold_levels=list(LEVELS), comparison="TC first crosses cumulative cost log(1/level) on the realized prefix",
        no_parameters_fitted=True, primary_level=.01,
        pooled_correct_pairs=paired_stats([r["observed_T"] for r in pooled], [r["observed_TC"] for r in pooled]),
        condition_mean_spearman=float(spearmanr([s["mean_TC"] for s in primary], [s["mean_T"] for s in primary]).statistic),
        total_primary_sequences=sum(s["n"] for s in primary),
        total_primary_wrong=sum(s["wrong_count"] for s in primary),
        total_primary_undecided=sum(s["undecided_count"] for s in primary),
        total_primary_cost_unreached=sum(s["cost_unreached"] for s in primary),
        total_primary_correct_cost_unreached=sum(s["correct_cost_unreached"] for s in primary),
        caveat="Paired errors condition on correct detection and observed cost crossing. Pooled summaries are descriptive; prompts are reused across conditions. This is not a pre-generation forecast or a pathwise confidence bound.")
    (destination / "analysis_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        original_metrics = list(csv.DictReader(handle))
    export_tables(destination, original_metrics, summaries, contract["config"]["model"].split("/")[-1])
    plots(destination, summaries, evidence)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
