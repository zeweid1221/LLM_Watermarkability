"""Merge immutable legacy traces with the tau extension and matched PPL scores."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analyze_detection_full import evaluate, increments, LABELS, LEVELS
from run_detection_full import ROOT, RULES, save_json
from run_detection_pilot import write_csv
from reproducibility import sha256_file


def get_records(output, name, entry, spec):
    from run_tau_tradeoff import check_chunk, read_json
    dest = output / name
    for rank in range(spec["num_shards"]):
        if read_json(dest / "workers" / f"{rank}.json")["status"] != "complete":
            raise RuntimeError(f"Incomplete worker {name}/{rank}")
    records = []
    sources = [(ROOT / entry["old_dir"] / "chunks", entry["old_records"]),
               (dest / "chunks", entry["new_jobs"])]
    for directory, expected in sources:
        for job in expected:
            path = directory / job["file"]
            rec = check_chunk(path, job)
            if rec["max_conditional_error"] > 1e-9 or (rec["replay_error"] or 0) > 1e-3:
                raise RuntimeError("Numerical audit failed.")
            score_path = dest / "ppl" / path.name
            if rec["group"] != "base" or rec["offset"] < entry["config"]["core_count"]:
                audit = read_json(score_path.with_suffix(".json"))
                if (audit["input_sha256"] != rec["sha256"] or audit["scoring"] != spec["scoring"]
                        or audit["source_sha256"] != spec["source_sha256"]
                        or sha256_file(score_path) != audit["sha256"]):
                    raise RuntimeError(f"Invalid PPL cache: {score_path}")
            records.append((path, score_path, rec))
    return records


def load_condition(records, entry, rule, tau, cohort, eos_id):
    core = entry["config"]["core_count"]
    data = {key: [] for key in ("log_m", "log_out", "target_hit", "ids", "tokens", "nll")}
    for path, score_path, rec in records:
        if tau is None:
            if rec["group"] != "base":
                continue
        elif rec["rules"] != [rule] or rec["tau"] != tau:
            continue
        column = rec["rules"].index(rule)
        with np.load(path, allow_pickle=False) as z:
            indices = z["sample_indices"]
            select = indices < core if cohort == "core" else indices >= core
            if not select.any():
                continue
            for key in ("log_m", "log_out", "target_hit"):
                data[key].append(z[key][select, :, column])
            data["ids"].append(indices[select])
            data["tokens"].append(z["tokens"][select])
            if cohort == "core":
                with np.load(score_path, allow_pickle=False) as scored:
                    if not np.array_equal(scored["sample_indices"], indices[select]):
                        raise RuntimeError("PPL/detection sample alignment mismatch.")
                    if scored["nll"].shape != z["tokens"][select].shape or not np.isfinite(scored["nll"]).all():
                        raise RuntimeError("Invalid token losses.")
                    data["nll"].append(scored["nll"].copy())
    result = {k: np.concatenate(v) for k, v in data.items() if v}
    order = np.argsort(result["ids"])
    result = {k: v[order] for k, v in result.items()}
    expected = np.arange(core) if cohort == "core" else np.arange(core, core + entry["config"]["extra_count"])
    if not np.array_equal(result["ids"], expected):
        raise RuntimeError(f"Missing or duplicate samples: {rule}/{tau}/{cohort}")
    eos = result["tokens"] == eos_id
    result["ends"] = np.where(eos.any(1), eos.argmax(1) + 1, result["tokens"].shape[1])
    return result


def summarize_ppl(nll, ends, budget, eos_policy):
    lengths = np.minimum(ends, budget) if eos_policy else np.full(len(nll), budget)
    mask = np.arange(nll.shape[1])[None, :] < lengths[:, None]
    mean_nll = float(nll[mask].astype(np.float64).mean())
    return dict(ppl=math.exp(mean_nll), mean_nll=mean_nll, ppl_token_count=int(mask.sum()))


def plots(output, name, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for budget in (96, 512):
        for metric, title in (("tokens_for_95pct_correct", "N95 (NR = not reached within budget)"),
                              ("correct_rate", "Correct watermark detection rate")):
            fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
            for ax, rule in zip(axes.flat, RULES):
                rows = sorted([r for r in summaries if r["model"] == name and r["mode"] == "qstar"
                    and r["rule"] == rule and r["budget"] == budget and r["alpha"] == .01
                    and r["policy"] == "fixed_horizon"], key=lambda r: r["tau"])
                xs = [r["ppl"] for r in rows]
                ys = [r[metric] if r[metric] is not None else np.nan for r in rows]
                ax.plot(xs, ys, color="#5a6268", linewidth=1)
                ax.scatter(xs, ys, c=[r["tau"] for r in rows], vmin=.5, vmax=.99, cmap="viridis")
                for r, x, y in zip(rows, xs, ys):
                    if np.isnan(y):
                        ax.scatter([x], [budget * 1.08], color="#a33434", marker="x")
                        ax.annotate(f"{r['tau']:.2f}: NR", (x, budget * 1.08), fontsize=7, rotation=30)
                    elif r["tau"] in (.5, .75, .9, .99):
                        ax.annotate(f"{r['tau']:.2f}", (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
                ax.set(title=LABELS[rule], xlabel=f"Base-model PPL over {budget} tokens", ylabel=title)
                ax.grid(alpha=.2)
            fig.suptitle(f"{name.upper()}: tau sweep, alpha=beta=0.01; controller-only")
            fig.savefig(output / f"{name}_{metric}_ppl_{budget}.png", dpi=170)
            plt.close(fig)


def main():
    from run_tau_tradeoff import DEFAULT_OUTPUT, load_plan, read_json
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    spec = load_plan(output)
    analysis = output / "analysis"
    analysis.mkdir(exist_ok=True)
    summaries, null_rows, baselines, examples = [], [], [], []
    for name, entry in spec["models"].items():
        config = entry["config"]
        records = get_records(output, name, entry, spec)
        tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("revision"), local_files_only=True)
        manifest = [json.loads(s) for s in (ROOT / entry["old_dir"] / "manifest.jsonl").read_text().splitlines()]
        for rule in RULES:
            base = load_condition(records, entry, rule, None, "core", tokenizer.eos_token_id)
            extra = load_condition(records, entry, rule, None, "extra", tokenizer.eos_token_id)
            if rule == RULES[0]:
                for budget in (96, 512):
                    for eos_policy in (False, True):
                        baselines.append(dict(model=name, budget=budget,
                            policy="eos_censored" if eos_policy else "fixed_horizon",
                            **summarize_ppl(base["nll"], base["ends"], budget, eos_policy)))
            for tau in spec["grid"]:
                wm = load_condition(records, entry, rule, tau, "core", tokenizer.eos_token_id)
                scores = np.cumsum(increments(wm["log_m"], wm["log_out"], wm["target_hit"], tau)[0], axis=1)
                for level in LEVELS:
                    for budget in (96, 512):
                        for eos_policy in (False, True):
                            row, decision, observed = evaluate(scores, wm["ends"], "qstar", level, budget, eos_policy)
                            quality = summarize_ppl(wm["nll"], wm["ends"], budget, eos_policy)
                            base_quality = summarize_ppl(base["nll"], base["ends"], budget, eos_policy)
                            summaries.append(dict(model=name, rule=rule, tau=tau, mode="qstar", **row, **quality,
                                clean_ppl=base_quality["ppl"], ppl_ratio_to_clean=quality["ppl"] / base_quality["ppl"]))
                            if level == .01 and budget == 96 and not eos_policy:
                                for i in range(3):
                                    examples.append(dict(model=name, rule=rule, tau=tau, sample_index=int(wm["ids"][i]),
                                        source_id=manifest[int(wm["ids"][i])]["source_id"],
                                        original_prompt=manifest[int(wm["ids"][i])]["prompt"],
                                        model_prompt=tokenizer.decode(manifest[int(wm["ids"][i])]["input_ids"], skip_special_tokens=False),
                                        output=tokenizer.decode(wm["tokens"][i, :96], skip_special_tokens=False),
                                        ppl_96=math.exp(float(wm["nll"][i, :96].mean())),
                                        decision_96=int(decision[i]), observed_tokens_96=int(observed[i])))
                for cohort, trace in (("core", base), ("extra", extra)):
                    null_scores = np.cumsum(increments(trace["log_m"], trace["log_out"], trace["target_hit"], tau)[0], axis=1)
                    for level in LEVELS:
                        for budget in (96, 512):
                            for eos_policy in (False, True):
                                row, _, _ = evaluate(null_scores, trace["ends"], "p0", level, budget, eos_policy)
                                null_rows.append(dict(model=name, rule=rule, tau=tau, cohort=cohort, mode="p0", **row))
                print(f"Analyzed {name}/{rule}/tau={tau:g}", flush=True)
            del base, extra
        plots(analysis, name, summaries)
    lookup = {(r["model"], r["rule"], r["tau"], r["alpha"], r["budget"], r["policy"]): r
              for r in null_rows if r["cohort"] == "extra"}
    for row in summaries:
        null = lookup[tuple(row[k] for k in ("model", "rule", "tau", "alpha", "budget", "policy"))]
        row.update(fpr_extra=null["wrong_rate"], fpr_extra_cp95_upper=null["wrong_cp95_upper"],
            fpr_extra_count=null["wrong_count"], fpr_extra_n=null["n"])
    write_csv(analysis / "tradeoff_metrics.csv", summaries)
    write_csv(analysis / "null_metrics.csv", null_rows)
    write_csv(analysis / "clean_ppl.csv", baselines)
    with (analysis / "examples_first3_96tokens.jsonl").open("w", encoding="utf-8") as handle:
        for row in examples:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    save_json(analysis / "analysis_audit.json", dict(status="complete", plan_sha256=sha256_file(output / "plan.json"),
        metric_rows=len(summaries), null_rows=len(null_rows), grid=spec["grid"],
        models=list(spec["models"]), selection="first three manifest samples, no cherry-picking",
        n95="Unconditional 95% correct upper-boundary crossings; null when unattained, not conditional quantile.",
        quality="Raw base-model logits, no temperature/bias/adapter; generated tokens only, fixed budgets 96/512.",
        censoring="Fixed horizon includes post-EOS continuation; EOS-censored results include first EOS.",
        inference="Same prompts across tau; within-condition CP intervals, no claim of cross-condition independence."))
    print(f"Complete: {analysis}", flush=True)


if __name__ == "__main__":
    main()
