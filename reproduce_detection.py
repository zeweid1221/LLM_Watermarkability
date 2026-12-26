"""Rebuild detection summaries, optionally aggregating new fixed-horizon runs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "paper_results/data"
RULES = ("ecc", "binary", "cw_abcd", "unigram", "atomic_kgw", "atomic_kgw25")
TAUS = (.75, .90, .99)
MODELS = ("opt", "qwen")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def selected(r):
    return (r["policy"] == "fixed_horizon" and float(r.get("alpha", r.get("level"))) == .01
            and float(r.get("beta", .01)) == .01)


def aggregate(model, folder, xmark):
    decisions = defaultdict(dict)
    rules = ("xmark",) if xmark else RULES

    def key(r):
        return r.get("rule", "xmark"), float(r["tau"])

    for r in read(folder / ("decisions.csv" if xmark else "decisions_by_threshold.csv")):
        if r["mode"] != "qstar" or r["cohort"] != "core" or not selected(r):
            continue
        group = decisions[key(r)]
        i, label, length = int(r["sample_index"]), int(r["decision"]), int(r["observed_tokens"])
        if i in group or label not in (-1, 0, 1) or not 1 <= length <= 512:
            raise ValueError("Invalid or duplicate observation")
        group[i] = label, length

    metrics = read(folder / ("primary_results.csv" if xmark else "metrics.csv"))
    negatives = {key(r): r for r in metrics if selected(r) and r["mode"] == "p0"
                 and r["cohort"] == "extra" and int(r["budget"]) == 512}
    cost_file = "cost_length_summary.csv" if xmark else "cost_length_analysis/cost_length_summary.csv"
    costs = {key(r): r for r in read(folder / cost_file) if selected(r)}
    for rule in rules:
        for tau in TAUS:
            k = rule, tau
            obs = decisions[k].values()
            neg, cost = negatives[k], costs[k]
            if len(obs) != 256 or int(neg["n"]) != 4096:
                raise ValueError(f"Expected full core and extra cohorts: {model}, {k}")
            row = dict(model=model, rule=rule, tau=tau, n=len(obs), base_n=int(neg["n"]),
                       fp512=int(neg["wrong_count"]))
            for cap in (96, 512):
                hits = [t for label, t in obs if label == 1 and t <= cap]
                row[f"hits{cap}"] = len(hits)
                row[f"wrong{cap}"] = sum(label == 0 and t <= cap for label, t in obs)
                row[f"total_tokens{cap}"] = sum(min(t, cap) for _, t in obs)
                row[f"hit_tokens{cap}"] = sum(hits)
            row["paired_n"] = int(cost["paired_n"])
            for field in ("mean_T", "mean_TC", "mean_abs_error", "spearman"):
                row[field] = float(cost[field])
            yield row


def summary(r, cap):
    n, hits, wrong = (int(r[k]) for k in ("n", f"hits{cap}", f"wrong{cap}"))
    fp, base = int(r["fp512"]), int(r["base_n"])
    if not (0 < hits <= n - wrong <= n and 0 <= fp <= base):
        raise ValueError("Inconsistent counts")
    return dict(model=r["model"], rule=r["rule"], tau=f"{float(r['tau']):.2f}",
                **{f"TPR_pct_{cap}": f"{100*hits/n:.2f}",
                   f"mean_all_{cap}": f"{int(r[f'total_tokens{cap}'])/n:.2f}",
                   f"mean_correct_{cap}": f"{int(r[f'hit_tokens{cap}'])/hits:.2f}",
                   "FPR_pct_512": f"{100*fp/base:.2f}",
                   f"wrong_{cap}": wrong, f"undecided_{cap}": n-hits-wrong})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=4, type=Path, metavar=("OPT", "QWEN", "X_OPT", "X_QWEN"),
                        help="Two six-rule result directories, then two XMark analysis directories")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/detection_tables")
    args = parser.parse_args()
    if args.runs:
        rows = [r for i, folder in enumerate(args.runs)
                for r in aggregate(MODELS[i % 2], folder, i >= 2)]
        write(args.out / "detection_counts.csv", rows)
    else:
        rows = list(read(DATA / "detection_counts.csv"))
    expected = {(m, r, t) for m in MODELS for r in (*RULES, "xmark") for t in TAUS}
    if len(rows) != len(expected) or {(r["model"], r["rule"], float(r["tau"])) for r in rows} != expected:
        raise ValueError("Missing or duplicate model/rule/tau")
    write(args.out / "main.csv", [summary(r, 96) for r in rows if float(r["tau"]) == .99])
    write(args.out / "xmark.csv", [dict(summary(r, 512), mean_TC=f"{float(r['mean_TC']):.2f}",
                                      MAE=f"{float(r['mean_abs_error']):.2f}")
                                  for r in rows if r["rule"] == "xmark"])
    fields = ("model", "rule", "tau", "paired_n", "mean_T", "mean_TC", "mean_abs_error", "spearman")
    write(args.out / "cost_length.csv", [{k: r[k] for k in fields} for r in rows if r["rule"] != "xmark"])
    print("Wrote detection summaries to", args.out)


if __name__ == "__main__":
    main()
