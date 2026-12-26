"""Post-hoc threshold/EOS sensitivity using saved trajectories, without inference."""
import argparse
import csv
import json

import numpy as np

from run_detection_pilot import first_exit, wilson_interval, write_csv


def decisions_before_end(scores, alpha, beta, ends):
    decision, observed = first_exit(scores, alpha, beta)
    ends = np.asarray(ends)
    if ends.shape != observed.shape or np.any(ends < 1) or np.any(ends > scores.shape[1]):
        raise ValueError("End positions must be within each recorded trajectory.")
    decision[observed > ends] = -1
    return decision, np.minimum(observed, ends)


def analyze(output, error_levels):
    from pathlib import Path
    output = Path(output)
    metadata = json.loads((output / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError("Wait until the generation run is complete.")
    groups = json.loads((output / "groups.json").read_text())
    with (output / "decisions.csv").open(newline="") as handle:
        recorded = list(csv.DictReader(handle))
    eos_by_id = {
        (r["rule"], float(r["tau"]), r["mode"], int(r["manifest_index"])):
        int(r["first_eos_token"]) if r["first_eos_token"] else None for r in recorded
    }
    rows = []
    for group in groups:
        with np.load(output / group["trace_file"], allow_pickle=False) as trace:
            scores = np.cumsum(trace["log_e"], axis=1)
            n, horizon = scores.shape
            ends = np.array([
                eos_by_id[(group["rule"], group["tau"], group["mode"], int(i))] or horizon
                for i in trace["manifest_indices"]
            ])
        for error in error_levels:
            for policy in (f"fixed_{horizon}", "stop_at_eos"):
                terminal = ends if policy == "stop_at_eos" else np.full(n, horizon)
                decision, observed = decisions_before_end(scores, error, error, terminal)
                expected = int(group["mode"] == "qstar")
                wrong = int((decision == 1 - expected).sum())
                low, high = wilson_interval(wrong, n)
                rows.append(dict(rule=group["rule"], tau=group["tau"], mode=group["mode"],
                    error_level=error, policy=policy, n=n,
                    correct=int((decision == expected).sum()), wrong=wrong,
                    undecided=int((decision < 0).sum()), mean_observed_tokens=float(observed.mean()),
                    wrong_wilson95_low=low, wrong_wilson95_high=high))
    write_csv(output / "threshold_eos_sensitivity.csv", rows)
    print(f"Wrote {len(rows)} descriptive sensitivity rows; no new trajectories generated.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    parser.add_argument("--error-levels", type=float, nargs="+", default=[.05, .01, .001])
    args = parser.parse_args()
    analyze(args.output_dir, args.error_levels)
