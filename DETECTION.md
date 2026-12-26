# Detection experiments

This is an add-on to LLM_Watermarkability (base commit 99f2eac9608587ae2cdf75dfc5c24033a376b9c5).
Use the repository root as the working directory.

## Rebuild the reported numbers without model inference

    python reproduce_detection.py
    python plot_detection_tradeoff.py

The first command uses only Python 3.10+ and writes main.csv, xmark.csv and
cost_length.csv under outputs/detection_tables. The second requires Matplotlib
(tested with 3.10.3) and renders PDF and PNG under outputs/detection_figures.
The Qwen plot uses the same 64-token window for PPL and both length means.
The horizontal scale is logarithmic, with tick labels in PPL units.

The three inputs under paper_results/data contain condition-level aggregates:
* detection_counts.csv: two models, seven rules and three target probabilities.
  Each condition uses 256 watermarked continuations and 4,096 additional
  unwatermarked controls at error tolerances of 0.01 on both sides.
  The main comparison uses tau = 0.99. XMark uses the assigned message.
* detection_qwen_tradeoff.csv: 66 matched points for the six-rule plot.
* detection_repetition.csv: 64-token PPL and repeated 4-gram percentages
  (repetition_pp) for both models at tau = 0.90 and 0.99.

TPR counts correct positive decisions by the specified cap, divided by all
watermarked texts. Mean all counts tokens to either decision, charging the
cap for undecided texts. Mean correct includes only correct positive decisions
within the cap. The main comparison uses 96 tokens; the XMark supplement uses
512. FPR always uses the 512-token cap. Counts and token sums reproduce these
rates and means; paired cost-crossing statistics are supplied as summaries,
not inferred from the sums. For the main FPR intervals use the two-sided
95% Clopper-Pearson limits on fp512 out of base_n.

## Rerun the experiments

Install the repository dependencies plus SciPy and Matplotlib. Qwen needs a
Transformers release with Qwen3 support (CPU checks used 4.51.3). For a fresh
run, separately prepare the LFQA manifest per README.md, the cached LFQA train
shards, and the specified model and tokenizer revisions. Use fresh output
directories: the runners check source and input hashes on resume.

1. Use run_detection_full.py for OPT, then run_detection_qwen.py with the OPT
   reference cohort. merge_detection_qwen.py is for sharded runs.
2. Run analyze_detection_full.py and analyze_detection_cost_length.py for
   each model. For the multi-bit experiment, use run_detection_xmark.py with
   the corresponding base samples and analyze_detection_xmark.py.
3. To recompute the counts and tables from complete runs, pass directories
   in this order: python reproduce_detection.py --runs OPT_DIR QWEN_DIR
   OPT_XMARK_ANALYSIS_DIR QWEN_XMARK_ANALYSIS_DIR
4. run_tau_tradeoff.py and analyze_tau_tradeoff.py implement the additional
   target probabilities and scoring. The plot command above reads the released
   64-token aggregates, not arbitrary raw runs. Use --help on each runner
   for its input and output flags.

CPU checks from the repository root:

    python -m unittest test_detection_pilot test_detection_full test_detection_cost_length test_detection_xmark test_tau_tradeoff

Only aggregate results are distributed here. Model weights, source prompts,
individual continuations, decisions and intermediate traces are not included.
