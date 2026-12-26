"""Validate disjoint Qwen worker outputs and assemble one analyzable run."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from run_detection_qwen import batch_plan
from run_detection_full import save_json
from reproducibility import sha256_file
from analyze_detection_full import validate_run


def merge(root, destination, num_shards):
    if destination.exists():
        raise ValueError("Merge destination must be new; do not overwrite an existing run.")
    contracts, all_records, manifest_paths, runtimes = [], {}, [], []
    fields = ("config", "source_sha256", "partition_sha256", "reference_manifest_sha256",
              "manifest_sha256", "python", "torch", "transformers")
    for rank in range(num_shards):
        folder = root / f"worker_{rank}"
        contract = json.loads((folder / "contract.json").read_text())
        execution = contract.get("execution", {})
        if execution != dict(num_shards=num_shards, shard_index=rank, assignment="global_batch_index_modulo"):
            raise ValueError(f"Worker {rank}: wrong shard assignment.")
        if contracts and any(contract[k] != contracts[0][k] for k in fields):
            raise ValueError(f"Worker {rank}: incompatible protocol, inputs, source or environment.")
        contracts.append(contract)
        runtime = json.loads((folder / "runtime.json").read_text())
        if runtimes and any(runtime[k] != runtimes[0][k] for k in ("gpu", "torch", "transformers", "model_dtype", "model_revision")):
            raise ValueError(f"Worker {rank}: incompatible inference runtime.")
        runtimes.append(runtime)
        manifest = folder / "manifest.jsonl"
        if sha256_file(manifest) != contract["manifest_sha256"]:
            raise ValueError(f"Worker {rank}: changed manifest.")
        manifest_paths.append(manifest)
        progress = json.loads((folder / "progress.json").read_text())
        plan = batch_plan(contract["config"], rank, num_shards)
        if progress["status"] != "complete" or progress["completed_batches"] != len(plan) or progress["total_batches"] != len(plan):
            raise ValueError(f"Worker {rank} is incomplete: {progress}")
        expected = {f"{name}_{offset:05d}.npz": (name, rules, tau, offset, count)
                    for name, rules, tau, offset, count in plan}
        files = list((folder / "chunks").glob("*.json"))
        if {p.stem + ".npz" for p in files} != set(expected):
            raise ValueError(f"Worker {rank}: missing or extra chunks.")
        for meta in files:
            r = json.loads(meta.read_text())
            filename = meta.stem + ".npz"
            name, rules, tau, offset, count = expected[filename]
            if r["file"] != filename or (r["group"], r["rules"], r["tau"], r["offset"], r["count"]) != (name, rules, tau, offset, count):
                raise ValueError(f"Invalid chunk metadata: {meta}")
            artifact = folder / "chunks" / filename
            if sha256_file(artifact) != r["sha256"] or filename in all_records:
                raise ValueError(f"Duplicate or corrupted chunk: {artifact}")
            with np.load(artifact, allow_pickle=False) as z:
                if not np.array_equal(z["sample_indices"], np.arange(offset, offset + count)):
                    raise ValueError(f"Wrong sample assignment: {artifact}")
            all_records[filename] = (artifact, meta)
    expected_full = {f"{name}_{offset:05d}.npz" for name, _, _, offset, _ in batch_plan(contracts[0]["config"])}
    if set(all_records) != expected_full:
        raise ValueError("Merged batch coverage is not exactly the full experiment.")
    # Validate everything before creating output; publish only a complete staging directory.
    staging = destination.with_name(destination.name + ".merging")
    staging.mkdir(parents=True, exist_ok=False)
    (staging / "chunks").mkdir()
    contract = dict(contracts[0])
    contract.pop("execution", None)
    save_json(staging / "contract.json", contract)
    shutil.copy2(manifest_paths[0], staging / "manifest.jsonl")
    for artifact, meta in all_records.values():
        shutil.copy2(artifact, staging / "chunks" / artifact.name)
        shutil.copy2(meta, staging / "chunks" / meta.name)
    save_json(staging / "progress.json", dict(status="complete", completed_batches=len(all_records), total_batches=len(all_records)))
    save_json(staging / "merge_audit.json", dict(num_shards=num_shards, batch_count=len(all_records),
        source_workers=[str(root / f"worker_{i}") for i in range(num_shards)], runtimes=runtimes,
        assignment="Disjoint global batch indices; original per-batch seeds and sample indices unchanged."))
    validate_run(staging)
    staging.rename(destination)
    print(f"Merged and validated {len(all_records)} batches: {destination}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-shards", type=int, default=4)
    a = p.parse_args()
    if a.num_shards < 2:
        p.error("Expected at least two shards.")
    merge(a.worker_root.resolve(), a.output_dir.resolve(), a.num_shards)
