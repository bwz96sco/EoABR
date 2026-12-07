"""Replay a released policy and compare its QoE with the recorded values."""

import argparse
import contextlib
import csv
import io
import tempfile
from pathlib import Path

import numpy as np

from collect_results import VIDEO_LEN, _parse_scheme_logs_from_dir
from eval_eoh_in_sabr import load_score_fn_from_py, run_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="Directory containing policy.py and results.csv")
    parser.add_argument("--dataset", help="Replay only this trace set")
    args = parser.parse_args()

    with (args.artifact / "results.csv").open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if args.dataset in (None, row["dataset"])]
    if not rows:
        parser.error(f"{args.dataset!r} is not a trace set in {args.artifact}")

    score, _ = load_score_fn_from_py(str(args.artifact / "policy.py"))
    passed = True
    for row in rows:
        dataset = row["dataset"]
        with tempfile.TemporaryDirectory(prefix="eoabr-replay-") as log_dir:
            with contextlib.redirect_stdout(io.StringIO()):
                run_evaluation(score, dataset, log_dir=log_dir)
            rewards = _parse_scheme_logs_from_dir(Path(log_dir), "sim_eoh")

        trace_count = len(rewards)
        if not trace_count:
            print(f"{dataset}: no complete trace logs")
            passed = False
            continue
        mean = float(np.mean([np.sum(trace[1:VIDEO_LEN]) for trace in rewards.values()]))
        matches = trace_count == int(row["traces"]) and f"{mean:.4f}" == row["qoe"]
        print(f"{dataset}: {trace_count} traces, QoE {mean:.4f} "
              f"(recorded {row['traces']} traces, {row['qoe']}) {'OK' if matches else 'DIFF'}")
        passed = passed and matches

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
