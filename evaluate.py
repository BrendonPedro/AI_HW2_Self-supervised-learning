"""
Summarize results after SSL / LP / supervised runs.

Reads JSON logs produced by training scripts and prints a compact comparison.
Also writes `outputs/logs/evaluation_summary.json` for reporting convenience.

Note: This script does not re-run evaluation; it aggregates logged metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config_utils import ensure_output_dirs, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation entrypoint.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/simclr_baseline.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ensure_output_dirs(cfg)

    logs_dir = Path(cfg["paths"]["logs_dir"])
    ssl_log = logs_dir / "ssl_train_log.json"
    lp_log = logs_dir / "linear_probe_log.json"
    sl_log = logs_dir / "supervised_log.json"

    if not (ssl_log.exists() and lp_log.exists() and sl_log.exists()):
        print("Missing one or more log files. Run SSL, LP, and SL training first.")
        return

    ssl = json.loads(ssl_log.read_text(encoding="utf-8"))
    lp = json.loads(lp_log.read_text(encoding="utf-8"))
    sl = json.loads(sl_log.read_text(encoding="utf-8"))

    ssl_rows = ssl["rows"]
    ssl_last = ssl_rows[-1]

    knn_points = [(r["epoch"], float(r["knn_acc"])) for r in ssl_rows if "knn_acc" in r]
    best_knn_epoch, best_knn = max(knn_points, key=lambda t: t[1]) if knn_points else (None, float("nan"))

    lp_rows = lp["rows"]
    lp_best_epoch, lp_best_val = max(
        ((r["epoch"], float(r["test_acc"])) for r in lp_rows),
        key=lambda t: t[1],
    )

    sl_rows = sl["rows"]
    sl_best_epoch, sl_best_val = max(
        ((r["epoch"], float(r["test_acc"])) for r in sl_rows),
        key=lambda t: t[1],
    )

    lp_best = float(lp.get("best_test_acc", lp_best_val))
    sl_best = float(sl.get("best_test_acc", sl_best_val))

    print("=== Final Comparison ===")
    print(f"SSL final loss: {ssl_last.get('ssl_loss', float('nan')):.4f}")
    if best_knn_epoch is None:
        print("SSL best kNN acc: n/a (no kNN rows found)")
    else:
        print(f"SSL best kNN acc: {best_knn:.2f}% (epoch {best_knn_epoch})")
    print(f"SSL final epoch kNN acc: {ssl_last.get('knn_acc', float('nan'))}")
    print(f"SimCLR + Linear Probe best test acc: {lp_best:.2f}% (epoch {lp_best_epoch})")
    print(f"Supervised baseline best test acc: {sl_best:.2f}% (epoch {sl_best_epoch})")

    summary = {
        "ssl_final_loss": ssl_last.get("ssl_loss"),
        "ssl_best_knn_acc": None if best_knn_epoch is None else best_knn,
        "ssl_best_knn_epoch": best_knn_epoch,
        "ssl_final_knn_acc": ssl_last.get("knn_acc"),
        "linear_probe_best_test_acc": lp_best,
        "linear_probe_best_epoch": lp_best_epoch,
        "supervised_best_test_acc": sl_best,
        "supervised_best_epoch": sl_best_epoch,
        "gap_supervised_minus_lp": sl_best - lp_best,
    }

    summary_path = logs_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote summary: {summary_path}")

    marker = logs_dir / "evaluate_done.txt"
    marker.write_text("Evaluation completed.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
