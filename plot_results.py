"""
Generate report figures (PNG) from the JSON logs in `outputs/logs/`.

This is not part of the core training algorithm, but it is useful for the PDF:
- SSL loss curve
- kNN monitor curve
- LP and supervised train/test curves
- A simple bar chart comparing best metrics

Run:
  python plot_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def _load_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSON with list field 'rows': {path}")
    return rows


def plot_ssl(ssl_rows: list[dict], out_dir: Path) -> None:
    epochs = [r["epoch"] for r in ssl_rows]
    losses = [r["ssl_loss"] for r in ssl_rows]

    plt.figure(figsize=(8.5, 5))
    plt.plot(epochs, losses, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Mean NT-Xent loss")
    plt.title("SimCLR SSL training loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "ssl_loss.png"
    plt.savefig(out_path, dpi=200)
    plt.close()

    knn_epochs = []
    knn_vals = []
    for r in ssl_rows:
        if "knn_acc" in r:
            knn_epochs.append(r["epoch"])
            knn_vals.append(r["knn_acc"])

    plt.figure(figsize=(8.5, 5))
    plt.plot(knn_epochs, knn_vals, marker="o", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("kNN accuracy (%)")
    plt.title("kNN monitor (encoder features, test set)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "ssl_knn_monitor.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_linear_probe(lp_rows: list[dict], out_dir: Path) -> None:
    epochs = [r["epoch"] for r in lp_rows]
    train_acc = [r["train_acc"] for r in lp_rows]
    test_acc = [r["test_acc"] for r in lp_rows]

    plt.figure(figsize=(8.5, 5))
    plt.plot(epochs, train_acc, label="Train acc", linewidth=2)
    plt.plot(epochs, test_acc, label="Test acc", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Linear probing (frozen SSL encoder)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "linear_probe_curves.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_supervised(sl_rows: list[dict], out_dir: Path) -> None:
    epochs = [r["epoch"] for r in sl_rows]
    train_acc = [r["train_acc"] for r in sl_rows]
    test_acc = [r["test_acc"] for r in sl_rows]

    plt.figure(figsize=(8.5, 5))
    plt.plot(epochs, train_acc, label="Train acc", linewidth=2)
    plt.plot(epochs, test_acc, label="Test acc", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Supervised baseline")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "supervised_curves.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_comparison(ssl_best_knn: float, lp_best: float, sl_best: float, out_dir: Path) -> None:
    labels = ["SSL kNN (monitor)", "SSL + linear probe", "Supervised"]
    vals = [ssl_best_knn, lp_best, sl_best]

    plt.figure(figsize=(8.5, 5))
    bars = plt.bar(labels, vals)
    plt.ylabel("Accuracy (%)")
    plt.title("Comparison (best observed)")
    plt.grid(True, axis="y", alpha=0.3)

    for bar, v in zip(bars, vals, strict=True):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.5,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    plt.tight_layout()
    out_path = out_dir / "comparison_bar.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training logs into PNG figures.")
    parser.add_argument("--logs-dir", type=str, default="outputs/logs")
    parser.add_argument("--figures-dir", type=str, default="outputs/figures")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    ssl_rows = _load_rows(logs_dir / "ssl_train_log.json")
    lp_rows = _load_rows(logs_dir / "linear_probe_log.json")
    sl_rows = _load_rows(logs_dir / "supervised_log.json")

    plot_ssl(ssl_rows, figures_dir)
    plot_linear_probe(lp_rows, figures_dir)
    plot_supervised(sl_rows, figures_dir)

    ssl_knn_vals = [float(r["knn_acc"]) for r in ssl_rows if "knn_acc" in r]
    ssl_best_knn = max(ssl_knn_vals) if ssl_knn_vals else float("nan")

    lp_payload = json.loads((logs_dir / "linear_probe_log.json").read_text(encoding="utf-8"))
    sl_payload = json.loads((logs_dir / "supervised_log.json").read_text(encoding="utf-8"))

    lp_best = float(lp_payload.get("best_test_acc", float("nan")))
    sl_best = float(sl_payload.get("best_test_acc", float("nan")))

    plot_comparison(ssl_best_knn, lp_best, sl_best, figures_dir)

    print("Saved figures:")
    for name in (
        "ssl_loss.png",
        "ssl_knn_monitor.png",
        "linear_probe_curves.png",
        "supervised_curves.png",
        "comparison_bar.png",
    ):
        print(f"- {figures_dir / name}")


if __name__ == "__main__":
    main()
