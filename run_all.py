"""
Convenience runner: SSL pretrain -> linear probe -> supervised -> evaluate -> plot figures.

This is optional (the assignment can be completed by running the scripts individually),
but it makes reproduction easier for your report/code appendix.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SSL → LP → SL → evaluate → plots.")
    parser.add_argument("--config", type=str, default="configs/simclr_24h_cpu.yaml")
    parser.add_argument("--save-aug-preview", action="store_true")
    parser.add_argument("--skip-ssl", action="store_true")
    parser.add_argument("--skip-linear-probe", action="store_true")
    parser.add_argument("--skip-supervised", action="store_true")
    parser.add_argument("--skip-evaluate", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    py = sys.executable

    ssl_cmd = [py, str(root / "train_ssl.py"), "--config", args.config]
    if args.save_aug_preview:
        ssl_cmd.append("--save-aug-preview")

    if not args.skip_ssl:
        run(ssl_cmd)

    if not args.skip_linear_probe:
        run(
            [
                py,
                str(root / "linear_probe.py"),
                "--config",
                args.config,
                "--ssl-checkpoint",
                str(root / "outputs" / "checkpoints" / "ssl_best.pt"),
            ]
        )

    if not args.skip_supervised:
        run([py, str(root / "train_supervised.py"), "--config", args.config])

    if not args.skip_evaluate:
        run([py, str(root / "evaluate.py"), "--config", args.config])

    if not args.skip_plots:
        run([py, str(root / "plot_results.py")])


if __name__ == "__main__":
    main()
