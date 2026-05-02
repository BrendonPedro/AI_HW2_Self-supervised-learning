# SimCLR Assignment 2 Scaffold

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Entrypoints

```bash
python train_ssl.py --config configs/simclr_baseline.yaml --save-aug-preview
python linear_probe.py --config configs/simclr_baseline.yaml --ssl-checkpoint outputs/checkpoints/ssl_best.pt
python train_supervised.py --config configs/simclr_baseline.yaml
python evaluate.py --config configs/simclr_baseline.yaml
```

## 24-hour CPU profile (recommended for your current machine)

Use this profile if you need results within ~24 hours on CPU:

```bash
python train_ssl.py --config configs/simclr_24h_cpu.yaml --save-aug-preview
python linear_probe.py --config configs/simclr_24h_cpu.yaml --ssl-checkpoint outputs/checkpoints/ssl_best.pt
python train_supervised.py --config configs/simclr_24h_cpu.yaml
python evaluate.py --config configs/simclr_24h_cpu.yaml
```

Or one command:

```bash
python run_all.py --config configs/simclr_24h_cpu.yaml --save-aug-preview
```

Key differences from baseline:
- SSL epochs: `40` (instead of `200`)
- kNN monitor: every `10` epochs (instead of `5`)
- Linear probe: `100` epochs (kept fixed)
- Supervised: `60` epochs (instead of `200`)

If a previous run is still active, stop it first, then restart with the new config.

The SSL preview image is saved to `outputs/figures/ssl_aug_pairs_preview.png`.

Training outputs:
- checkpoints: `outputs/checkpoints/*.pt`
- logs: `outputs/logs/*.json`
  - also writes `outputs/logs/evaluation_summary.json` after `evaluate.py`
- figures: `outputs/figures/*`

## Generate report figures from logs

After training finishes, generate PNG plots:

```bash
python plot_results.py
```
