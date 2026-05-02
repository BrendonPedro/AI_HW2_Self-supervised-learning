# Compute Constraint Note (for report)

Use or adapt this paragraph in your report if you use the 24h CPU profile:

> Due to hardware limitations (CPU-only execution and no dedicated GPU during the experiment window), we used a reduced-compute training profile for the main comparison runs. Specifically, we reduced SimCLR pretraining from 200 to 40 epochs, changed kNN monitor frequency from every 5 epochs to every 10 epochs, and reduced supervised baseline training from 200 to 60 epochs. We kept the linear probing protocol at 100 epochs (as specified in the handout's fixed setting) and used the full CIFAR-10 training/test sets. These changes primarily affect absolute performance ceilings; relative trends between self-supervised and supervised settings are still reported and discussed under this constraint.

## Exact profile used

- Config file: `configs/simclr_24h_cpu.yaml`
- SSL epochs: `40` (baseline handout suggestion: `200`)
- kNN monitor frequency: every `10` epochs (baseline: `5`)
- Linear probe epochs: `100` (kept fixed)
- Supervised epochs: `60` (baseline handout suggestion: `200`)
