# Assignment 2 Execution Plan (SimCLR on CIFAR-10)

This plan converts the assignment PDF + SimCLR paper + starter notes into an execution framework with concrete tasks and subtasks.

## Project status (this repo)

- **Code + experiments (required path)**: complete for the **24h CPU profile** via `configs/simclr_24h_cpu.yaml` (full run completed; logs + checkpoints + figures generated).
- **Report PDF**: not included in-repo (write externally), but result numbers + figure assets are ready under `report/` and `outputs/figures/`.
- **Optional extra experiments** (ablations / transfer): not run by default; only if you have time.

## 0) Scope Lock (Required vs Optional)

- **Required deliverables**
  - Implement SimCLR (SSL) on CIFAR-10 from scratch.
  - Use modified ResNet-18 backbone for CIFAR-10:
    - first conv: `3x3`, stride `1`, padding `1`
    - replace first maxpool with `Identity`
  - Add projector MLP (`512 -> 512 -> 128` suggested baseline).
  - Train with NT-Xent contrastive loss.
  - Track SSL loss and kNN monitor accuracy during training.
  - Run linear probing after SSL training (freeze encoder, train only linear head).
  - Train supervised baseline from scratch (same backbone, classifier `512 -> 10`).
  - Compare SSL linear probing vs supervised baseline.
  - Write report PDF (max 10 pages excluding code appendix) with required sections.

- **Optional experiments**
  - Random frozen backbone baseline.
  - Temperature ablation (`0.1`, `0.5`, `5.0`).
  - Batch-size ablation.
  - Remove projector head.
  - Cross-dataset linear probing (e.g., CIFAR-100/STL-10) with same LP settings.

---

## 1) Project Setup and Skeleton

### 1.1 Repository structure
- [ ] Create folders:
  - [ ] `src/` (core code)
  - [ ] `configs/` (hyperparameters)
  - [ ] `outputs/` (checkpoints, logs, plots)
  - [ ] `report/` (figures, tables, draft)
- [ ] Define a clear entry strategy:
  - [ ] `train_ssl.py`
  - [ ] `linear_probe.py`
  - [ ] `train_supervised.py`
  - [ ] `evaluate.py`

### 1.2 Environment
- [ ] Install dependencies (framework + plotting + metrics).
- [ ] Confirm GPU device visibility.
- [ ] Set deterministic seed controls (Python, NumPy, framework).

### 1.3 Config-first workflow
- [ ] Create baseline config with assignment defaults:
  - [ ] optimizer: Adam
  - [ ] SSL LR: `3e-4`
  - [ ] weight decay: `1e-6`
  - [ ] temperature: `0.5`
  - [ ] SSL epochs: `200`
  - [ ] kNN: `k=20`, evaluate every `5` epochs
  - [ ] LP: Adam, LR `1e-3`, WD `1e-6`, `100` epochs
  - [ ] batch size: hardware-dependent (record actual value)

---

## 2) Data Pipeline

### 2.1 CIFAR-10 data loading
- [ ] Download/load train and test sets.
- [ ] Verify class mapping and sample counts (`50k/10k`).

### 2.2 SSL augmentations (two-view transform)
- [ ] Implement two independent views per image.
- [ ] Include:
  - [ ] random resized crop to `32x32`
  - [ ] random horizontal flip
  - [ ] color jitter
  - [ ] random grayscale
  - [ ] normalization
- [ ] Validate transform outputs by plotting paired views.

### 2.3 Non-SSL transforms
- [ ] Linear probe transforms (consistent and documented).
- [ ] Supervised baseline transforms (consistent and documented).

---

## 3) Model Components

### 3.1 Encoder
- [ ] Implement modified ResNet-18 for CIFAR-10.
- [ ] Ensure output representation dimension = `512` after global avg pooling.

### 3.2 Projector head
- [ ] Implement MLP `512 -> 512 -> 128` with nonlinearity.
- [ ] Return both `h` (encoder output) and `z` (projected output).

### 3.3 Supervised head
- [ ] Implement classifier `512 -> 10` for supervised training.

---

## 4) SSL Objective and Training Engine

### 4.1 NT-Xent loss
- [ ] L2-normalize `z`.
- [ ] Build pairwise cosine similarity matrix for `2N` views.
- [ ] Mask self-similarity terms.
- [ ] Compute symmetric positive-pair loss.
- [ ] Unit test: loss decreases on a tiny sanity batch.

### 4.2 SSL training loop
- [ ] For each batch:
  - [ ] generate two views
  - [ ] forward through encoder + projector
  - [ ] compute NT-Xent
  - [ ] backward + optimizer step
- [ ] Log:
  - [ ] epoch loss
  - [ ] learning rate
  - [ ] time per epoch
- [ ] Save checkpoints regularly.

### 4.3 kNN monitor
- [ ] Extract encoder features (`h`, not projector output).
- [ ] Build train-feature bank.
- [ ] Evaluate kNN (`k=20`) on test set every 5 epochs.
- [ ] Log kNN accuracy for learning curve.

---

## 5) Evaluation Protocols

### 5.1 Linear probing (for SSL model)
- [ ] Freeze encoder fully.
- [ ] Train only linear classifier on top of `h`.
- [ ] Use fixed LP settings for all comparisons.
- [ ] Report final test accuracy.

### 5.2 Supervised baseline
- [ ] Train modified ResNet-18 + classifier from scratch on labels.
- [ ] Track train/val/test metrics.
- [ ] Report final test accuracy.

### 5.3 Comparison package (required)
- [ ] Build results table:
  - [ ] SSL + linear probe accuracy
  - [ ] Supervised baseline accuracy
- [ ] Add concise interpretation of gap and behavior differences.

---

## 6) Optional Experiment Pack (time permitting)

### 6.1 Frozen-random encoder baseline
- [ ] Keep random encoder fixed.
- [ ] Train linear head only.
- [ ] Compare against SSL/SL.

### 6.2 Temperature ablation
- [ ] Run `tau in {0.1, 0.5, 5.0}`.
- [ ] Compare both SSL loss curves and kNN curves.

### 6.3 Batch-size ablation
- [ ] Run descending feasible batch sizes.
- [ ] Track effect on convergence and kNN.

### 6.4 Projector ablation
- [ ] Remove projector, compute loss on encoder outputs.
- [ ] Compare final LP performance.

---

## 7) Plotting, Tables, and Artifact Management

### 7.1 Required plots
- [ ] SSL loss vs epoch.
- [ ] kNN accuracy vs epoch.

### 7.2 Required tables
- [ ] Final comparison table (SSL-LP vs supervised).
- [ ] Optional ablation table(s), if run.

### 7.3 Reproducibility artifacts
- [ ] Save run configs with each experiment.
- [ ] Save best checkpoints and metric CSV/JSON logs.
- [ ] Keep figure scripts so plots are reproducible.

---

## 8) Report Assembly (PDF)

### 8.1 Required report sections
- [ ] Research question and motivation.
- [ ] Method description (not code-dump style).
- [ ] Experiments + evaluation results.
- [ ] Discussion.
- [ ] References.
- [ ] Code appendix (separate section/page, excluded from 10-page limit).

### 8.2 Writing checklist aligned with grading expectations
- [ ] Explain what each result means (not just numbers).
- [ ] Use proper tables/plots (no screenshots of terminal output).
- [ ] Mention external resources used (libraries, OSS, AI tools if required).
- [ ] Keep legibility constraints (font sizes per handout).

### 8.3 Final submission checks
- [ ] Include student ID on first page and filename.
- [ ] Export clean PDF.
- [ ] Confirm all required experiments are present.
- [ ] Submit before deadline.

---

## 9) Execution Order We Will Follow

1. Setup + config + folder skeleton  
2. CIFAR-10 loaders + SSL augmentations  
3. Encoder/projector + NT-Xent implementation  
4. SSL training with logging + checkpointing  
5. kNN monitor integration  
6. Linear probing run  
7. Supervised baseline run  
8. Results table/plots generation  
9. Optional ablations (if time)  
10. Report drafting/finalization

---

## 10) Definition of Done (Minimum Pass)

- [ ] SimCLR training completes with logged loss and kNN curves.
- [ ] Linear probing result obtained from frozen SSL encoder.
- [ ] Supervised baseline result obtained from scratch.
- [ ] Direct SSL-vs-supervised comparison included in report.
- [ ] PDF report complete and compliant with assignment constraints.

---

## 11) 24-hour CPU Execution Profile (Documented Deviation)

If compute is constrained to CPU-only and deadline is tight, use:

- Config: `configs/simclr_24h_cpu.yaml`
- SSL: `40` epochs
- kNN monitor: every `10` epochs
- Linear probe: `100` epochs (kept fixed)
- Supervised baseline: `60` epochs

Documentation requirement:
- In report, explicitly describe these deviations from baseline defaults and explain they were due to compute constraints.
- Use `report/COMPUTE_CONSTRAINT_NOTE.md` as the reference text block.

