## Appendix: Code Listing

The following are the key parts of the code used in this project. The full pipeline was implemented in Python using PyTorch / torchvision, with assistance from the Cursor AI code editor (Anysphere Inc.), which helped generate and debug training scripts; all runs were executed and checked by the author.

The canonical configuration for the reported CPU-time budget experiments is:

`configs/simclr_24h_cpu.yaml`

```yaml
ssl:
  epochs: 40
  batch_size: 128
  optimizer: adam
  learning_rate: 0.0003
  weight_decay: 0.000001
  temperature: 0.5
  projector_dims: [512, 512, 128]

knn_monitor:
  enabled: true
  k: 20
  eval_every_n_epochs: 10

linear_probe:
  epochs: 100
  batch_size: 128
  optimizer: adam
  learning_rate: 0.001
  weight_decay: 0.000001

supervised:
  epochs: 60
  batch_size: 128
  optimizer: adam
  learning_rate: 0.0003
  weight_decay: 0.000001
```

---

### `train_ssl.py` (key sections; conceptual)

Implementation note: the repository implements the same components using helper modules (`src/models.py`, `src/losses.py`) rather than nesting classes inside `train_ssl.py`. The logic below matches the executed code paths.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# Backbone: ResNet-18 modified for 32x32 images (CIFAR-10)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        base = torchvision.models.resnet18(weights=None)  # train from scratch
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        base.fc = nn.Identity()
        self.backbone = base

    def forward(self, x):
        return self.backbone(x)  # [B, 512] after global average pooling

# Projection head: 512 -> 512 -> 128 (SimCLR projector g)
class Projector(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dims[0], dims[1]),
            nn.ReLU(inplace=True),
            nn.Linear(dims[1], dims[2]),
        )

    def forward(self, h):
        return self.net(h)

# NT-Xent contrastive loss (normalized temperature-scaled cross entropy)
def nt_xent_loss(z_i, z_j, temperature=0.5):
    z = torch.cat([z_i, z_j], dim=0)
    z = F.normalize(z, dim=1)

    sim = torch.mm(z, z.T) / temperature

    # mask out self-similarity terms
    N = z_i.shape[0]
    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -1e9)

    # positives follow the paired-view ordering used in our implementation
    positives = torch.cat([torch.arange(N, 2 * N, device=z.device), torch.arange(N, device=z.device)])
    return F.cross_entropy(sim, positives)
```

---

### `linear_probe.py` (key section)

```python
# Freeze the encoder — no weights change during linear probing
encoder.eval()
for p in encoder.parameters():
    p.requires_grad = False

# Only train the one-layer classifier on top
head = nn.Linear(512, 10).to(device)

optimizer = torch.optim.Adam(
    head.parameters(),
    lr=cfg["linear_probe"]["learning_rate"],
    weight_decay=cfg["linear_probe"]["weight_decay"],
)
```

Repo detail: checkpoints from SSL training store weights under `encoder.*`, so the real script loads those tensors before freezing.

---

### `train_supervised.py` (key section)

```python
# Standard end-to-end supervised training
model = nn.Sequential(encoder, nn.Linear(512, 10)).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=cfg["supervised"]["learning_rate"],
    weight_decay=cfg["supervised"]["weight_decay"],
)

for epoch in range(cfg["supervised"]["epochs"]):
    model.train()
    for x, y in train_loader:
        logits = model(x.to(device))
        loss = F.cross_entropy(logits, y.to(device))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

Repo detail: the executed code uses `SupervisedResNet18`, which is the same compositional idea (backbone + `nn.Linear(512, 10)`) with a small wrapper for saving checkpoints.
