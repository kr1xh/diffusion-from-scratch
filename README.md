# diffusion-from-scratch

A diffusion model written from scratch in NumPy on a laptop CPU. It reuses the autograd engine from [gpt-from-scratch](https://github.com/kr1xh/gpt-from-scratch), adds a transformer denoiser in the DiT style, and trains and samples class-conditional MNIST digits. Every study is measured against PyTorch or against a stated reference, and every number in the report regenerates from a command.

Work in progress. The design is in [docs/design.md](docs/design.md).

![Training and sampling share one denoiser. An image and its label are noised, the denoiser learns to remove the noise, and a sampler calls it step by step to turn pure noise into digits.](docs/figures/pipeline.png)

## What works now (v0.3.0)

The diffusion core is in place and tested, the engine follows PyTorch in float64, and a first small model draws digits a classifier can read. Only the parity study and the pilot are done, so `REPORT.md` has no other study results yet.

- the parity study against a PyTorch twin, the MNIST classifier that scores samples, a measurement of how many training jobs share the laptop, and a pilot that chose the learning rate and EMA decay and ran the sample gate (details in `REPORT.md`)
- noise schedules (linear and cosine), the forward noising step, the conversions between noise, clean image and velocity, and the straight flow path
- the training batch and loss for both objectives: noise prediction (`eps`) and flow velocity (`flow`)
- four samplers: DDIM with an eta knob and ancestral for `eps` runs, Euler and midpoint for `flow` runs, plus classifier-free guidance with a null label
- a resumable trainer with AdamW, a cosine learning rate, gradient clipping, EMA weights and checkpoints that are written atomically
- a verified MNIST download and a command that samples a grid of digits from a run
- from v0.1.0: patch and unpatch, sine-cosine position embedding, timestep and label embedding, the adaLN-Zero block and the full DiT (1,869,072 parameters at the default size of 28 pixels, patch 4, width 128, 6 layers and 4 heads, checked against a float64 PyTorch reference), and an EMA of the weights with warm-up

### Get the data

```
python -m scratchdiff.data --root data
```

This downloads the four MNIST files, checks each against a pinned SHA-256 digest and refuses a file that does not match. The mirrors are listed in `src/scratchdiff/data.py`.

### Train and sample

There is no training command line yet, so `train` is the entry point. The run folder it writes is what the sampling command reads:

```python
from pathlib import Path

from scratchdiff.data import load_mnist, to_unit_range
from scratchdiff.nn import DiTConfig
from scratchdiff.train import TrainConfig, train

mnist = load_mnist(Path("data"))
x = to_unit_range(mnist.x_train).reshape(-1, 1, 28, 28)
cfg = TrainConfig(model=DiTConfig(), steps=1000)
train(cfg, x, mnist.y_train, Path("runs/first"))
```

A default-size trainer step took about 1.4 s on the laptop described below, so 1000 steps take about 23 minutes. If a run is interrupted, call `train` again with the same arguments and it resumes from the last checkpoint. The next section says how long a model needs.

```
python -m scratchdiff.sample --run runs/first --n 20 --out grid.png
```

Each row of the PNG holds one image of every class. `--sampler` takes `ddim` or `ancestral` for an `eps` run and `euler` or `midpoint` for a `flow` run. `--steps` sets the step count (ancestral always takes 1000). `--ema` picks the EMA decay, or `none` for the raw weights. `--guidance` sets the guidance scale: 1 is off, and any other value needs a run trained with label dropout.

### First samples

The pilot gate trains one model and has a small MNIST classifier (0.989 on real test digits) read 1000 samples, 100 per digit. I fixed the rule before the first run: at least 0.80 of the samples must read as the digit that was asked for. The default model on 28 by 28 images reached 0.262 after 2500 steps. A smaller model (width 96, 4 layers) trained on 2 by 2 average-pooled 14 by 14 images with patch size 2 reached 0.971 after 6000 steps, which took about 70 minutes on the laptop. Here are its first 100 samples, one requested digit per column:

![Ten rows of ten generated digits, one column for each requested digit from 0 to 9, mostly clean strokes with a few broken 2s, 4s, 8s and 9s](docs/figures/pilot_samples.png)

The pass is at half resolution with one seed, and the classifier reads the samples repeated back to 28 by 28. `REPORT.md` has the full table, the runs that failed and the limits.

```
python -m experiments.mnist_classifier
python -m experiments.pilot gate --lr 2e-3 --ema 0.999 --steps 6000 --d-model 96 --n-layer 4 --pool-2x --out-dir results/pilot_fb2
```

## Install

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

## Step time

The benchmark step is: draw noise, forward, loss, backward, AdamW, EMA update. It uses random timesteps, an epsilon target and a mean squared error on the output, so the number measures cost and not training quality. The trainer also draws each batch from the data, applies the noise schedule and clips the gradient. Timed by hand over 13 steps at the default size, its median step was 1.37 s.

```
python bench/step_time.py --batch 64 --repeats 5
python bench/step_time.py --batch 64 --repeats 5 --d-model 96 --n-layer 4
```

| Config | Parameters | Batch | ms per step |
|---|---|---|---|
| width 128, 6 layers (default) | 1,869,072 | 64 | 1227 |
| width 96, 4 layers | 726,160 | 64 | 573 |

Measured on an 8-thread AMD laptop CPU (Python 3.12.10, NumPy 2.5.5, BLAS thread count left at its default). Each number is the minimum over 5 repeats of 3 steps after one warm-up step. The median was within 3% of the minimum.

A short profile of a default-size step puts the largest costs in the matrix products (backward first, then forward), the walk over the autograd graph, the GELU and the additions. The proportions are approximate. Nothing was optimized.
