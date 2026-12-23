# diffusion-from-scratch

A diffusion model written from scratch in NumPy on a laptop CPU. It reuses the autograd engine from [gpt-from-scratch](https://github.com/kr1xh/gpt-from-scratch), adds a transformer denoiser in the DiT style, and trains and samples class-conditional MNIST digits. Every study is measured against PyTorch or against a stated reference, and every number in the report regenerates from a command.

Work in progress. The design is in [docs/design.md](docs/design.md).

## What exists now (v0.1.0)

The engine pieces for the denoiser:

- patch and unpatch, sine-cosine position embedding, timestep and label embedding (with a null label), covered by their own tests
- the adaLN-Zero transformer block and the full DiT, 1,869,072 parameters at the default size (28 pixels, patch 4, width 128, 6 layers, 4 heads), both checked against a float64 PyTorch reference
- an EMA of the weights with warm-up, covered by its own tests

There is no noise schedule, sampler or training script yet. They come in the next releases.

## Install

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

## Step time

One training step is: draw noise, forward, loss, backward, AdamW, EMA update. Until the noise schedule exists the step uses random timesteps, an epsilon target and a mean squared error on the output, so the number measures cost and not training quality.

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
