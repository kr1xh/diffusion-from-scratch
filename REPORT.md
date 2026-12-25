# Report

Each section asks one question, describes the setup and gives the measured answer and its limits. Every number regenerates from a clean checkout with the command shown. Runs write their raw numbers to `results/`, which is gitignored; the figures are committed in `docs/figures/`.

Hardware for every run: an AMD Ryzen 7 3700U laptop CPU (4 cores, 8 threads) with 13.9 GB of RAM and no GPU. Python 3.12.10, NumPy 2.5.5, PyTorch 2.16.0 (CPU build).


## Summary

| | Question | Answer |
|---|---|---|
| [1](#1-does-training-on-this-engine-follow-pytorch-and-how-much-slower-is-it) | Does training on this engine follow PyTorch? | In float64, yes: the largest loss gap in 300 steps is 1.9 × 10⁻¹⁴. In float32 it did not meet the rule I set in advance (6.2 × 10⁻⁵ against 10⁻⁵). PyTorch compared with copies of itself whose starting weights move by one rounding step opens gaps of the same size (8.5 × 10⁻⁵ to 1.8 × 10⁻⁴), so the rule was too tight for 300 steps. The engine takes about 1.5 times PyTorch's time per step. |

---

## 1. Does training on this engine follow PyTorch, and how much slower is it?

```
# with OPENBLAS_NUM_THREADS=4 in the environment
python -m experiments.study1_parity --steps 300 --dtype float64 --out results/study1_float64.json
python -m experiments.study1_parity --steps 300 --dtype float32 --out results/study1_float32.json
python -m experiments.study1_parity --steps 300 --dtype float32 --control
python -m experiments.study1_parity --plot docs/figures/study1_loss_gap.png
```

About 50 minutes in all. Needs the `[dev]` extra for PyTorch.

**Setup.** Both sides train the default model for 300 steps:
- **Model:** the default DiT with 6 layers, width 128, 4 heads and 4 × 4 patches of a 28 × 28 image, 1.87M parameters.
- **Same everything:** identical initial weights, and the same MNIST batches, noise and dropped labels in the same order (batch 64, eps objective, linear schedule, 10% label dropout). The learning rate is the same at every step: a 100-step warmup to 10⁻³, then cosine decay. AdamW has betas (0.9, 0.999), eps 10⁻⁸ and weight decay 0 on both sides, and gradients are clipped at 1.0. There is no EMA.
- **Implementations:** the PyTorch side is a separate file, `experiments/torch_dit.py`, written with PyTorch's own layer norm, `scaled_dot_product_attention`, tanh GELU and SiLU.
- **Threads:** 4 BLAS threads for NumPy and 4 for PyTorch. The two sides take turns inside one loop, so a busy laptop affects both.
- **Rule, fixed before any run:** the largest loss gap over the 300 steps must be at most 10⁻⁹ in float64 and at most 10⁻⁵ in float32.
- **Control:** the same comparison in float64, and a float32 run of PyTorch against three nudged copies of itself. Each copy starts from the same weights, multiplied by 1 + 6 × 10⁻⁸ × a standard normal draw, computed in float32. That moves about half of the nonzero weights by one or two rounding steps, about twice as many down as up, and leaves zero weights unchanged. The three copies use different draws.

![Loss gap per training step for the engine against PyTorch in float32 and float64, and for PyTorch against three nudged copies of itself](docs/figures/study1_loss_gap.png)

| | float32 | float64 |
|---|---|---|
| Rule set in advance | 10⁻⁵ | 10⁻⁹ |
| Largest loss gap in 300 steps | 6.2 × 10⁻⁵ | 1.9 × 10⁻¹⁴ |
| Result against the rule | Not met | Met |
| Largest weight difference after 300 steps | 2.0 × 10⁻⁴ | 1.9 × 10⁻¹³ |
| Loss at step 300, engine / PyTorch | 0.086097 / 0.086095 | 0.0860914 / 0.0860914 |
| Mean time per step, engine / PyTorch | 1245 / 834 ms | 2434 / 1573 ms |
| Engine slowdown | 1.49× | 1.55× |

| Float32 loss gap | Engine against PyTorch | PyTorch against 3 nudged copies |
|---|---|---|
| Largest gap in steps 0 to 99 | 6.1 × 10⁻⁷ | 5.2 × 10⁻⁷ to 1.4 × 10⁻⁶ |
| Median gap in steps 100 to 299 | 5.3 × 10⁻⁶ | 6.8 × 10⁻⁶ to 1.5 × 10⁻⁵ |
| Largest gap in 300 steps | 6.2 × 10⁻⁵ | 8.5 × 10⁻⁵ to 1.8 × 10⁻⁴ |

**Answer.**
- **In float64 the engine follows PyTorch to rounding error.** The largest loss gap is 1.9 × 10⁻¹⁴ and the median is 4.3 × 10⁻¹⁶ (float64's machine epsilon is 2.2 × 10⁻¹⁶), more than four orders of magnitude inside the rule. The weights end up within 1.9 × 10⁻¹³ of each other. This is the evidence that both sides compute the same function with the same update.
- **In float32 the engine did not meet the rule.** The largest gap is 6.2 × 10⁻⁵ against the 10⁻⁵ I set before running. The rule stays as written and the result is reported as not met.
- **The float32 gap is the size that rounding alone produces.** For the first 100 steps it stays at or under 6.1 × 10⁻⁷. After that it grows to around 10⁻⁵ and peaks on a few batches, the largest at step 195. PyTorch compared with a copy of itself that started one rounding step away shows the same pattern. The three copies have largest gaps of 8.5 × 10⁻⁵ to 1.8 × 10⁻⁴ and medians in steps 100 to 299 of 6.8 × 10⁻⁶ to 1.5 × 10⁻⁵. For each copy, 15 to 17 of its 20 worst steps are also among the engine's 20 worst, and its gap curve correlates with the engine's at 0.83 to 0.92 on a log scale. A rounding-level difference in the starting weights is enough to break my rule, so the rule was too tight for 300 steps of this model.
- **The engine is about 1.5 times slower than PyTorch on this CPU** in both precisions (1.49× in float32, 1.55× in float64). An earlier run of the same comparison gave 1.45× and 1.56×.

**Limits.**
- One seed, one machine and 300 steps. The float32 gap rose between steps 100 and 200 and then stayed roughly level, and I did not measure past step 300.
- The control has three nudges, and their largest gaps differ by a factor of two. The engine's gap sits below all three, which says little about where it falls in the spread. Only the order of magnitude is meaningful.
- I did not compare gradients tensor by tensor against a float64 reference, so the control supports the explanation without showing which operation contributes most.
- The PyTorch side is written from the same design as the engine. The study shows that the engine's autograd and optimiser follow PyTorch, and it can't show that the architecture itself is the right one.
- The engine's gradient clipping adds up the norm in float64, while PyTorch uses float32. That is a tiny extra difference and part of what the float32 gap measures.
- Times vary by a few percent between runs, and the laptop runs other software. In every step the engine runs before PyTorch.
