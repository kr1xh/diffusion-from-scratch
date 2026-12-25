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

---

## Running training jobs side by side on this laptop

The later studies train many models, so I measured how many jobs can share the 4 cores before each one slows down too much. This is a measurement of the machine and decides how many sweep runs go in parallel. It is not one of the numbered studies.

```
python -m experiments.concurrency --jobs 1 2 3 --steps 20
```

About 3 minutes for one run of the command.

**Setup.** Each job is a separate process that trains the default model on real MNIST batches. Every job runs 2 warm-up steps and then 20 timed steps, and all jobs start together once each is ready. The 4 cores are split between the jobs, so each process gets `OPENBLAS_NUM_THREADS` of 4, 2 and 1. A sampler reads the free physical memory every 2 seconds while the jobs run. The best count is the one with the highest total steps per second among the counts that left at least 500 MB free.

I ran the command twice, back to back, on AC power.

| Jobs | Threads each | Seconds per step, run 1 | Seconds per step, run 2 | Total steps per second, run 1 | Total steps per second, run 2 | Lowest free RAM, run 1 | Lowest free RAM, run 2 |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 1.46 | 1.26 | 0.684 | 0.794 | 1360 MB | 3112 MB |
| 2 | 2 | 2.02 and 2.03 | 1.87 and 1.87 | 0.989 | 1.071 | 1202 MB | 1916 MB |
| 3 | 1 | 2.50, 2.49 and 2.52 | 2.39, 2.42 and 2.39 | 1.197 | 1.251 | 594 MB | 1177 MB |

Free RAM before the run was 2639 MB for run 1 and 4321 MB for run 2.

**Answer.** Three jobs at one thread each give the most total work in both runs, 1.6 to 1.75 times the throughput of a single job at four threads. Each job runs slower in return, 2.4 to 2.5 seconds per step against 1.3 to 1.5, so a run takes longer on the clock but three finish together. Two jobs land in between. The one-job time in run 2 (1.26 s per step) matches the study 1 engine time of 1.25 s per step.

**Limits.**
- Two runs of 20 steps each. The order of the three counts is the same in both runs, but throughput moved by 4.5% to 16% between them.
- The free memory at the start differed by 1.7 GB between the runs because of other programs, so the lowest-free figures do not compare across runs. Run 1 cleared the 500 MB floor by only 94 MB with three jobs. Free memory fell by 2.0 GB in run 1 and 3.1 GB in run 2 while three jobs ran, and other programs moved it too, so I take about 3.6 GB free as the level a three-job sweep needs to keep 500 MB spare. That is a rough estimate. With less free, the sweep runs fewer jobs.
- The counts always ran in the order 1, 2, 3, so three jobs ran last, on a warmer chip. That works against three jobs.
- Before run 1 another program kept the CPU at 54 to 98% busy for about 8 seconds, before the jobs started. The jobs' own step times in that run agree with each other to within 1.5%.
- Only splits that use the 4 cores were tried. Two jobs with four threads each, or four jobs, were not measured.
- The timed windows overlap because the jobs start together, but nothing forces them to end together, so a job that finishes first leaves the rest slightly more room at the end.
