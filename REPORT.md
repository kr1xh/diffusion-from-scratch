# Report

Each section asks one question, describes the setup and gives the measured answer and its limits. Every number regenerates from a clean checkout with the command shown. Runs write their raw numbers to `results/`, which is gitignored; the figures are committed in `docs/figures/`.

Hardware for every run: an AMD Ryzen 7 3700U laptop CPU (4 cores, 8 threads) with 13.9 GB of RAM and no GPU. Python 3.12.10, NumPy 2.5.5, PyTorch 2.16.0 (CPU build).


## Summary

| | Question | Answer |
|---|---|---|
| [1](#1-does-training-on-this-engine-follow-pytorch-and-how-much-slower-is-it) | Does training on this engine follow PyTorch? | In float64, yes: the largest loss gap in 300 steps is 1.9 × 10⁻¹⁴. In float32 it did not meet the rule I set in advance (6.2 × 10⁻⁵ against 10⁻⁵). PyTorch compared with copies of itself whose starting weights move by one rounding step opens gaps of the same size (8.5 × 10⁻⁵ to 1.8 × 10⁻⁴), so the rule was too tight for 300 steps. The engine takes about 1.5 times PyTorch's time per step. |
| [Jobs](#running-training-jobs-side-by-side-on-this-laptop) | How many training jobs can share the laptop? | Three jobs at one thread each give 1.6 to 1.75 times the throughput of one job at four threads. This was measured on the default model. |
| [Pilot](#pilot-gate-do-the-samples-read-as-the-requested-digit) | Which learning rate and EMA decay, and do the samples read as the requested digit? | Learning rate 2e-3 and EMA decay 0.999, where the decay is provisional because the shadows differ by about 0.3%. The default model on 28 by 28 images did not reach the 0.80 rule (0.262 after 2500 steps; a smaller model reached 0.659 after 6000). The smaller model on 14 by 14 pooled images passed at 0.971 after 6000 steps. One seed per run, and the classifier reads the samples repeated back to 28 by 28. |
| [Small pilot](#pilot-on-the-small-model-learning-rate-ema-decay-and-the-gate) | Do the learning rate and EMA decay hold on the small model, and do its samples read as the requested digit? | Learning rate 4e-3, the top of the grid, with EMA decay 0.999. The decay still decides nothing. 0.990 of 1000 samples read as the requested digit against the 0.80 rule. |
| [2](#2-is-fid-m-with-the-small-classifier-a-usable-yardstick) | Is FID-M with the small classifier a usable yardstick? | Not at this setting, by the rule I set in advance. The mean score rises at every level of blur, noise and masking in all five draws, and the classifier passes its 0.98 floor (0.9847). The two rules on the real-versus-real floor fail for noise: the floor between clean draws of 3000 digits spans 1.5 around a mean of 7.6, and noise with sigma 0.05 adds only 0.44. Blur of radius 1 adds 1171 and masking 5% adds 9.2, both clear of it. Study 3 leads with class accuracy. One classifier, five draws, artificial damage. |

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
- The free memory at the start differed by 1.7 GB between the runs because of other programs, so the lowest-free figures do not compare across runs. Run 1 cleared the 500 MB floor by only 94 MB with three jobs. Free memory fell by 2.0 GB in run 1 and 3.1 GB in run 2 while three jobs ran, and other programs moved it too, so I take about 3.6 GB free as the level a three-job sweep needs to keep 500 MB spare. That is a rough estimate, and the pilot section below puts it higher. With less free, the sweep runs fewer jobs.
- The counts always ran in the order 1, 2, 3, so three jobs ran last, on a warmer chip. That works against three jobs.
- Before run 1 another program kept the CPU at 54 to 98% busy for about 8 seconds, before the jobs started. The jobs' own step times in that run agree with each other to within 1.5%.
- Only splits that use the 4 cores were tried. Two jobs with four threads each, or four jobs, were not measured.
- The timed windows overlap because the jobs start together, but nothing forces them to end together, so a job that finishes first leaves the rest slightly more room at the end.

### The small model

The Phase 4 studies train the 96 wide, 4 block model on 14 by 14 images, so I measured that model on its own. The command now takes `--small`, and it only starts the job counts that fit in the free memory at that moment.

```
python -m experiments.concurrency --small --jobs 1 2 3 --steps 40
```

**Setup.** One job trains the small model on the rounded 14 by 14 MNIST digits for 2 warm-up steps and 40 timed steps with 4 threads. I ran it with `--jobs 1` only, twice, because with the 700 MB per job the command assumes, 2 and 3 jobs would have been skipped for lack of memory. Free memory before the two runs was 1050 MB and 1232 MB, with other programs open. A first attempt at 909 MB free was refused by the memory check (1 job plus the 500 MB floor needs 1200 MB at 700 MB per job), and the first run here used `--job-mb 400` to get past the check and read the real peak.

| Jobs | Threads | Seconds per step, run 1 | Seconds per step, run 2 | Peak memory of the job | Lowest free RAM, run 1 | Lowest free RAM, run 2 |
|---|---|---|---|---|---|---|
| 1 | 4 | 1.00 | 0.88 | 665 MB | 762 MB | 702 MB |

**Answer.** One small job peaks at 665 MB, about half of the 1345 MB of a default-size job. Two jobs would need 1330 MB at the measured peak plus the 500 MB floor, 1830 MB free, and the command asks for 1900 MB (700 MB per job). Free memory here stayed between 900 and 1300 MB. Counts 2 and 3 were therefore not measured, and the parallel count for the learning-rate check and study 3 is 1. Each run still checks the free memory when it starts, and with 1900 MB free or more two jobs can run. The throughput gain from parallel jobs on the small model is unmeasured.

**Limits.**
- Two runs of 40 steps each, one job each. The step times of 1.00 and 0.88 seconds are above the 0.70 seconds per step averaged over the 6000-step gate run. I did not find out why: other programs were open, the timed window is short and only 2 warm-up steps came before it, and any of these may add to the step time. I plan the 6000-step models at 0.7 to 1.0 seconds per step, which is 1.2 to 1.7 hours each. At 1.0 the nine models of study 3 take about 15 hours of training, not the 10.5 hours of the plan.
- The 700 MB figure used to pick job counts was the measured peak of 665 MB plus a little spare. A later 300-step probe of the learning-rate check measured a sweep worker at 699 MB (it also computes the test loss of each EMA shadow) and the gate scoring job at 530 MB, so the figure is now 750 MB. One job then needs 1250 MB free and two need 2000 MB.

---

## Pilot: which learning rate and EMA decay to train with

```
python -m experiments.pilot sweep --steps 2000 --lrs 5e-4 1e-3 2e-3 --emas 0.99 0.995 0.999 --parallel 3
python -m experiments.pilot plot --out docs/figures/pilot_loss.png
```

About 2 hours 22 minutes here, with one run at a time. The raw numbers go to `results/pilot/`.

**Setup.** There is one run per learning rate. Each trains the default model (1.87M parameters, noise-prediction objective, linear schedule, 10% of labels dropped) for 2000 steps with batch size 64, a 100-step warm-up, cosine decay to zero and gradient clipping at 1.0. All three runs use seed 0, so they see the same batches and the same noise. Each run keeps three EMA shadows with decay 0.99, 0.995 and 0.999. When training ends, the raw weights and each shadow are scored on the first 1024 MNIST test images: the mean squared error of the predicted noise at evenly spaced timesteps, with fixed noise and the true labels. A model that predicts no noise scores about 1.0 on this measure.

I fixed the choice rule before the run. It looks at the shadows only and takes the lowest loss. Among settings within 2% of that loss it takes the lowest learning rate, and then the larger decay.

| Learning rate | Raw weights | EMA 0.99 | EMA 0.995 | EMA 0.999 |
|---|---|---|---|---|
| 5e-4 | 0.04586 | 0.04589 | 0.04600 | 0.04601 |
| 1e-3 | 0.04136 | 0.04138 | 0.04146 | 0.04147 |
| 2e-3 | 0.03860 | 0.03862 | 0.03869 | 0.03870 |

![Training loss against step for the three pilot runs on a log axis](docs/figures/pilot_loss.png)

**Answer.** The rule picks learning rate 2e-3 with EMA decay 0.999 (loss 0.03870). The learning rate decides it. The loss falls at each higher rate: 2e-3 scores 16% below 5e-4 and 7% below 1e-3. The smoothed training curves in the figure keep the same order at all 200 logged points, with 2e-3 lowest.

The decay decides nothing. The three shadows differ by 0.2% to 0.3% inside each run, and the raw weights score slightly better than every shadow (by 0.05% to 0.07% against the best one). The shadow with the lowest loss is 0.99 at 2e-3 (0.03862). The rule took 0.999 only because all three shadows sit within 2% of that. With the warm-up formula `min(max, (1 + n) / (10 + n))` the decay reaches 0.99 at about step 890, 0.995 at about step 1790 and 0.999 at about step 8990, so in 2000 steps the 0.995 and 0.999 shadows are almost the same average. The EMA choice is provisional and I will check it again on the longer runs. (I did, in the section on the small model below: the decay still decides nothing.)

**Limits.**
- Each learning rate has one run with one seed. I did not measure how much the loss moves between seeds, so the 7% gap between 1e-3 and 2e-3 may not hold with another seed. The 16% gap to 5e-4 is more likely to. Sharing the seed means the three runs see identical batches, which makes the comparison paired.
- 2e-3 is the top of the grid and the loss was still falling as the rate went up. A higher rate may do better and was not tried.
- The score is one fixed noise draw on 1024 test images. I did not measure how much it would move with a different draw.
- The best rate after 2000 steps with a cosine decay to zero may differ from the best rate for the longer runs planned next.
- A lower loss says nothing yet about the digits the model draws. The next section checks samples.
- The runs took 1.28 to 1.60 seconds per step against 1.25 in study 1, and the third run was the slowest. The laptop ran other software. The step count is fixed, so this changes the time and not the result.
- Free memory was 1.8 to 2.7 GB when the sweep started, which only fits one job. A sweep worker peaks at about 1.36 GB, so three jobs need about 4.7 GB free with the 500 MB spare. This replaces the 3.6 GB estimate in the section above, which came from a worker that did no scoring.
- The sweep can set its step count from a timing of 10 steps. My first attempt did, under heavy load from other programs (3.1 seconds per step), and would have trained 907 steps per run. I stopped it after 4 minutes and fixed the count at 2000 instead.

---

## Pilot gate: do the samples read as the requested digit?

```
python -m experiments.pilot gate --lr 2e-3 --ema 0.999 --steps 2500 --out-dir results/pilot
python -m experiments.pilot gate --lr 2e-3 --ema 0.999 --steps 6000 --d-model 96 --n-layer 4 --out-dir results/pilot_fb1
python -m experiments.pilot gate --lr 2e-3 --ema 0.999 --steps 6000 --d-model 96 --n-layer 4 --pool-2x --out-dir results/pilot_fb2
```

About 1 hour 41 minutes, 1 hour 47 minutes and 1 hour 16 minutes here, training and sampling together. Each run writes `gate.json` and a grid image to its output folder.

**Setup.** Each run trains one fresh model with the settings the sweep chose (learning rate 2e-3, EMA decay 0.999, noise-prediction objective, linear schedule, batch size 64, seed 0), then draws 1000 samples, 100 for each digit, with the EMA weights. The sampler is DDIM with 50 steps, no added noise and guidance scale 2. The classifier from the earlier step reads every sample. The share it labels as the requested digit is the sample accuracy.

I fixed the rule before the first run: the gate passes when the sample accuracy is at least 0.80 and the classifier scores at least 0.98 on real test digits. The 0.80 was a planning value and I did not change it. The step counts were set by hand and not from a time budget, because the timing estimate moves with whatever else the laptop is doing.

The first run uses the default model on 28 by 28 images for 2500 steps, about an hour at the sweep's pace. When it failed I ran the two fallbacks in the order I had planned. The first makes the model smaller (width 96, 4 blocks). The second keeps that size and trains on images averaged over 2 by 2 blocks to 14 by 14, with patch size 2, which gives the same 49 patches per image. The classifier reads 28 by 28 images, so the samples and the real test digits are each repeated 2 by 2 back to full size before it sees them. For this run the classifier floor is the lower of 0.98 and its accuracy on real digits that were pooled and then upsampled. That accuracy is 0.9833, so the floor stayed at 0.98.

| Run | Model | Images | Steps | Training time | Seconds per step | Samples read as requested | Classifier on real digits |
|---|---|---|---|---|---|---|---|
| 1 | width 128, 6 blocks, 1.87M parameters | 28 by 28 | 2500 | 4873 s | 1.95 | 0.262 | 0.989 |
| 2 | width 96, 4 blocks, 0.73M parameters | 28 by 28 | 6000 | 6051 s | 1.01 | 0.659 | 0.989 |
| 3 | width 96, 4 blocks, 0.72M parameters | 14 by 14 pooled | 6000 | 4178 s | 0.70 | 0.971 | 0.9833 |

Sample accuracy by requested digit, 100 samples each:

| Run | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.10 | 0.41 | 0.40 | 0.28 | 0.20 | 0.21 | 0.02 | 0.19 | 0.73 | 0.08 |
| 2 | 0.96 | 0.88 | 0.57 | 0.69 | 0.52 | 0.30 | 0.75 | 0.73 | 0.84 | 0.35 |
| 3 | 1.00 | 1.00 | 0.92 | 0.98 | 1.00 | 0.97 | 1.00 | 1.00 | 0.96 | 0.88 |

![The first 100 samples of run 3, ten rows by ten columns, each column one requested digit from 0 to 9 and each row one sample of every digit](docs/figures/pilot_samples.png)

The first 100 of the 1000 samples from run 3. Each column is one requested digit, 0 to 9 from left to right, and each row holds one sample of every digit. The scores use all 1000.

![The first 100 samples of run 2, laid out the same way, mostly ragged strokes except the 0 and 1 columns](docs/figures/pilot_samples_28px.png)

The same layout for run 2, the best of the full-size runs.

**What the grids look like.** Run 1 gives scattered white blobs on black. The column for 1 shows thin vertical strokes that read as a 1, the column for 8 shows compact thick blobs, and the rest are speckled shapes with about the right amount of ink and no clean strokes. Run 2 is much closer. The 0 column is a ring in every row, the 1 column is a clean stroke, and the 7 and 3 columns are mostly recognisable. The 2, 4, 5, 8 and 9 columns are still ragged scribbles with broken or doubled strokes. In run 3 every column is the requested digit and readable at a glance. The 0, 1, 3, 5, 6 and 7 columns are clean in nearly every row, the 2 and 4 columns have a few broken or doubled strokes, and the 8 and 9 columns are the weakest, with some blobby 8s and some 9s with an extra stroke. Edges are slightly soft from the pooling.

**Answer.** The gate passes at the second fallback. In run 3, 0.971 of 1000 samples read as the requested digit against the 0.80 rule, and the classifier met its floor. The full-size model did not pass: 0.262 with the default model in 2500 steps and 0.659 with the smaller model in 6000. Going from run 2 to run 3 changes the image size and, with it, the patch size from 4 to 2, which keeps 49 patches per image. Nothing else changes, so the move from 0.659 to 0.971 belongs to the half-size images as a whole and I cannot split it between the two. Going from run 1 to run 2 changes the model size and the step count together, so I cannot say how much of that gain each one brought.

**Compute budget from these numbers.** Run 3 trained at 0.70 seconds per step and drew 1000 samples with 50 DDIM steps in 370 seconds. A 6000-step run of this model therefore takes about 70 minutes of training and 6 minutes of sampling with one job on this laptop. The default model at 28 by 28 ran at 1.3 to 1.6 seconds per step when the laptop was calm, and at 1.95 on average in run 1, which shared the laptop with another program. The concurrency measurement above used the default model, so I do not know how many jobs of the smaller model on 14 by 14 images fit on the 4 cores before they slow each other down. That needs measuring before the later studies are scheduled.

**Why run 1 failed.** I tried to find out with the 2500-step model. Predicting the clean image in one step from a real digit with noise added, the classifier reads it correctly 97% to 99% of the time up to timestep 200, 70% at timestep 400 and 23% at timestep 600. So the model is good where the digit is still visible and weak at the middle noise levels where its identity gets decided. Sampling 100 images with 25 and with 50 sampler steps gave 0.29 and 0.30, so more sampler steps do not help. My best reading is that 2500 steps is too little training for the large-scale structure, which fits the score rising from 0.26 to 0.66 with 2.4 times the steps. I did not confirm it. The check at 100 and 250 sampler steps, with guidance 4, and from the middle of the path was stopped by the system for low memory and I did not rerun it.

**Limits.**
- One seed per run and 1000 samples per score. The standard error from the sample count alone is about 0.5 points at 0.971 and 1.5 points at 0.659. It does not cover the seed, which I did not vary.
- The pass is at half resolution. The classifier reads 14 by 14 digits that were repeated back to 28 by 28, which look blurrier than real MNIST, and it scores 0.9833 on pooled real digits against 0.989 on full-size ones. The score says the classifier reads the samples as the requested digit, and nothing about how a person would rate them.
- Learning rate 2e-3 and EMA decay 0.999 were chosen with the default model in 2000 steps. I did not check them again on the smaller model or on 14 by 14 images here. The section on the small model below does.
- The step times are noisy. Run 1 shared the laptop with another program and ran between 1.56 and 3.5 seconds per step. The sweep's calm pace for the same model was 1.28 to 1.60. Run 2 ran between 0.83 and 1.09 seconds per step. The 0.70 for run 3 is one measurement.
- The grids show only the first 100 samples.
- The diagnosis of run 1 is incomplete, as described above.

---

## Pilot on the small model: learning rate, EMA decay and the gate

```
python -m experiments.pilot sweep --small --steps 6000 --lrs 1e-3 2e-3 4e-3 --emas 0.99 0.995 0.999 --parallel 1 --wait-minutes 30 --out-dir results/pilot_small
python -m experiments.pilot plot --out-dir results/pilot_small --out docs/figures/pilot_small_loss.png --title "Training loss in the small-model runs"
python -m experiments.pilot gate --small --run results/pilot_small/lr_0.004 --ema 0.999 --out-dir results/gate_small
```

The sweep took 4 hours 18 minutes with one run at a time, and scoring the winner took about 9 minutes. The raw numbers go to `results/pilot_small/` and `results/gate_small/`.

**Setup.** The first pilot chose learning rate 2e-3 and EMA decay 0.999 on the default model in 2000 steps. The studies in this phase train the small model (width 96, 4 blocks, 723,844 parameters) for 6000 steps on 14 by 14 digits, which are the 28 by 28 digits averaged over 2 by 2 blocks and rounded back to the 256 grey levels. So I checked both settings again on that model and that data. The recipe is the first pilot's: noise-prediction objective, linear schedule, 10% of labels dropped, batch size 64, a 100-step warm-up, cosine decay to zero and gradient clipping at 1.0. There is one run per learning rate, all with seed 0, so they see the same batches and the same noise. Each run keeps EMA shadows with decay 0.99, 0.995 and 0.999. The raw weights and each shadow are scored on the first 1024 test images, pooled and rounded the same way, with fixed noise, evenly spaced timesteps and the true labels.

The choice rule is the one from the first pilot, and I wrote it into the issue before the run. It looks at the shadows only and takes the lowest loss. Among settings within 2% of that loss it takes the lowest learning rate, and then the larger decay.

| Learning rate | Raw weights | EMA 0.99 | EMA 0.995 | EMA 0.999 |
|---|---|---|---|---|
| 1e-3 | 0.04678 | 0.04678 | 0.04679 | 0.04709 |
| 2e-3 | 0.04159 | 0.04160 | 0.04160 | 0.04172 |
| 4e-3 | 0.03946 | 0.03946 | 0.03947 | 0.03960 |

![Training loss against step for the three small-model runs on a log axis](docs/figures/pilot_small_loss.png)

**Answer.** The rule picks learning rate 4e-3 with EMA decay 0.999 (loss 0.03960). The learning rate decides it. The chosen setting is 15% below the best shadow at 1e-3 (0.04678) and 5% below the best shadow at 2e-3 (0.04160). In the figure the smoothed training curves start to separate around step 2000, and 4e-3 is lowest at the end. The figure shows the training loss, and the table shows the test loss of the weights at the end.

The decay decides nothing again. The three shadows differ by 0.3% to 0.7% inside each run, and the raw weights score the same as or slightly better than every shadow (at 4e-3 they match the 0.99 shadow, 0.03946). The rule took 0.999 only because all three shadows sit within 2% of the best one. With the warm-up formula `min(max, (1 + n) / (10 + n))` the 0.999 shadow has a decay of 0.9985 at step 6000 and never reaches its cap in these runs. I did not test why the shadows add nothing here. The rate decays to zero at the end, so the raw weights may already be steady.

**The gate on the winner.** I scored the 4e-3 run with the same rule as before. It draws 1000 samples, 100 for each digit, with the EMA 0.999 weights, DDIM with 50 steps, no added noise and guidance scale 2, and the classifier trained on pooled digits reads them. The samples and the real test digits are each repeated 2 by 2 back to 28 by 28 before it sees them. The classifier scores 0.9847 on real digits that went through the same steps, against the floor of 0.98. The gate passes when at least 0.80 of the samples read as the requested digit.

0.990 of the 1000 samples read as the requested digit. By digit:

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.96 | 1.00 | 1.00 | 0.99 | 0.97 |

![The first 100 samples of the 4e-3 run, ten rows by ten columns, each column one requested digit from 0 to 9 and each row one sample of every digit](docs/figures/pilot_small_samples.png)

The first 100 of the 1000 samples, laid out as in the first gate. Every column reads as its digit. The strokes are blocky, as expected at 14 by 14. The 0, 1 and 3 columns are clean. Several samples in the 4, 8 and 9 columns have thin or broken strokes, such as a gap in the loop of a 9 or a split ring on an 8. The 7 in the fourth row is a faint thin stroke that looks closer to a 1 to me, and the 7 column still scored 1.00. The scores use all 1000 samples.

The earlier gate run on the same model and image size (run 3, learning rate 2e-3, data pooled without rounding) scored 0.971. The two runs also differ in the classifier and in the rounding, so the rise to 0.990 cannot be put down to the learning rate alone.

**Limits.**
- Each learning rate has one run with one seed. I did not measure how much the loss moves between seeds, so the 5% gap between 2e-3 and 4e-3 may not hold with another seed. The 15% gap to 1e-3 is more likely to.
- 4e-3 is the top of the grid again, and the loss still fell as the rate went up. The gain from each doubling shrank from 15% to 5%, but I did not try a higher rate and I did not extend the grid.
- The rate and decay were chosen on the noise-prediction objective with the linear schedule only. The cosine schedule and the flow arm of study 3 inherit them, so a gap between arms may partly be a learning-rate effect. The flow arm may prefer another rate.
- The score is one fixed noise draw on 1024 test images, and I did not measure how much it moves with another draw.
- One seed and 1000 samples for the gate. The standard error from the sample count alone is about 0.3 points at 0.990. It does not cover the seed. The grid shows only the first 100 samples.
- The classifier reads blurry 14 by 14 digits repeated 2 by 2. Its 0.9847 on real digits is 0.47 points above the 0.98 floor.
- The sweep ran at 0.75 to 0.92 seconds per step with other programs open and 1.7 to 3.0 GB of free memory. Each run peaked at 699 MB over all 6000 steps, the same as the 300-step probe, so the 750 MB job size used to start jobs holds.
- My job launcher stopped the first attempt at the gate when free memory on the laptop ran low, about 3 minutes in and with 2693 MB free when it started. That says nothing about the job's own memory use, which peaked at 531 MB in the finished run. Nothing was written. I ran the same command again 50 minutes later and it finished, with 1329 MB free when it started.

---

## 2. Is FID-M with the small classifier a usable yardstick?

```
python -m experiments.mnist_classifier --small
python -m experiments.study2_metric --out results/study2.json
python -m experiments.study2_metric --out results/study2.json --plot docs/figures/study2_metric.png
```

The scoring run took 366 seconds and peaked at 632 MB. It does no training and no sampling. It ran on commit `3dd7390`, before the figure code was added. The raw numbers are in `results/study2.json`.

**Setup.** FID-M is the Fréchet distance between Gaussians fitted to the 128 hidden features that `classifier_small` computes for two sets of digits. That classifier is the one trained on pooled 14 by 14 digits, and it reads them repeated 2 by 2 back to 28 by 28. The reference is fixed: 3000 test digits, 300 of each class. The scored images are class-matched random draws of 3000 training digits, 300 of each class, one draw for each seed from 0 to 4. Each draw is scored clean and under three kinds of damage at growing strength:

- blur: a box average of radius 1 to 4 pixels, edge pixels repeated
- noise: Gaussian with sigma 0.05 to 0.8 on the [-1, 1] scale, clipped back to [-1, 1]
- mask: a fraction 0.05 to 0.6 of the pixels in each image set to -1, an exact count per image

Level 0 of every kind is the clean draw, so its score is the real-versus-real floor of that draw. The damage of a draw uses the draw's seed. Within a draw the noise is the same noise scaled up at each level, and the pixels masked at a lower level are also masked at the higher ones. Test digits are never scored because the reference is made of test digits. The floor is also scored for draws of 500 and 1000 digits on the same five seeds.

I fixed four rules in the issue before the run, and `decide` applies them to the numbers:

- (a) for each kind, the mean FID-M over the five draws rises at every level
- (b) the mean floor at 3000 digits is below half of the mean FID-M at the first damaged level of every kind
- (c) the spread of the five floors at 3000 digits (largest minus smallest) is below half of the gap between the mean at level 0 and the mean at the first damaged level, for every kind
- (d) `classifier_small` scores at least 0.98 on the 10000 real test digits

If one fails, the metric is not usable at this setting and Study 3 leads with class accuracy.

Mean FID-M over the five draws, by level:

| Level | Blur radius | Blur | Noise sigma | Noise | Mask fraction | Mask |
|---|---|---|---|---|---|---|
| 0 | 0 | 7.6 | 0 | 7.6 | 0 | 7.6 |
| 1 | 1 | 1178.5 | 0.05 | 8.1 | 0.05 | 16.8 |
| 2 | 2 | 2476.5 | 0.1 | 10.2 | 0.1 | 40.9 |
| 3 | 3 | 3000.1 | 0.2 | 23.9 | 0.2 | 121.8 |
| 4 | 4 | 3199.0 | 0.4 | 123.6 | 0.4 | 411.4 |
| 5 | | | 0.8 | 461.6 | 0.6 | 891.9 |

The real-versus-real floor by draw size:

| Digits per draw | Mean floor | Range over five draws | Spread |
|---|---|---|---|
| 500 | 21.5 | 16.9 to 24.1 | 7.1 |
| 1000 | 13.1 | 11.1 to 15.1 | 4.0 |
| 3000 | 7.6 | 6.8 to 8.3 | 1.5 |

![FID-M of real digits against the level of blur, noise and masking, three panels on a shared log axis, with the real-versus-real floor as a dashed line and a grey band](docs/figures/study2_metric.png)

**Answer.** Rules (a) and (d) hold and (b) and (c) fail. By the rule I set in advance FID-M is not usable at this setting, so Study 3 leads with class accuracy.

| Rule | Blur | Noise | Mask |
|---|---|---|---|
| (a) mean rises at every level | yes | yes | yes |
| (a) single draws that rise at every level | 5 of 5 | 5 of 5 | 5 of 5 |
| (b) floor 7.63 against half the first-level mean | below 589.3 | above 4.04 | below 8.40 |
| (c) spread 1.50 against half the first-level gap | below 585.4 | above 0.22 | below 4.59 |

(d) holds with an accuracy of 0.9847.

Both failures come from one kind of damage at one level, noise with sigma 0.05. It lifts the mean score from 7.63 to 8.07. In each of the five draws the score does go up, by 0.22 to 0.66, but that is less than the 1.5 by which clean draws differ from one another, so a single score cannot be read at that level. Blur and masking pass both rules at their first level. A blur of radius 1 lifts the score to 1178.5, and masking 5% of the pixels lifts it to 16.8, where the floor sits below half of that by 0.8. After I saw the numbers I checked one more thing, which does not change the verdict: for noise, rules (b) and (c) would both hold from sigma 0.2 (mean 23.9).

Rule (a) holds everywhere, though its evidence is weaker than it looks because the damage within a draw is nested (see the limits).

The floor falls as the draw grows, from 21.5 at 500 digits to 13.1 at 1000 and 7.6 at 3000, and its spread falls from 7.1 to 4.0 to 1.5. Scores made with different sample counts cannot be compared with each other. A study that scores fewer than 3000 samples has a coarser resolution than the 1.5 found here.

**Limits.**
- One classifier, one dataset, 14 by 14 digits and five draws. The spread of five floors is itself a rough number, and a sixth draw could widen it.
- The damage is artificial and is not the kind of error a diffusion model makes. The result says how FID-M handles blur, noise and masks, and nothing about how it handles a model's wrong strokes.
- The scored digits are training images of `classifier_small`, while the reference is made of test digits it has not seen. The floor therefore holds a gap between seen and unseen digits that I did not measure, and the generated samples of Study 3 will not have it, so the 7.6 may not carry over to them.
- A draw keeps its noise and masks across levels, so each curve is smoother and rises more steadily than corruptions drawn fresh at every level would. The 5 of 5 draws that rise at every level in rule (a) is partly built in by this.
- Blur of radius 1 already scores 1178.5. I did not look into why a 3 by 3 average moves the features that far. The three kinds use different units, so their scores cannot be compared level for level.
- The numbers come from one run of the five seeds.
