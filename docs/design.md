# diffusion-from-scratch: design

Status: approved 2026-12-24. This is the design as approved. It says what will be built and measured, and it holds no results.

## 1. Intent

Build a diffusion model from scratch on a CPU laptop: the diffusion maths, the samplers and a transformer denoiser, written in NumPy on the autograd engine from gpt-from-scratch, checked against PyTorch, measured in a small set of studies and shown in a browser demo.

It is the third project in this portfolio and the second one built on the engine, in a new domain (images instead of text). The repo is written for a reader who opens it cold and wants to check four things: that the papers were read and implemented, that the numerics were verified against a reference, that the comparisons are fair, and that results which differ from the published ones are reported as they came out.

The scale is MNIST-size images. Every claim is about the method at that scale. Nothing here claims to match a published number.

## 2. Evidence this design rests on

### 2.1 Speed probe on this laptop (measured 2026-12-24)

Machine: a 4-core, 8-thread laptop CPU, 14.3 GB of RAM of which 1.9 GB was free, no GPU. `OPENBLAS_NUM_THREADS=4`. Each number is the minimum of 6 repeats. A first run of the same probe read 2.4 s per step and was noisy, so treat every number as plus or minus 30 percent, the variation gpt-from-scratch saw.

The probe times a stack of scratchgpt's existing causal `Block` on 49 tokens (a 28 by 28 image in 4 by 4 patches). It does not time the new DiT block, so adaLN, noise sampling and the EMA will add cost.

| Probe | Setup | Result |
|---|---|---|
| Training step | batch 64, d=128, 6 layers, 1.19M parameters | 1049 ms, about 3.4k steps an hour |
| Training step | batch 64, d=96, 4 layers, 0.45M | 521 ms, about 6.9k steps an hour |
| Training step | batch 64, d=64, 4 layers, 0.20M | 348 ms, about 10.3k steps an hour |
| Training step | batch 32, d=128, 6 layers | 497 ms |
| Forward only | batch 64, d=128, 6 layers | 416 ms, 6.5 ms per image per network call |
| Forward only | batch 256, d=96, 4 layers | 803 ms, 3.1 ms per image per network call |

Sampling cost is images times network calls times 6.5 ms for the d=128 model. 1000 images at 50 steps take 5 minutes, 10,000 images at 50 steps take 54 minutes, and 1000 images at 1000 steps take 1.8 hours. Classifier-free guidance doubles the calls per step.

A separate rough probe of a plain NumPy im2col convolution stack (13 layers, widths 16, 32 and 64, 28 by 28, batch 32, no autograd, no normalisation) took 285 ms per forward and backward. It is not comparable with the transformer numbers. It only says a conv U-Net is feasible at this size.

Nothing has been measured yet about running several jobs at once on 4 physical cores. The pilot measures it (section 5.4).

### 2.2 What the engine has and lacks (read from the source)

Has: reverse-mode `Tensor` with broadcasting, matmul, softmax, reshape, transpose and indexing; `Linear`, `LayerNorm`, `MLP`, `SwiGLU`; `AdamW`, `Muon`, `cosine_lr`, `clip_grad_norm`; `state_dict`; int8 quantisation; a gradient-check harness against torch and finite differences (`tests/gradcheck.py`); a browser inference engine with a Node parity test (`web/model.js`, `web/parity.mjs`). The release tags v0.1.0 to v0.4.0 and v1.0.0 exist.

Lacks: bidirectional attention (`CausalSelfAttention` masks future positions); convolution, pooling, upsampling and group norm; timestep embeddings; a layer norm without scale and shift (`F.layer_norm` takes both as tensors); a class embedding with a null label; EMA of weights; patchify.

### 2.3 Facts taken from the papers

Each item was checked against the text of the paper on 2026-12-24, not recalled.

- DDPM (Ho, Jain, Abbeel, NeurIPS 2020): T=1000, linear beta from 1e-4 to 0.02, data scaled to [-1, 1], noise prediction with the simple loss, fixed variance equal to beta or beta-tilde gave similar samples, EMA decay 0.9999, Adam at 2e-4 with batch 128 on CIFAR-10, a discrete decoder for the last step so the bound is a codelength.
- Improved DDPM (Nichol, Dhariwal, arXiv 2102.09672): cosine schedule with alpha-bar = f(t)/f(0), f(t) = cos^2((t/T + s)/(1 + s) times pi/2), s = 0.008, beta clipped at 0.999. The end of the linear schedule is too noisy at 32 by 32 and 64 by 64. Models with fixed variance and the simple loss lose quality when sampled with fewer steps. On CIFAR-10 at T=4000 and 500K iterations, cosine gave NLL 3.26 against 3.37 for linear with the simple loss, with FID 3.05 against 2.90.
- DDIM (Song, Meng, Ermon, ICLR 2021): the same trained model, a different update with a parameter eta and a sub-sequence of timesteps. On CIFAR-10, FID at 10 steps was 13.36 for eta 0 and 41.07 for eta 1, at 100 steps 4.16 and 5.78, at 1000 steps 4.04 and 4.73. Eta 0 is deterministic.
- Classifier-free guidance (Ho, Salimans, 2022; short version at the NeurIPS 2021 workshop on deep generative models): train with the label dropped with probability p_uncond, then use (1 + w) times the conditional noise estimate minus w times the unconditional one. A p_uncond of 0.1 or 0.2 worked about equally and 0.5 was worse. Small w gave the best FID and large w the best Inception Score, so there is a trade-off. Each step costs two network calls.
- DiT (Peebles, Xie, arXiv 2212.09748): patchify, fixed sine-cosine position embeddings, timestep through a 256-wide frequency embedding and a two-layer SiLU MLP, scale, shift and gate regressed from the sum of timestep and class embeddings (6 times the hidden size for adaLN-Zero), zero-initialised so each block starts as the identity. At 400K steps with XL/2, FID-50K was 19.47 for adaLN-Zero against 25.21 for adaLN, 26.14 for cross-attention and 35.24 for in-context conditioning. AdamW at 1e-4 with no decay, batch 256, EMA 0.9999. A smaller model sampled with more steps did not catch up with a larger one (their Figure 10).
- Flow Matching (Lipman et al., arXiv 2210.02747): the optimal-transport path x_t = (1 - (1 - sigma_min) t) x0 + t x1 with target x1 - (1 - sigma_min) x0, where t=0 is noise and t=1 is data. On CIFAR-10 and ImageNet 32 the paper reports FID 6.35 and 5.02 for FM-OT against 7.48 and 6.99 for DDPM, with fewer function evaluations (142 and 122 against 274 and 262).
- Rectified Flow (Liu, Gong, Liu, arXiv 2209.03003): the same regression with the linear path x_t = t x1 + (1 - t) x0, target x1 - x0, t uniform, sampled with Euler steps. This is the sigma_min = 0 case of the flow-matching target above, and it is the form this repo trains.
- FID (Heusel et al., NeurIPS 2017): Fréchet distance between Gaussians fitted to features. Ours uses a different feature network, so our values are not comparable with published FIDs.

The venues of Improved DDPM, DiT, Flow Matching and Rectified Flow are not stated in the arXiv text read, so the README table gets them only after they are confirmed from the proceedings pages. EDM and the score-SDE paper are not used here and are left out.

## 3. Goals, non-goals, anti-goals

Goals
- A NumPy-only library (`src/`) for diffusion on the scratchgpt engine: schedules, the forward process, noise and flow objectives, ancestral, DDIM and flow samplers, classifier-free guidance, EMA, and a DiT denoiser.
- Every new op and module checked against PyTorch and finite differences, and one full training run checked against a PyTorch reference model.
- A short list of measured studies, each with its question, setup, answer and limits, regenerable with one command.
- A browser demo that runs the model in JavaScript and shows the image forming step by step.
- The same release discipline as the other repos: an issue per pull request, tests first, CI, milestones, tagged releases.

Non-goals
- Matching published FID or likelihood numbers.
- ImageNet, CIFAR-10, latent diffusion, text conditioning, or any GPU work.
- Training in the browser.
- New dependencies in `src/` beyond NumPy, matplotlib and the pinned scratchgpt.

Anti-goals (a failure even if everything runs)
- A comparison that looks good because the metric is weak. The metric is calibrated before it is used (study 2).
- Cherry-picked sample grids. Figures use fixed seeds chosen before the run.
- A study whose question or decision rule was written after seeing the numbers.
- Copying a reference implementation without understanding it. Every formula is tested against a closed form or a brute-force check.
- PyTorch inside `src/`.

## 4. Approaches considered

1. Hybrid on the owned engine. The main denoiser is a transformer in the DiT style, built from the engine's tested layers with a few additions. A small conv U-Net follows later as a measured comparison, using a convolution op added to the engine. PyTorch stays test-only. Trade-off: the probe numbers must hold up, so a pilot run gates the plan and the images may have to shrink. Decision: this approach.
2. Conv U-Net on the owned engine from the start. The classic DDPM and the most from-scratch, but convolution in NumPy is slow and every conv op needs its own gradient work before any result exists, so results arrive late and the runs would be small.
3. PyTorch on CPU for the networks. Fast, and it allows bigger studies, but PyTorch diffusion code is everywhere and the point of this project is the engine written from scratch.

How the new repo uses the engine.
- (a) Depend on scratchgpt pinned to the v1.0.0 tag through git, and add the missing pieces in the new package. The finished repo stays untouched. Decision: this option.
- (b) Release scratchgpt v1.1 with a `causal` flag and the new layers. Cleaner imports, but it reopens a finished repo and ties two release cycles together.

The new package uses `Tensor._make`, a private helper, to write custom backward passes (needed later for convolution). The v1.0.0 pin makes that safe, and it is listed as a risk.

## 5. Architecture

### 5.1 Names and layout

Repo `kr1xh/diffusion-from-scratch` (public, MIT), package `scratchdiff`, same layout as gpt-from-scratch:

```
src/scratchdiff/   schedule.py process.py losses.py nn.py samplers.py guidance.py
                   ema.py data.py train.py evaluate.py export.py   (conv.py unet.py later)
experiments/       torch reference model, metric classifier, one module per study
tests/             one test module per source module, plus gradcheck helpers
scripts/           check_commits.py check_docs.py check_data_guard.py
web/               browser demo (model.js, app.js, parity.mjs, tests)
docs/              design.md, figures/
README.md REPORT.md
```

PyTorch appears in `tests/` and `experiments/` only. Figures live in `docs/figures/`. Raw results go in a gitignored `results/`. Only `web/weights/*` up to 8 MB may be committed as binary.

### 5.2 Model

A DiT-style network. Defaults, to be settled by the pilot: 28 by 28 input, patch 4 (49 tokens), width 128, 6 layers, 4 heads, MLP ratio 4 with GELU.

- Patchify and unpatchify built from reshape and transpose. Fixed 2D sine-cosine position embeddings.
- Timestep embedding: a sinusoidal frequency embedding followed by a two-layer SiLU MLP. Class embedding with an eleventh entry as the null label, for guidance. The two are summed into one conditioning vector.
- Each block uses adaLN-Zero: the conditioning vector goes through SiLU and one linear layer to six vectors (shift, scale and gate for attention and for the MLP). Modulation and the final layer start at zero, so every block begins as the identity.
- Bidirectional multi-head attention. The new module reuses the engine's tensor ops.
- Layer norm without scale and shift: the builder chooses between passing fixed ones and zeros to `F.layer_norm` and a small separate function. A parity test against torch decides.
- Output: per-patch predictions reshaped to an image. Noise (epsilon) for the DDPM family, velocity for flow matching. No learned variance in the core.

The adaLN linear layers add about half again to the parameter count (6 d^2 per block) but little compute, because they run on one vector per image, not per token. The pilot reports the real parameter count and step time.

### 5.3 Diffusion core

- Schedules: linear (1e-4 to 0.02, T=1000) and cosine (s=0.008, beta clipped at 0.999). Precomputed alpha-bar, posterior mean and variance.
- Forward process `q_sample`, data scaled to [-1, 1].
- Objectives: epsilon prediction with the simple loss; flow matching on the linear path, t=0 noise and t=1 data, target x1 - x0.
- Samplers: ancestral DDPM, DDIM with eta in [0, 1] on a linear or quadratic sub-sequence of timesteps, predicted-x0 clipping as a flag (on by default), and Euler and midpoint integrators for the flow model. A midpoint step costs two network calls, and comparisons are made at equal network calls.
- Guidance: scale s = 1 + w, estimate = uncond + s (cond - uncond), conditional and unconditional passes batched into one call. Training drops the label with probability p_uncond.
- EMA with warm-up, decay = min(d_max, (1 + n)/(10 + n)). The papers use 0.9999 for runs of hundreds of thousands of steps. Runs here are about 10 thousand steps, so d_max is tuned in the pilot (start at 0.999).

### 5.4 Training

AdamW from scratchgpt, batch 64, warm-up then cosine decay, gradient clipping at 1.0. The learning rate is chosen in the pilot from a short grid (start with 5e-4, 1e-3 and 2e-3). Batches and noise come from random streams of their own, so the batch order does not depend on the model. Runs write a checkpoint with the random-number state every 200 steps and resume from it, because low-memory kills and laptop sleep have interrupted long runs before. A finished run is skipped when its command is rerun.

The pilot also measures how much throughput is gained by running 1, 2 and 3 training jobs side by side, since the 4 physical cores and the free RAM may not allow three at full speed. The job count for the later studies comes from that measurement.

Data: MNIST, downloaded by a script that checks a pinned SHA-256 after the first verified download (the digest comes from the download, not from memory). Data is never committed.

### 5.5 Evaluation

All metrics are computed on 28 by 28 images in [-1, 1] and are comparable only inside this repo.

1. FID-M: Fréchet distance between Gaussians fitted to the 128-wide penultimate features of a small CNN classifier trained once on MNIST (PyTorch, `experiments/` only, fixed seed, accuracy reported: 0.989 on the 28 by 28 digits, 0.985 on the pooled 14 by 14 ones). The Fréchet maths is in `src/` in NumPy with a symmetric square root, tested against closed forms and an independent eigenvalue route.
2. Class accuracy: the classifier's accuracy on samples generated for a given label. It measures how well the conditioning works.
3. Bits per dimension: a Monte Carlo estimate of the variational bound with the DDPM discrete decoder, on the DDPM-family models only, using 20 random timesteps on each of 2000 held-out images. It needs no outside network. Flow models have no bound here and report not applicable.
4. Nearest-neighbour distance to the training set, compared with the same distance for held-out test images. It shows whether samples are copies.
5. Within-class diversity (study 5): the mean pairwise Euclidean distance between classifier features of samples of one class, averaged over classes, next to the same number for real test digits of that class.

The default sample count is N = 3000 per scored point. The floor for FID-M (real train against real test at the same N) is reported next to every table, since the metric has a bias that depends on N.

### 5.6 Browser demo

One page. The visitor picks a digit or any, a sampler (DDIM or flow), the number of steps (5 to 30) and the guidance scale (1 to 4), and watches the predicted clean image sharpen at every step, the idea behind the progressive-generation figure in the DDPM paper. The model runs in JavaScript inside a Web Worker. Weights are stored as int8 (the quantisation result in gpt-from-scratch REPORT section 4) and must stay under 2.5 MB. A Node script and a pytest compare the JavaScript output with NumPy for identical inputs, as `web/parity.mjs` does today. The goal is under 10 seconds per image on a mid-range laptop. The estimate behind it is about 120 MFLOP per forward pass at 49 tokens, 20 steps with guidance being 40 passes, so about 5 GFLOP in total; the builder measures it before committing to the number. Deployment is GitHub Pages, as in the other repos.

An optional second demo model on Fashion-MNIST is decided at the start of that phase if time allows. It is not part of the core.

## 6. Studies

Each study gets a written question, hypothesis and decision rule in its issue before the run. Results go in `REPORT.md` with the setup, the answer and the limits, in the style of gpt-from-scratch. With two seeds, a gap smaller than the gap between seeds counts as a tie.

1. Does training on this engine follow PyTorch? A PyTorch reference DiT with identical weights, batches and noise, trained for a few hundred steps in float32 and float64. Report the loss gap over time and the time ratio. Expected: a loss gap at float32 rounding level, near 1e-15 in float64, and a step time within 2 to 4 times of PyTorch's (gpt-from-scratch measured 1.9 times).
2. Is FID-M a usable metric? Real train against real test at several N, and real images under increasing blur, noise and masking. A usable metric ranks the corruption levels in order, and its floor sits well below its values on bad samples. Also reports the classifier accuracy.
3. Which schedule and objective train best at equal compute? Linear against cosine with noise prediction, and flow matching, two seeds each. Every arm is trained with the label dropped at p_uncond 0.1 and scored at guidance scale 1 (conditional pass only), at the same 50 network calls with the same noise seeds: DDIM with eta 0 for the noise-prediction arms and Euler for the flow arm. A difference counts only if it is larger than the gap between the two seeds of either arm. Bits per dimension is added for the two noise-prediction arms. Study 4 repeats the comparison at 10, 20 and 100 calls so the result is not tied to one sampler setting. Tests the improved-DDPM and flow-matching claims at small scale.
4. Which sampler wins at few steps? DDIM with eta 0, 0.5 and 1 (the last is ancestral sampling on the sub-sequence) on the best noise-prediction model, and Euler and midpoint on the flow model, at 10, 20, 50 and 100 network calls. Tests whether DDIM's advantage at few steps appears at this scale.
5. What does classifier-free guidance trade? Guidance scales 1, 1.5, 2, 3 and 4 at two values of p_uncond (0.1 and 0.2). Reports FID-M, class accuracy and within-class diversity, drawing the trade-off curve the guidance paper draws.
6. Does more sampling make up for a smaller model? Two model sizes, sampled at 10, 20, 50, 100 and 250 steps, FID-M against sampling compute. Tests the DiT paper's Figure 10 claim at small scale.
7. Stretch, only after the browser demo ships and only after a separate decision: a conv U-Net against the DiT at equal training time. Needs the convolution, group norm, pooling and upsampling ops, each checked against torch.

## 7. Phases and releases

Each phase ends with a release and a pause for sign-off before the next phase starts. Inside a phase the work runs without waiting.

| Phase | Outcome | Release |
|---|---|---|
| 0 | Repo created from the standard scaffold: MIT, CI (lint, commit and docs checks, Python 3.11 and 3.12, CodeQL, dependency review, Dependabot), guards, labels, milestones, board, branch protection, secret scanning, this design copied in | none |
| 1 | Engine additions with torch parity: patchify, time and class embeddings, bidirectional attention, adaLN-Zero block, DiT, EMA, speed benchmark script | v0.1.0 |
| 2 | Diffusion core: schedules, forward process, losses, samplers, guidance, data loader with hash, training loop, oracle-denoiser tests | v0.2.0 |
| 3 | PyTorch reference model and study 1; the MNIST classifier and the class-accuracy metric; the pilot (learning-rate and EMA sweep, concurrency measurement, first sample grid) and its gate | v0.3.0 |
| 4 | FID-M, bits per dimension and the nearest-neighbour check; studies 2 to 4, and 5 and 6 if chosen; figures; REPORT | v0.4.0 |
| 5 | Browser demo with parity tests, Pages deploy | v0.5.0 |
| 6 | Stretch: convolution ops and U-Net, study 7 | v0.6.0 |
| 7 | Final audit, README with architecture figure and papers table, REPORT summary, release | v1.0.0 |

The pilot gate, written before the first pilot run: after at most one hour of training on the best settings of the learning-rate sweep, with EMA weights, at least 80 percent of 1000 class-conditional samples (DDIM eta 0, 50 steps, guidance scale 2) must be classified as the requested digit by a classifier that scores at least 98 percent on real test digits. The 80 percent figure is a planning value. If the first sweep shows it is far off, it is changed once, with a written note, before the gate run. If the gate fails the plan shrinks the model once (width 96, 4 layers) and reruns, then switches to 14 by 14 images with patch 2 and reruns. If it still fails the plan stops and is redone.

Studies 5 and 6 are extensions. The decision to include them is taken before Phase 4 starts, from the pilot's timings.

## 8. Compute budget

Planning values from the probe: 6.5 ms per image per network call for the d=128 model (about 2.5 ms for the small d=64 model), about 1.2 s per training step with the extra DiT costs, 8000 steps per model, so about 2.7 hours per model. N = 3000 images per scored point. The pilot replaces every one of these with a measurement.

| Item | Training | Sampling and scoring | Total |
|---|---|---|---|
| Pilot (three 40-minute learning-rate runs, one 1-hour gate run, 1000 samples with guidance) | 3.0 h | 0.2 h | 3.2 h |
| Study 1 (parity) | 0.5 h | none | 0.5 h |
| Study 2 (metric) | classifier 0.1 h | 0.1 h | 0.2 h |
| Study 3 (3 arms, 2 seeds) | 16 h | 1.9 h (6 models at 50 calls, plus bits per dimension for 4 models) | 17.9 h |
| Study 4 (samplers) | reuses study 3 models | 4.9 h (DDIM at 3 values of eta, Euler and midpoint, 180 calls each per image) | 4.9 h |
| Study 5 (guidance) | 2.7 h for the p_uncond 0.2 model | 5.4 h (5 scales, 2 models, 2 passes per step, 50 steps) | 8.1 h |
| Study 6 (compute against size) | 1.2 h for the small model | 3.2 h (5 step counts on 2 models) | 4.4 h |
| Study 7 (stretch) | about 6 h | about 1 h | about 7 h |

Lean core (pilot, studies 1 to 4): about 27 CPU hours. With studies 5 and 6: about 39 CPU hours. With the stretch: about 46 CPU hours. These are CPU hours of one job running alone. The wall-clock time depends on how much running jobs side by side gains on this machine, which the pilot measures. If it gains nothing, wall-clock equals CPU hours (27 h lean, 39 h full). If it doubles throughput, about 14 h lean and 20 h full. Jobs run as hidden scheduled tasks and only while the laptop is awake.

## 9. Engineering rules

- Test first. The tests that carry the maths: alpha-bar from the closed form; posterior mean and variance against a brute-force Gaussian conditioning; DDIM with eta 0 and an oracle noise estimate recovers the clean image exactly on any sub-sequence; DDIM with eta 1 has the DDPM posterior variance; Euler with the oracle velocity is exact in one step; guidance at scale 1 equals the conditional estimate and with the null label equals the unconditional one; patchify then unpatchify is the identity (Hypothesis); the sinusoidal embedding against torch; a DiT block at initialisation is the identity; attention, the block and the full DiT against a torch reference in float64 within 1e-10, with finite-difference gradients as in `gradcheck.py`.
- Mutation testing on `schedule.py`, `process.py` and `samplers.py`, where sign slips hide.
- `scripts/check_commits.py` runs before every push. Files are added by path, never with a blanket add.
- Pull requests: `Closes #N` only in the final pull request of an issue, with What, Testing and Limits. Labels, milestone and assignee copied from the issue. Squash merge after green CI.
- Training and study runs resume from checkpoints, check free RAM before they start, and are not restarted after a kill without a decision.

## 10. Risks

| Risk | Effect | Handling |
|---|---|---|
| The real training step is slower than the probe | fewer steps per hour, worse samples | the pilot gate and its fallbacks |
| Several jobs at once do not scale on 4 cores or 1.9 GB of free RAM | wall-clock close to the full CPU-hour total | measured in the pilot; fewer parallel jobs; lean core |
| The metric is weak or biased | misleading comparisons | study 2 before any other study; floor reported with every table |
| Results contradict the papers | looks like a failure | reported as found, with limits; that is a finding |
| Short runs with a long-run EMA | EMA weights lag far behind | EMA warm-up and a tuned d_max |
| Low RAM or sleep kills a run | lost hours | resumable checkpoints; one job fewer when RAM is low |
| `Tensor._make` is private | breaks if scratchgpt changes | pinned to v1.0.0 |
| MNIST mirror or hash changes | download fails | digest pinned after the first verified download; mirror recorded in the README |
| JavaScript too slow | demo feels dead | measure early in Phase 5; cut steps or layers, or move the heavy loop to WebAssembly |
| Scope growth | project never ships | the core is studies 1 to 4 and the demo; studies 5 and 6 are decided before Phase 4; study 7 needs a separate decision |

## 11. Left to the builder

- Exact learning rate, warm-up length, EMA decay, width and patch size, set in the pilot.
- Sample counts per study and the number of seeds, set from the pilot timings. The default is two seeds for study 3 and one elsewhere.
- How to build the layer norm without scale and shift.
- The int8 layout of the demo weights and the exact JavaScript kernels.
- Figure styling and the page design.
- Whether the Fashion-MNIST demo model is built.

## 12. Papers for the README table

Only papers the repo rests on. The venues of Improved DDPM, DiT, Flow Matching and Rectified Flow are confirmed from the proceedings pages before the table is written; the others are as stated in the papers.

| Paper | arXiv | Used in |
|---|---|---|
| Ho, Jain, Abbeel, Denoising Diffusion Probabilistic Models, NeurIPS 2020 | 2006.11239 | `schedule.py`, `process.py`, `samplers.py`, `evaluate.py` (bits per dimension) |
| Nichol, Dhariwal, Improved Denoising Diffusion Probabilistic Models, ICML 2021 (to confirm) | 2102.09672 | cosine schedule in `schedule.py`, study 3 |
| Song, Meng, Ermon, Denoising Diffusion Implicit Models, ICLR 2021 | 2010.02502 | DDIM in `samplers.py`, study 4 |
| Ho, Salimans, Classifier-Free Diffusion Guidance, NeurIPS 2021 workshop and arXiv 2022 | 2207.12598 | `guidance.py`, study 5 |
| Peebles, Xie, Scalable Diffusion Models with Transformers | 2212.09748 | the denoiser in `nn.py`, study 6 |
| Lipman et al., Flow Matching for Generative Modeling | 2210.02747 | flow objective and samplers, studies 3 and 4 |
| Liu, Gong, Liu, Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow | 2209.03003 | the linear-path flow objective in `losses.py` |
| Heusel et al., GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium, NeurIPS 2017 | 1706.08500 | Fréchet distance in `evaluate.py` |

## 13. Amendment, 2026-12-26

The pilot gate passed only at the end of its fallback ladder. With the default model (width 128, 6 blocks, 28 by 28 images), 0.262 of the gate samples were read as the requested digit after 2500 steps. Width 96 with 4 blocks at 28 by 28 reached 0.659 after 6000 steps. Width 96 with 4 blocks on 2 by 2 average-pooled 14 by 14 images with patch 2 reached 0.971 after 6000 steps (REPORT.md, "Pilot gate"). Sections 5 to 8 and 11 above assume the default model on 28 by 28 images. Where they differ, this section applies.

### 13.1 Decisions

1. The later studies and the demo use the 96 wide, 4 block model on 14 by 14 images with patch 2 (49 tokens, 723,844 parameters). The first sweep's learning rate and EMA decay were chosen on the default model, so a new check on this model opens Phase 4.
2. FID-M, class accuracy and the nearest-neighbour check read each 14 by 14 image repeated 2 by 2 back to 28 by 28 through a second classifier of the same architecture, trained on digits prepared the same way. The classifier used by the pilot gate stays as it was, for the gate record.
3. Pooled digits are rounded to the nearest of the 256 grey levels before training. An average of four pixels falls between levels, and the bits per dimension estimate needs data that sits on the 256 levels. The gate model was trained on unrounded pooled data, so the new learning-rate check and every study use the rounded data.
4. Phase 4 starts with a concurrency measurement for this model and a learning-rate check at 1e-3, 2e-3 and 4e-3 for 6000 steps each, with the choice rule of the first sweep.
5. Study 3 trains 6000 steps per model with three seeds (nine models). The tie rule becomes: a difference counts only if the gap between the means exceeds the larger seed range (largest minus smallest of the three seeds) of the two arms.
6. The browser demo shows the 14 by 14 image as blocky pixels with a caption that says so.
7. Studies 5 and 6 are in the plan and run after the browser demo ships. The U-Net stretch (study 7) is not planned. It needs its own decision after v0.5.0.

### 13.2 Phases

| Phase | Outcome | Release |
|---|---|---|
| 4 | Fréchet distance, bits per dimension, nearest-neighbour check, the metric classifier for 14 by 14 images; studies 2 to 4; figures; REPORT | v0.4.0 |
| 5 | Browser demo with parity tests and Pages deploy | v0.5.0 |
| 6 | Studies 5 and 6 | v0.6.0 |
| 7 | Final audit, README with architecture figure and papers table, REPORT summary | v1.0.0 |

### 13.3 Compute budget

Measured in the pilot: 0.70 s per training step for this model (4178 s for 6000 steps), so 1.17 hours per 6000-step model, and 3.7 ms per image per network call at sampling (100,000 forward passes in 370 s). Everything below is an estimate from those two numbers and none of it has been run.

| Item | CPU hours |
|---|---|
| Concurrency measurement and the metric classifier | 0.2 |
| Learning-rate check (three runs) and scoring the winner | 3.6 |
| Study 2 | 0.1 |
| Study 3 (nine models 10.5, scoring 1.4, bits per dimension 0.2) | 12.1 |
| Study 4 (three values of eta, Euler and midpoint, at 10, 20, 50 and 100 calls) | 2.8 |
| Phase 4 | about 19 |
| Study 5 (one extra model, five scales on two models) | about 4.3 |
| Study 6 (one smaller model, five step counts on two models) | about 3.7 |
| Phases 4 and 6 | about 27 |

Free memory on this machine swings between 0.6 and 3.0 GB. One small-model job peaks at 699 MB and the command asks for 1250 MB free to start it, so one job runs at a time and the wall-clock estimate equals the CPU hours. Step times of 0.7 to 1.0 seconds put Phase 4 at about 19 to 24 hours of mostly overnight runs.

### 13.4 Study 4

Each model is the seed 0 model of its arm. A difference between two samplers at one call count counts only if it exceeds the study 3 seed range of that arm at 50 calls. DDIM on the noise-prediction model and Euler or midpoint on the flow model also differ in the model, and the report says so. No cell runs the 1000-step ancestral sampler. The claim that DDIM beats ancestral sampling at few steps is tested as DDIM with eta 0 against eta 1 on the same shortened sequence, at 10 and 20 calls.
