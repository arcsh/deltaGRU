# Most of the Time, Nothing Is Happening

*Delta networks for streaming TinyML — skipping GRU work when sensors hold still*

Open a phone’s accelerometer while you sit at a desk. Watch a microphone during the quiet between words. The waveforms look almost flat. Yet a typical recurrent keyword spotter or activity classifier still multiplies every weight by every activation, every frame, as if the world had reinvented itself ten times a second.

That mismatch is the hook for this project. Natural sensor streams are **temporally redundant**. If a TinyML model only recomputed when something actually changed, most of the matrix–vector work — and more importantly, most of the weight fetches — could vanish. That idea is not new: Neil, Lee, Delbruck, and Liu’s 2017 *Delta Networks* paper, and later DeltaRNN / EdgeDRNN accelerators from Gao and colleagues, turned it into a concrete RNN rewrite. Here we re-implement the trick for GRUs, measure how many operations disappear on streaming IMU and speech, compare against static pruning at matched average ops, and measure **actual CPU latency** on an Apple Silicon Mac — without pretending that Python reference code is an MCU energy model.

All numbers below come from `results/` in this repo. Analytic MACs, C microbenchmarks, and end-to-end PyTorch latency are kept strictly separate. No joules are claimed.

## Why streaming sensors waste work

At 50 Hz, a waist-worn IMU produces six channels of acceleration and angular rate. During sitting, standing, or lying, those channels barely move after a short transient. During walking they swing. A speech command recognizer sees the same pattern in log-mel space: long silence or low-level background noise, then a burst of structure when someone says “yes” or “stop.”

Standard dense GRUs ignore that structure. Every timestep they form

\[
r_t,\; u_t,\; n_t = \mathrm{gates}(W_x x_t + W_h h_{t-1} + b)
\]

fetching every column of \(W_x\) and \(W_h\). On edge silicon, those fetches dominate energy. If \(x_t \approx x_{t-1}\) and \(h_{t-1}\) is stable, most of that traffic is a no-op in disguise.

## Event-driven compute, without a new neuron model

Neuromorphic hardware has long sold the same intuition: spike when something changes. Delta networks are the deep-learning cousin that stays in ordinary floating-point land. Keep a memory \(\hat{x}\) of the last **propagated** input (and \(\hat{h}\) for the hidden state). Form

\[
\Delta x_t = x_t - \hat{x},\quad
\text{zero entries with }|\Delta| < \theta_x,
\]

and update \(\hat{x}\) only where you actually propagated. Then rewrite the matvec as an **accumulation**:

\[
M_t = M_{t-1} + W\,\Delta_t.
\]

Only columns of \(W\) that meet a nonzero \(\Delta\) need fetching — *if* your kernel skips them. Thresholds \(\theta_x\) and \(\theta_h\) trade approximation for sparsity. At \(\theta=0\) the algebra is exact (up to floating point): you still skip exact zeros, but random dense sequences look like a full GRU.

## The GRU subtlety

GRU candidate gates are not a plain affine transform. PyTorch’s form is

\[
n_t = \tanh\!\big(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn})\big).
\]

You cannot fold \(W_{hn}h\) into a single pre-activation memory and then multiply by the reset gate later without care. Following EdgeDRNN, we keep **separate** memories \(M_{xc}\) and \(M_{hc}\), accumulate \(\Delta x\) into the first and \(\Delta h\) into the second, then apply \(r_t \odot M_{hc}\) at the current timestep. With \(\theta_x=\theta_h=0\), our module matches `nn.GRU` to about \(2\times10^{-6}\) over a 1000-step random sequence (`results/phase0_sanity.json`).

## How much gets skipped — and when

We trained small dense GRU classifiers (hidden 64 / 128) on:

- **IMU:** HAPT raw 50 Hz streams, subject-split activity classification on sliding windows.
- **Audio:** Speech Commands v2, 12-way clip classification on causal log-mel frames; plus synthetic multi-clip streams for frame-level sparsity.

Dense test accuracies (H=64, seed 42): IMU **0.837**, audio clips **0.801**. Across three seeds: IMU 0.836±0.017, audio 0.817±0.013.

Then we froze those weights inside a DeltaGRU and swept \(\theta_x\times\theta_h\) on an \(8\times8\) log grid — on the **full** test set, not a 30-batch shortcut. (The shortcut was wrong: it picked an IMU operating point that quietly failed the ≤1% rule once you scored every window.)

Baseline for “≤1% drop”: θ=0 on the **same** examples (which matches the dense checkpoint). Best temporal sparsity under that rule:

- **IMU:** \(\Gamma\approx0.73\) ops skipped (keep ≈0.27) at \(\theta_x\approx0.32\), \(\theta_h\approx0.032\), accuracy 0.828 (0.95% below θ=0).
- **Audio:** \(\Gamma\approx0.88\) skipped (keep ≈0.12) at \(\theta_x=1\), \(\theta_h=0.1\), accuracy 0.799 (0.23% drop).

Those averages hide the story the headline plots tell (`figures/fig1a_headline_imu.png`, `fig1b_headline_audio.png`). Ops spike when the person walks or someone speaks; they collapse toward zero when the signal rests. Broken down by label at the IMU operating point:

- Sitting / standing / lying: \(\Gamma \approx 0.96\)–\(0.98\)
- Walking variants: \(\Gamma \approx 0.59\)–\(0.69\)

On a synthetic audio stream: silence \(\Gamma\approx0.996\); speech and background noise both near \(0.89\). Most of the time, nothing is happening — and the counter agrees.

Fine-tuning **with** the delta operator in the loop (straight-through gradients on the threshold mask, a few hundred Adam steps) helps. At the best≤1% thresholds, delta-aware fine-tune reached IMU **0.847** and audio **0.827** (seed 42), keeping \(\Gamma\) in the same ballpark. Three-seed means: IMU 0.837±0.011, audio 0.830±0.002.

## Temporal sparsity is not static sparsity

This is the conceptual punchline. **Static** magnitude pruning deletes weight entries forever. Every frame — quiet or busy — multiplies with the same thinned matrix. **Temporal** delta sparsity keeps the full weight matrix but skips columns when activations barely moved. Capacity shows up exactly when the signal needs it.

We pruned each dense GRU to the **same average keep-fraction** as the delta model’s measured `mac_ratio`, then fine-tuned for the same step budget.

At the aggressive matched points:

- IMU: prune keep 0.27 → accuracy **0.767** vs delta-FT **0.847**
- Audio: prune keep 0.12 → accuracy **0.490** vs delta-FT **0.827**

Same average compute budget; very different accuracy — especially on audio, where silence is free under deltas but pruning still taxes every mel frame. Near ~50% keep on IMU, prune and delta-FT land almost on top of each other (~0.85). Pruning is not useless; it is the wrong tool for the “skip most work while sensors nap” regime.

## What the Mac actually does (latency honesty)

Skipping a multiply only helps if you also skip the **load** — and if your software path can skip it. Our Python counters charge `3H` MACs per nonzero Δ column. That is an estimate of arithmetic opportunity, not board-level energy, and **not** what PyTorch executes: the reference DeltaGRU still runs dense `Δ @ Wᵀ` inside a Python timestep loop.

Measured end-to-end batch-1 CPU latency on this Mac (`results/latency_cpu.json`):

- IMU H=64: dense `nn.GRU` ≈ **0.64 ms** median; DeltaGRU at the best≤1% θ ≈ **5.0 ms** (p95 ≈5.1)
- Audio H=64: dense ≈ **0.49 ms**; DeltaGRU ≈ **3.9 ms**

Even at θ=0, the **Python** DeltaGRU is already ~4–5× slower than fused `nn.GRU` — pure implementation overhead (timestep loop, thresholding, dense matmul on masked Δ). Analytic Γ does not buy wall-clock on that path.

**v0.2 fixed the runtime** with a fused C kernel that multiplies **only active columns**. At best≤1% θ that was already ~**9× / 8.6×** vs `nn.GRU` (IMU/audio H=64).

**v0.3** profiled where that time still went: at high Γ, **sigmoid/tanh dominate (~70%+)**, not the sparse matvec. Exact-math fixes — Accelerate vForce gates, pack-once handle, compact `(idx,val)` — cut another ~**1.7–1.8×** without changing the DeltaGRU definition (`PROFILE.md`):

- IMU H=64: native sparse ≈ **0.038 ms** vs `nn.GRU` ≈ **0.63 ms** (**~16.5×**); **~1.8×** vs v0.2
- Audio H=64: ≈ **0.033 ms** vs ≈ **0.49 ms** (**~14.8×**); **~1.7×** vs v0.2

Cheap gate approximations looked tempting and **failed** task accuracy (audio collapsed). At H=128 near θ=0, dense/`MODE_AUTO` can still beat forced sparse. Still not joules; still not an MCU. But *can deltaGRU beat a conventional GRU on this Mac?* — **yes**, at the sparsity the research already selected, and faster than the first native cut.

## Caveats (read these)

1. **Ops ≠ joules ≠ milliseconds.** Three different rulers; we refuse to collapse them.
2. **Audio streams are synthetic concatenations** of clips, silence, and `_background_noise_` — useful for speech-vs-silence Γ, not a substitute for always-on far-field audio.
3. **HAPT** stands in for UCI HAR v1 (no RawData in that zip). Subjects do not leak across train/test.
4. **Single-layer float GRUs only.** Quantization, multi-layer stacks, and on-device scheduling are out of scope.
5. **Pruning match is by average ops**, not by identical dynamic schedules.
6. Early Phase-2 runs used a batch cap; final claims use full-test evaluation only.

## Training for sparsity, not just thresholding it

Post-hoc thresholds are the honest baseline: freeze a dense network, turn the dial, plot the Pareto front (`figures/fig2a_pareto_imu.png`, `fig2b_pareto_audio.png`, `fig3a_theta_accuracy.png`, `fig3b_theta_sparsity.png`). Neil et al. already argued that networks trained *as* delta networks tolerate larger thresholds. We fine-tuned with the hard threshold on the forward pass and a straight-through estimator on the backward pass, plus a light L1 nudge on activations. A few hundred Adam steps moved the operating point up: same sparsity ballpark, better accuracy than frozen weights.

The neuron-update rasters (`figures/fig5_neuron_raster_*.png`) make the neuromorphic analogy visceral. Hidden units do not fire a uniform snow of updates; whole bands go dark for long stretches, then light up together when the activity or phoneme changes. That is closer to an event camera’s worldview than to a batched GPU matmul — even though every tensor here is still dense float32 in PyTorch.

## Takeaway

Streaming TinyML spends most of its life watching nothing happen. Delta GRUs turn that boredom into skipped columns: on these IMU and keyword streams, roughly **73%** (IMU) to **88%** (audio) of GRU ops drop out before you pay a full percent of accuracy versus θ=0, and the skips concentrate where intuition says — posture holds and silence. At that sparsity, **temporal deltas beat static pruning** at matched average compute.

The Python reference paid for honesty and lost the race (~8× slower than fused `nn.GRU`). The native sparse kernel cashes the check: **~16× / ~15×** end-to-end vs `nn.GRU` at those same operating points on this Mac (v0.3), with a measured dense/sparse crossover that explains when *not* to bother.

The boring moments in the signal are not a bug in the data. They are the budget — and with the right kernel, the CPU agrees to cash the check.
