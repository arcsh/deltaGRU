# Most of the Time, Nothing Is Happening

*Delta networks for streaming TinyML — skipping GRU work when sensors hold still*

Open a phone’s accelerometer while you sit at a desk. Watch a microphone during the quiet between words. The waveforms look almost flat. Yet a typical recurrent keyword spotter or activity classifier still multiplies every weight by every activation, every frame, as if the world had reinvented itself ten times a second.

That mismatch is the hook for this project. Natural sensor streams are **temporally redundant**. If a TinyML model only recomputed when something actually changed, most of the matrix–vector work — and more importantly, most of the weight fetches — could vanish. That idea is not new: Neil, Lee, Delbruck, and Liu’s 2017 *Delta Networks* paper, and later DeltaRNN / EdgeDRNN accelerators from Gao and colleagues, turned it into a concrete RNN rewrite. Here we re-implement the trick for GRUs, measure how many operations disappear on streaming IMU and speech, and ask the uncomfortable control question: is “skip when quiet” better than simply **pruning the weights** down to the same average op count?

All numbers below come from `results/` in this repo. Energy is discussed only as op/byte estimates or a small C microbenchmark — not as joules on a taped-out chip.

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

Only columns of \(W\) that meet a nonzero \(\Delta\) are fetched and multiplied. Thresholds \(\theta_x\) and \(\theta_h\) trade approximation for sparsity. At \(\theta=0\) the algebra is exact (up to floating point): you still skip exact zeros, but random dense sequences look like a full GRU.

## The GRU subtlety

GRU candidate gates are not a plain affine transform. PyTorch’s form is

\[
n_t = \tanh\!\big(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn})\big).
\]

You cannot fold \(W_{hn}h\) into a single pre-activation memory and then multiply by the reset gate later without care. Following EdgeDRNN, we keep **separate** memories \(M_{xc}\) and \(M_{hc}\), accumulate \(\Delta x\) into the first and \(\Delta h\) into the second, then apply \(r_t \odot M_{hc}\) at the current timestep. Reset and update gates use ordinary joint memories. With \(\theta_x=\theta_h=0\), our module matches `nn.GRU` to about \(2\times10^{-6}\) over a 1000-step random sequence (`results/phase0_sanity.json`).

## How much gets skipped — and when

We trained small dense GRU classifiers (hidden 64 / 128) on:

- **IMU:** HAPT raw 50 Hz streams, subject-split activity classification on sliding windows.
- **Audio:** Speech Commands v2, 12-way clip classification on causal log-mel frames; plus synthetic multi-clip streams for frame-level sparsity.

Dense test accuracies (H=64): IMU **0.837**, audio clips **0.801** (`results/phase1_summary.json`).

Then we froze those weights inside a DeltaGRU and swept \(\theta_x\times\theta_h\) on an \(8\times8\) log grid (`results/phase2_posthoc.json`). The headline trade-off:

- **IMU:** about **85%** of dense GRU MACs skipped (\(\Gamma\approx0.85\)) with ≤1% accuracy drop on the Phase-2 eval set (ops ratio ≈0.15).
- **Audio:** about **88%** skipped (\(\Gamma\approx0.88\)) under the same ≤1% rule (ops ratio ≈0.12).

Those averages hide the story the headline plots tell (`figures/fig1a_headline_imu.png`, `fig1b_headline_audio.png`). Ops spike when the person walks or someone speaks; they collapse toward zero when the signal rests. Broken down by label at the IMU operating point (`results/phase3_summary.json`):

- Sitting / standing / lying: \(\Gamma \approx 0.96\)–\(0.97\)
- Walking variants: \(\Gamma \approx 0.76\)–\(0.81\)

On a synthetic audio stream: silence \(\Gamma\approx0.996\); speech and background noise both near \(0.89\). Most of the time, nothing is happening — and the counter agrees.

Fine-tuning **with** the delta operator in the loop (straight-through gradients on the threshold mask, a few hundred Adam steps) usually helps. At the aggressive “best ≤1% post-hoc” thresholds, delta-aware fine-tune reached IMU test accuracy **0.846** and audio **0.827**, slightly above the corresponding post-hoc numbers, while keeping \(\Gamma\) in the mid-0.8s.

## Does it beat pruning?

Temporal sparsity is not the only way to cut MACs. Static magnitude pruning removes weight entries forever. We pruned each dense GRU to the **same average keep-fraction** as the delta model’s measured `mac_ratio`, then fine-tuned for the same step budget.

At the aggressive matched point (~12–16% weights kept):

- IMU prune accuracy **0.38** vs delta-FT **0.85**
- Audio prune accuracy **0.49** vs delta-FT **0.83**

Same average compute budget; wildly different accuracy. Static sparsity pays the sparsity tax on *every* frame, including the frames that actually need capacity. Delta sparsity is **signal-dependent**: quiet frames go nearly free; active frames still update many units. At a milder ~50% keep operating point the two methods are much closer — pruning is not useless — but for the “skip most work” regime that TinyML actually wants, temporal deltas win this control.

## What real hardware gains depend on

Skipping a multiply only helps if you also skip the **load**. Our Python counters charge `3H` MACs and `3H` float32 weight-bytes per nonzero Δ column (three GRU gates). That is an estimate of arithmetic and weight traffic, not board-level energy.

A small C microbenchmark (`c_bench/delta_mv.c`, `results/c_bench.csv`) compares a dense matvec against an indexed column update for \(H=N=64\). Speedup crosses 1× near **~50%** zeros in \(\Delta\); at 90% sparsity we saw about **6×** wall-clock on this CPU. Below that crossover, bookkeeping (indexing, branches) can erase the win — we measured a slowdown at 25% sparsity. Accelerators like EdgeDRNN exist precisely to make the sparse schedule cheap; software on a fat CPU is a lower bound on how awkward the bookkeeping can be.

## Caveats (read these)

1. **Ops ≠ joules.** Byte counts assume float32 column fetches and ignore SRAM banking, instruction overhead, and the dense classifier head.
2. **Eval protocol differs slightly across phases.** The θ grid used capped batches for speed; trained comparisons use full test loaders. Treat Phase-2 Pareto as a map, Phase-3 as the numbered peaks.
3. **Audio streams are synthetic concatenations** of clips, silence, and `_background_noise_` segments — useful for speech-vs-silence Γ, not a substitute for always-on far-field audio.
4. **Single-layer float GRUs only.** Quantization, multi-layer stacks, and on-device scheduling are out of scope for this pass.
5. **Pruning match is by average ops**, not by identical dynamic schedules. A structured / block prune might look better; unstructured magnitude prune is the honest simple control.

## Training for sparsity, not just thresholding it

Post-hoc thresholds are the honest baseline: freeze a dense network, turn the dial, plot the Pareto front (`figures/fig2_pareto.png`, `fig3_theta_heatmaps.png`). Neil et al. already argued that networks trained *as* delta networks tolerate larger thresholds. We fine-tuned with the hard threshold on the forward pass and a straight-through estimator on the backward pass, plus a light L1 nudge on activations. It is not glamorous — a few hundred Adam steps — but it consistently moved the operating point up and left: same sparsity ballpark, better accuracy than frozen weights, especially on audio where post-hoc at large \(\theta_x\) was already aggressive.

The neuron-update rasters (`figures/fig5_neuron_raster_*.png`) make the neuromorphic analogy visceral. Hidden units do not fire a uniform snow of updates; whole bands go dark for long stretches, then light up together when the activity or phoneme changes. That is closer to an event camera’s worldview than to a batched GPU matmul — even though every tensor here is still dense float32 in PyTorch.

## Takeaway

Streaming TinyML spends most of its life watching nothing happen. Delta GRUs turn that boredom into skipped columns: on these IMU and keyword streams, **roughly 85–88% of GRU ops** drop out before you pay a full percent of accuracy, and the skips concentrate exactly where intuition says they should — posture holds and silence. At that sparsity, **temporal deltas crush static pruning** at matched average compute. Hardware still has to love sparse column fetches; otherwise bookkeeping eats the lunch the algorithm packed.

The boring moments in the signal are not a bug in the data. They are the budget.
