# Results

> **Read this first (2026-12-12, 14:40). Two faults found by the third adversarial review, both verified.**
> 1. **The test paragraph is in the training speech.** OpenSLR 83's Southern English sentences include near-verbatim
>    pieces of the Speech Accent Archive paragraph (« Six spoons of fresh snow peas five thick slabs … »): 144
>    utterances of `asr`, 24 of `asr-val`, 60 of `head`, read by every training speaker. **Every Archive number of
>    every recognizer fine-tuned here on British speech (r1-*, f1-*, r5-*, d1-*, WiSE, tests A-D) is contaminated**; the
>    base, KoelLabs, the other external recognizers and the L2-ARCTIC-only runs (r11, r12) are not. L2-ARCTIC results
>    are unaffected. 633 of the 724 validation utterances are sentences also read in training, so the quoted British
>    PERs (5.5 %, 4.7 %) are not text-held-out either.
> 2. **« Operating point » is wrong as published.** The scoring kept TRAP's two spellings apart (a / æ) where the
>    judges' truth merges them; the base and KoelLabs write æ. With the spellings merged the base catches 44.6 %, the
>    KoelLabs fusion 49.9 %, d1 58.2 % at 5 % of natives flagged: the « correction to round 8 » does not hold, and at
>    an equal rate of learners' correct sounds flagged d1 is not distinguishable from the base.
>
> What stands until the clean rerun (METHODOLOGY.md §4.23): the L2-ARCTIC tables, the external comparisons, tests E, G
> and H, round 11 against round 12. Claims about native fine-tuning and test D on the Archive are
> suspended.

**Pre-fix runs.** Everything above « Round 1 with the fixed code » was trained and validated with the code before the
2026-12-11 fixes (METHODOLOGY.md « Deviations »); it is kept as a record and not compared with the fixed runs.

Round 1, OpenSLR 83 Southern English, labels from `asr_labels.ts` (6 877 utterances; 4 331 train, 724 validation,
1 822 held out for the head; 1 527 dropped for a word missing from the lexicon). All numbers in full precision.

## Intrinsic: phone error rate on held-out British speakers (`asr-val`, 724 utterances, 1.18 h)

| Run | Strategy | Learning rate | Augmentation | Best PER (epoch) | Notes |
|---|---|---|---|---|---|
| base | none | | | 19.68 % | |
| s1-full (lr 3e-5) | all blocks | 3e-5 | time masking 0.05, LayerDrop 0.05 | 80.7 % after epoch 1 | diverged (collapse toward blanks) |
| s1-full | all blocks | 1e-5 | same | 16.99 % (1) | collapsed in epoch 2 (78.6 %), stopped by the guard |
| d1-head | output layer + final layer norm only (linear probe) | 1e-4 | same | 16.12 % (2) | stable, gradient norm ≈ 0.4 |
| d2-noaug-5e-6 | all blocks | 5e-6 | none | **14.41 %** (2) | stable; gradient norm 14-54 on average, spikes up to 756 |

**Instability.** Full fine-tuning diverged twice with the regularisation of the base model's own recipe, while the
output layer alone trained calmly. The labels are not the cause: the most demanding utterance uses 31 % of the frames
CTC allows (median 17.5 %), and the linear probe on the same labels is stable. With every block training, the
pre-clipping gradient norm sits two orders of magnitude above the linear probe's and spikes even at a near-zero
learning rate, so some batches, not the step size, drive it. The parameters behind the spikes are now logged
(`grad_spike` in `log.jsonl`).

## Detection on the live takes (H2) and over-normalisation (H3), pre-fix runs

App bench `asr_eval.ts` (the application), app's comparison verdict only (no scoring head), full-precision outputs (`logits.py`).
H3: AUC with which each sound's log posterior separates true expected sounds from swapped ones (French-style swaps)
on 400 held-out OpenSLR 83 utterances (≈19 100 true, ≈1 420 swapped sounds). H2: learner sounds flagged per sentence
at the native's false-alarm rate; bootstrap 5/50/95 % of the gain over the base model.

| Model | asr-val PER | H3 AUC | H2 at native 0.1 | at 0.2 | at 0.44 | H2 gain at 0.44 (5/50/95 %) |
|---|---|---|---|---|---|---|
| base | 19.68 % | 0.819 | 0.12 | 0.25 | 1.25 | |
| d1-head (linear probe) | 16.12 % | **0.846** | 0.10 | 0.31 | 1.24 | -0.35 / 0.06 / 0.75 |
| d2-noaug-5e-6 (full) | **14.41 %** | 0.813 | 0.10 | 0.55 | 0.96 | -0.51 / 0.16 / 0.90 |

First reading: fitting native British speech lowers native PER (H1) for both; full fine-tuning slightly lowers the
recognizer's sensitivity to swapped sounds (H3 down), the linear probe raises it; neither changes detection on the live
takes measurably (H2, intervals across zero). The trade-off of METHODOLOGY.md §2 is visible from the first runs.

## Round 1 with the fixed code (`grid_round1.sh`)

Base model, asr-val PER: 19.05 % with fixed validation in fp32 (own frames only), 19.68 % in bf16 (own frames only),
19.68 % before the fix (bf16, padding frames included). **Correction (2026-12-11):** an earlier version of this line
attributed the 0.6-point difference to the padding frames; the logs show the padding cost 0.005 point and bf16
evaluation the 0.63 point. In-training validation stays in bf16 (epoch selection); reported PERs are recomputed in
fp32 from `logits.py` outputs (`per_eval.py`).

### Baseline: GBPhone (Huckvale 2025)

Same evaluation as the pre-fix table (comparison verdict only, full-precision outputs, its 44 British phonemes spelled
for the app's units in the application's `app-bench/gbphone.json`).

| Model | H3 AUC | H2 at native 0.1 | at 0.2 | at 0.44 | H2 gain at 0.44 (5/50/95 %) |
|---|---|---|---|---|---|
| base | 0.819 | 0.12 | 0.25 | 1.25 | |
| GBPhone | **0.874** | 0.20 | 0.57 | 1.53 | -1.49 / 0.00 / 1.00 |

GBPhone is the model to beat on H3. Caveat: the swap probe measures how well a recognizer separates British phonemes
(the swaps are between British phonemes: /θ/ for /s/, /ɪ/ for /iː/…), which is GBPhone's training target; it says
nothing about French sounds outside the British inventory (acted errors will). H2 is not significant for any model
with the comparison verdict alone.

### Where the instability comes from (`r1-full`, fixed code)

`r1-full` improved to 14.56 % (bf16 validation) at epoch 2, then degraded (19.35 % at epoch 3, 39.7 % at epoch 4,
stopped by the guard). Every gradient spike above 50 (181 steps, up to 1 766 at step 360) was attributed:
`feature_projection.projection.weight` (the projection from the CNN features into the transformer) is among the top
five in all 181, then the first block's final layer norm (165), the positional convolution's weight-normed kernel
(130), block 20's layer norm (112) and block 0's feed-forward input (97). Spikes grow as training sharpens the model
(epochs 2-3). The interface between the frozen CNN and the first transformer block drives the collapse; S9 freezes it.

### H2 with the full verdict: a scoring head trained for each recognizer (fixed code)

Protocol §6.3. For each recognizer, the simulated-error features are computed from its own full-precision outputs on
speech it never heard (the 1 822 OpenSLR 83 « head » utterances and the 2 400 Phonon calibration sentences; two copies,
≈13 500 swapped sounds), a GOPT-style head is trained on them, and the app's British verdict (comparison with the four
British voices, averaged with the head: the « mean » strategy) is run on the live takes. The base model gets a head
retrained on exactly the same data. Primary statistic: the learner's flagged sounds per sentence averaged over native
false-alarm rates 0.01-0.44 per sentence (« area »); bootstrap over takes, 2 000 resamples, same takes for both models
(the application's `app-bench/head_pipeline.sh`, `compare_verdicts.ts`).

| Recognizer (+ its head) | asr-val PER (bf16, best epoch) | learner flags at native 0.05 | 0.1 | 0.2 | 0.44 | area | area gain vs base (5/50/95 %) | P(gain > 0) |
|---|---|---|---|---|---|---|---|---|
| base | 19.68 % | 0.75 | 1.47 | 1.69 | 1.98 | 1.521 | | |
| **r1-lpft** | **11.22 %** | 1.67 | 1.73 | 1.98 | 3.08 | **2.084** | **+0.198 / +0.521 / +1.044** | **0.997** |
| GBPhone | | 0.12 | 0.37 | 1.31 | 1.98 | 1.110 | -1.287 / -0.537 / -0.053 | 0.042 |

**First reading.** LP-FT on British native speech with British labels improves the detection of the learner's errors
at matched native false alarms (H2 supported on this test set), and lowers native PER from 19.7 % to 11.2 % (H1).
GBPhone, the best recognizer on the swap probe (H3 AUC 0.874), is significantly worse than the base model at
detection: a canonical British phonemic recognizer separates British phonemes well but reads a learner's speech as
British phonemes. This is the trade-off of METHODOLOGY.md §2, observed between models. Pending: H3 for r1-lpft, three
seeds for the finalists, more speakers in the test set.

### What causes the full fine-tuning collapse: an elimination (fixed code)

Every run starts from the same model on the same data, lr 5e-6, linear warm-up and decay; « collapse » is a validation
PER above 1.5 × the base's, with the training loss rising while the learning rate falls and the pre-clipping gradient
norm growing to the hundreds or thousands. Peakiness is logged from `r1-llrd` on (mean frame entropy; base 0.275).

| Run | What it changes | Best PER (epoch) | Collapse |
|---|---|---|---|
| r1-full | nothing (reference) | 14.56 % (2) | yes, epoch 3-4 |
| r1-full-aug | time masking 0.05 + LayerDrop 0.05 | 16.82 % (2) | yes, earlier (epoch 3) |
| r1-l2sp-0.1 | L2-SP toward the pretrained backbone | 15.05 % (2) | yes (19.4 % at epoch 5) |
| r1-freeze-bottom (S9) | freezes feature projection, positional convolution, mask embedding (where the spikes were) | 14.63 % (2) | yes, epoch 3-4; the spikes move to blocks 0, 1 and 20's layer norms |
| r1-crctc (S10) | CR-CTC: frame entropy rises (0.275 → 0.337), i.e. less peaky | 15.63 % (1) | yes, steps 300-400 |
| r1-lpft (S7) | output layer trained first | **11.22 %** (2) | drifts from epoch 3 (20.3 % at 5) |
| r1-gradual (S2) | lower blocks open late (peak lr held until all are open) | 13.95 % (3) | mild drift (14.8 % at 5) |
| **r1-llrd (S3)** | **lower blocks learn slower (×0.85 per block from the top; block 0 at ≈2 % of the top rate)** | **12.94 % (5)** | **no: monotone over 5 epochs** |

Neither the augmentation, nor the peakiness of the CTC posteriors (CR-CTC removes it and still collapses), nor the
CNN-to-transformer interface alone (freezing it moves the spikes to the first blocks) explains the collapse. Updating
the lower transformer blocks at the same rate as the upper ones does: the only full fine-tuning that stays stable
damps them continuously (S3), and the one that opens them late (S2) drifts least among the others. This matches the
layer-wise picture of wav2vec 2.0 (Pasad et al. 2021, 2023: fine-tuning should mostly rewrite the top blocks).
Next: LP-FT + layer-wise decay, layer-wise decay for 10 epochs (`grid_round1c.sh`).

### H3 (swap probe) and comparison-only H2, fixed-code runs

`asr_eval.ts`, full-precision outputs; H2 here is the comparison verdict alone (no head), primary statistic « area »
(learner flags per sentence averaged over native false-alarm rates 0.01-0.44), bootstrap 2 000 over takes.

| Recognizer | asr-val PER (bf16, best) | H3 AUC | H2 area (comparison only) | area gain vs base (5/50/95 %) |
|---|---|---|---|---|
| base | 19.68 % | 0.819 | 0.374 | |
| r1-head (linear probe) | 15.38 % | **0.847** | 0.831 | +0.026 / +0.336 / +0.684 |
| **r1-lpft** | **11.22 %** | **0.838** | 0.767 | -0.037 / +0.368 / +0.834 |
| r1-full | 14.56 % | 0.804 | 0.888 | -0.024 / +0.399 / +0.781 |
| r1-gradual | 13.95 % | 0.809 | 0.512 | -0.032 / +0.142 / +0.656 |
| r1-l2sp-0.1 | 15.05 % | 0.804 | 0.435 | -0.050 / +0.079 / +0.691 |

**The H1 × H3 front.** Every strategy that moves the backbone (full, gradual, L2-SP) lowers the swap-probe AUC below
the base model's: the recognizer starts to hear the label rather than the audio (over-normalisation, H3). Training the
output layer alone raises it. LP-FT keeps most of the linear probe's H3 gain (0.838 against 0.847) while reaching the
best native PER (11.2 %): of the strategies run so far, it is the one that moves the front rather than trading along
it. With the full verdict (head retrained per recognizer, above), LP-FT's detection gain over the base is significant.

### Reported phone error rate (fp32), round 1 with the fixed code

`per_eval.py` on `logits.py` full-precision outputs: greedy CTC decoding, 724 asr-val utterances (held-out British
speakers), British labels; difference with the base model and its speaker-level bootstrap (5/50/95 %, 2 000 resamples).

| Run | Strategy | PER | Δ vs base (5 / 50 / 95 %) |
|---|---|---|---|
| base | none | 19.05 % | |
| **r1-lpft-llrd** | **LP-FT + layer-wise decay 0.85, 8 epochs** | **10.48 %** | **-9.01 / -8.55 / -8.12** |
| r1-lpft | LP-FT, 5 epochs (best epoch 2) | 11.27 % | -8.24 / -7.75 / -7.37 |
| r1-llrd-10ep | layer-wise decay, 10 epochs (best 5) | 12.00 % | -7.50 / -7.05 / -6.63 |
| r1-llrd | layer-wise decay, 5 epochs | 13.26 % | -6.17 / -5.79 / -5.39 |
| r1-lpft-crctc | LP-FT + CR-CTC (collapsed; best epoch 1) | 13.12 % | -6.29 / -5.93 / -5.58 |
| r1-gradual | top-down gradual unfreezing | 13.94 % | -5.45 / -5.11 / -4.79 |
| r1-full | full fine-tuning (collapsed; best epoch 2) | 14.63 % | -4.71 / -4.41 / -4.14 |
| r1-freeze-bottom | full, CNN-to-transformer interface frozen (collapsed) | 14.74 % | -4.64 / -4.32 / -3.99 |
| r1-head | linear probe | 14.96 % | -4.27 / -4.09 / -3.89 |
| wise-r1-full-0.75 | WiSE-FT α 0.75 on r1-full | 14.95 % | -4.28 / -4.10 / -3.92 |
| r1-l2sp-0.1 | L2-SP backbone (best epoch 2) | 15.01 % | -4.28 / -4.03 / -3.80 |
| r1-crctc | CR-CTC with time masking (collapsed; best epoch 1) | 15.58 % | -3.72 / -3.47 / -3.23 |
| wise-r1-full-0.5 | WiSE-FT α 0.5 | 16.62 % | -2.65 / -2.43 / -2.21 |
| r1-full-aug | full with time masking + LayerDrop (collapsed) | 16.76 % | -2.55 / -2.29 / -2.00 |
| wise-r1-full-0.25 | WiSE-FT α 0.25 | 17.97 % | -1.22 / -1.07 / -0.94 |

These are the numbers to cite; the in-training (bf16) figures above are for epoch selection only. Seeds 1-2 for the
finalists are running (`grid_round1d.sh`).

### H2 with the full verdict, all fixed-code candidates (head retrained per recognizer)

Same protocol as the LP-FT table above (area = learner flags per sentence averaged over native false-alarm rates
0.01-0.44; one-sided bootstrap probability of a gain over the base model, 2 000 resamples over takes). Holm correction
over the 7 candidates at α 0.05: the smallest p must stay below 0.05/7 ≈ 0.0071, the next below 0.05/6, and so on.

| Recognizer (+ its head) | fp32 PER | area | gain vs base (5/50/95 %) | P(gain > 0) | one-sided p | Holm |
|---|---|---|---|---|---|---|
| base | 19.05 % | 1.521 | | | | |
| **r1-lpft** | 11.27 % | **2.084** | +0.198 / +0.521 / +1.044 | 0.997 | 0.003 | **significant** |
| wise-r1-full-0.5 | 16.62 % | 1.869 | +0.174 / +0.420 / +0.803 | 0.988 | 0.012 | not (0.012 > 0.0083) |
| r1-gradual | 13.94 % | 1.873 | +0.027 / +0.398 / +0.807 | 0.956 | 0.044 | not |
| r1-l2sp-0.1 | 15.01 % | 2.030 | -0.005 / +0.516 / +0.819 | 0.948 | 0.052 | not |
| r1-full | 14.63 % | 1.882 | -0.496 / +0.297 / +0.570 | 0.782 | 0.218 | not |
| r1-head | 14.96 % | 1.768 | -0.575 / +0.213 / +0.556 | 0.667 | 0.333 | not |
| GBPhone | | 1.110 | -1.287 / -0.537 / -0.053 | 0.042 | (worse) | |

Every fine-tuned recognizer moves detection up on this test set; LP-FT is the only gain that survives the
correction. LP-FT + layer-wise decay (`r1-lpft-llrd`) and the seeds are pending.

### The round-1 winner on every axis so far, and GBPhone decomposed

| Recognizer | fp32 PER (H1) | H3 swap AUC | H2 full verdict, area (gain vs base, 5/50/95 %; P) | H2 comparison only, area | H2 head only, area |
|---|---|---|---|---|---|
| base | 19.05 % | 0.819 | 1.521 | 0.374 | 1.943 |
| r1-lpft | 11.27 % | 0.838 | 2.084 (+0.20 / +0.52 / +1.04; 0.997) | 0.767 | 2.259 (P 0.935) |
| **r1-lpft-llrd** | **10.48 %** | **0.848** | 1.923 (+0.03 / +0.44 / +0.78; 0.956) | 0.557 | |
| GBPhone | | 0.874 | 1.110 (-1.29 / -0.54 / -0.05; 0.042) | 0.666 (n.s.) | 1.307 (P 0.019 against) |

LP-FT + layer-wise decay is the best recognizer on H1 and H3 (it reaches the linear probe's swap AUC while halving the
native PER); on H2 it and LP-FT are not separable on this one-native, one-learner test set. GBPhone is not better
than the base model with the comparison verdict alone and significantly worse with a head trained for it, so its
deficit is not an artefact of the « mean » combination's scaling; why a head helps it less (its 44-phoneme closed
inventory gives the head fewer and coarser features than xlsr's multilingual one) is to be tested.

Seeds (bf16 in-training validation, best epoch): r1-head 15.38 / 15.35 / 15.34 %; r1-lpft-llrd 10.38 / 10.71 / pending;
r1-lpft 11.22 / 11.73 (seed 1 collapsed after its best epoch, as seed 0) / pending.

### Seeds (round 1 finalists, bf16 in-training validation, best epoch)

| Strategy | seed 0 | seed 1 | seed 2 | mean ± sd | Behaviour |
|---|---|---|---|---|---|
| linear probe (r1-head) | 15.38 % | 15.35 % | 15.34 % | 15.36 ± 0.02 % | stable |
| LP-FT (r1-lpft) | 11.22 % | 11.73 % | 11.05 % | 11.33 ± 0.35 % | degrades from epoch 3 in all three seeds |
| **LP-FT + layer-wise decay (r1-lpft-llrd)** | **10.38 %** | **10.71 %** | **10.46 %** | **10.52 ± 0.17 %** | **monotone in all three seeds** |

**The collapse makes the model uncertain, not overconfident.** In LP-FT seed 2 the mean frame entropy rises as the
validation PER degrades (0.166 at epoch 2, 0.249 at 3, 0.480 at 4, 0.537 at 5), as it did in the CR-CTC runs: the
collapse comes with less peaky, not more peaky, posteriors. Together with CR-CTC collapsing while reducing peakiness,
this rules out CTC peakiness as its cause; the representations themselves degrade, which layer-wise decay prevents by
keeping the lower blocks close to their pretrained values.

### Preliminary: training precision (bf16 autocast vs fp32)

`r1-full-fp32`: the reference full fine-tuning (lr 5e-6, no augmentation, 5 epochs) trained in fp32 instead of bf16
autocast, with 100 s batches instead of 200 s (fp32 memory), validation in bf16 as every run's. Validation PER by
epoch: 10.46, 8.64, 7.69, 7.25, 7.21 % — monotone, no collapse, against 14.56 % at best for the same run in bf16
(`r1-full`, collapsed at epoch 4) and 10.38 % for the best bf16 strategy (LP-FT + layer-wise decay).

If it holds, training precision, not the fine-tuning strategy, is the main cause of the collapse and of the bf16 runs'
ceiling: the elimination above was run entirely in bf16 and answered a narrower question (which strategies survive
bf16; layer-wise decay plausibly does by damping the lower blocks' updates). Pending before any conclusion: the same
run in bf16 with 100 s batches (`queue_precision.sh`, separates precision from batch size), the fp32 reported PER,
H3 and H2, and the finalists re-run in fp32 (`grid_fp32.sh`).

### Correction (2026-12-12): the collapse is not about the lower blocks

`r1-lpft-top8` (bf16): after the linear probe, only the top 8 blocks train (blocks 0-15, the feature projection and
the positional convolution frozen). Validation PER by epoch: 12.45, 11.47, 11.61, 12.18, 13.89, 18.05 %, then stopped
(26.7 %), with the frame entropy rising (0.17 → 0.54) as in every bf16 collapse. **This refutes the conclusion of the
elimination above** (« updating the lower blocks at the same rate as the upper ones » causes the collapse): with the
lower blocks frozen, training the upper blocks at the full rate collapses too. What the bf16 runs show is that any
group of blocks trained at the full rate in bf16 eventually collapses, while layer-wise decay (which lowers the rate of
all but the top blocks) does not; and in fp32 even full fine-tuning at the full rate does not (`r1-full-fp32`). The
leading explanation is numerical (bf16 autocast while adapting an already converged model by small updates); the
bf16 run with the fp32 control's batch size (`r1-full-bf16-b100`) is the remaining control.

### S8, L1-preserving replay (bf16; `r1-lpft-llrd-fr20`: LP-FT + layer-wise decay, 20 % French native speech)

| | r1-lpft-llrd | r1-lpft-llrd-fr20 |
|---|---|---|
| British asr-val PER (bf16, best epoch) | 10.38 % (seeds: 10.52 ± 0.17) | 10.89 % |
| French validation PER (MLS French dev, 236 utt.) | | 12.28 % at start (linear probe) → 9.31 % |
| H3 swap AUC | 0.848 | 0.845 |
| H2 full verdict, area | 1.923 | 1.943 (difference -0.02, 5/50/95 %: -0.31 / -0.02 / +0.11; P 0.40) |

The replay keeps (and improves) French recognition at a small cost on British (about +0.4 point, about two seed
standard deviations), and changes neither the swap probe (whose swaps are between British phonemes) nor detection on
the one-learner live test set. Its intended effect, less over-normalisation of real French learners' sounds, is
measured on the Speech Accent Archive (§6.2b), pending.

## Against human transcriptions: Speech Accent Archive (§6.1, §6.2b) — the central result of round 1

`saa_eval.py` on the CMU ChangeLing Lab edition of the Speech Accent Archive: one paragraph per speaker with a human IPA
transcription; 14 English L1 speakers born in England, 22 in the UK, 17 French L1 speakers born in France, 43 French
L1 speakers in all. Greedy outputs (fp32, `logits.py`) and human transcriptions in the same broad normalisation and
PanPhon segmentation. Over-normalisation: among the 3 102 canonical positions (43 French speakers) where the human
heard something else than the canonical British phone, the share where the recognizer outputs the canonical phone
anyway; « faithful »: the share where it outputs what the human heard. Speaker-level bootstrap of differences with
the base model (5/50/95 %). All runs bf16-trained.

| Recognizer | French L1 (43): over-normalisation | Δ vs base | faithful | PER vs human | England L1 (14): PER vs human | PFER |
|---|---|---|---|---|---|---|
| **base** | **32.1 %** | | **25.7 %** | **27.7 %** | 25.2 % | 0.534 |
| r1-head (linear probe) | 44.4 % | +11.1 / +12.3 / +13.4 | 19.9 % | 29.8 % | 26.4 % | 0.596 |
| r1-llrd | 46.2 % | +12.8 / +14.2 / +15.5 | 18.6 % | 30.1 % | 25.4 % | 0.578 |
| **r1-lpft-llrd-fr20 (S8)** | **45.5 %** | +12.0 / +13.4 / +15.0 | 18.9 % | 30.3 % | 24.6 % | 0.529 |
| r1-full | 50.3 % | +16.6 / +18.2 / +19.8 | 15.4 % | 31.2 % | 25.7 % | 0.598 |
| r1-lpft-llrd | 50.7 % | +17.4 / +18.6 / +19.9 | 14.6 % | 31.4 % | **24.3 %** (Δ -1.8 / -0.9 / -0.0) | 0.513 |
| r1-lpft | 52.6 % | +18.9 / +20.5 / +22.1 | 12.8 % | 32.0 % | 24.6 % | 0.536 |
| GBPhone | **62.2 %** | +28.4 / +30.1 / +31.9 | 8.7 % | 35.1 % | 24.5 % | 0.515 |

French L1 born in France (17 speakers, 1 196 deviations): base 33.3 %, r1-lpft-llrd 52.8 %, S8 49.0 %, GBPhone 60.0 %.

**Findings.**
1. **H3 is rejected for every fine-tuned recognizer.** Fine-tuning on native British speech toward canonical British
   labels makes the recognizer report the expected British phone where a French learner said something else: the
   over-normalisation rate rises by 12 to 21 points over the base model, and the share of the learner's actual sounds
   it reports falls (25.7 % → 13-20 %). The swap probe (§6.2, probe 1) missed it: its swaps are between British
   phonemes, while real learner deviations are mostly French sounds or in-between realisations.
2. **The native-PER gain was mostly circular.** Against G2P labels the PER fell from 19.1 % to 10.5 %; against human
   transcriptions of English natives it falls from 25.2 % to 24.3 % at best (interval touching zero). The models
   mostly learned espeak-ng en-gb's conventions.
3. **L1-preserving replay (S8) reduces over-normalisation by about 5 points** against the same recipe without it
   (50.7 % → 45.5 %), without removing it, and keeps the native fit.
4. **A closed British phonemic inventory over-normalises most** (GBPhone 62.2 %, faithful 8.7 %).
5. **Open question.** On the live takes, detection with the app's verdict (posterior-based comparison and head, H2)
   improved for fine-tuned recognizers, while their greedy transcriptions over-normalise. Posterior-based scoring and
   the decoded output can diverge; which one learners' feedback should rest on is the next analysis.

### Settled: the collapse is caused by bf16 training (precision control)

Same run (full fine-tuning, lr 5e-6, no augmentation, 100 s batches, same seed and steps), only the training precision
differs; validation in bf16 for both.

| Epoch | r1-full-fp32 (fp32) | r1-full-bf16-b100 (bf16 autocast) |
|---|---|---|
| 0 | 19.68 % | 19.68 % |
| 1 | 10.46 % | 14.06 % |
| 2 | 8.64 % | **31.91 %, stopped** (frame entropy 0.79) |
| 3 | 7.69 % | |
| 4 | 7.25 % | |
| 5 | **7.21 %** | |

Batch size is not the cause (same batches); the strategies only changed how soon bf16 training broke down (layer-wise
decay delayed it past five epochs by keeping most updates small). From now on every run trains in fp32
(`--fp32`); round 1's strategy comparisons are kept as « what survives bf16 », and the finalists are re-run in fp32
(`grid_fp32.sh`). This also corrects the deviation recorded in METHODOLOGY.md (the S1 recipe's divergence was bf16, not
the learning rate or the augmentation).

## Correction (2026-12-12): Speech Accent Archive with convention-neutral scoring

**What was wrong.** An external review pointed out that the canonical reading (espeak-ng en-gb) and the Archive's
judges follow different conventions. Checked: England natives themselves deviated from the canonical reading 59.6
times per paragraph (learners 72.1), mostly by convention: length not written (/iː/ as [i] 88 times, /ɜː/, /uː/,
/ɔː/), TRAP written [æ] (62). Those pairs were also the most frequent « learner deviations » (313 and 304 times), and a
recognizer fine-tuned on espeak conventions was counted as over-normalising whenever it agreed with them. **The
table above (« the central result of round 1 ») overstated the over-normalisation and wrongly called the native gain
mostly circular; it is kept as a record and superseded by this one.**

**Corrected scoring** (`saa_eval.py`): length ignored and /a/ = /æ/ on both sides; learner deviations counted only at the
191 of 233 canonical positions where at least 70 % of England natives were transcribed as the canonical phone
(« reliable », 906 deviations over 43 French L1 speakers); and, free of any convention, at the 39 positions holding
the French learners' consonant contrasts /θ ð h ɹ z v ŋ w/ (« contrasts », 439 deviations). Speaker-level bootstrap
(5/50/95 %) of the difference with the base model.

| Recognizer | Over-normalisation, reliable positions | Δ | **Over-normalisation, consonant contrasts** | **Δ** | England natives, PER vs human | Δ |
|---|---|---|---|---|---|---|
| base | 49.2 % | | **47.8 %** | | 20.1 % | |
| **r1-lpft-llrd-fr20 (S8)** | 57.1 % | +5.7 / +7.8 / +10.1 | **50.8 %** | **+0.4 / +2.9 / +5.6** | 17.2 % | -4.0 / -2.9 / -2.0 |
| r1-llrd | 54.9 % | +3.9 / +5.6 / +7.3 | 52.9 % | +3.3 / +5.0 / +6.6 | 18.3 % | -2.3 / -1.9 / -1.4 |
| r1-head (linear probe) | 57.6 % | +6.6 / +8.4 / +10.4 | 53.3 % | +4.0 / +5.5 / +7.0 | 19.3 % | -1.6 / -0.8 / +0.1 |
| r1-lpft-llrd | 59.9 % | +8.9 / +10.7 / +12.7 | 53.8 % | +4.2 / +5.9 / +7.9 | 16.9 % | -4.3 / -3.2 / -2.3 |
| r1-full | 58.8 % | +6.8 / +9.4 / +12.3 | 58.3 % | +7.4 / +10.4 / +13.7 | 18.6 % | -2.3 / -1.5 / -0.8 |
| GBPhone | 65.3 % | +13.1 / +16.1 / +18.9 | 58.8 % | +6.5 / +11.0 / +15.2 | 16.8 % | -4.7 / -3.4 / -2.3 |
| r1-lpft | 63.5 % | +11.5 / +14.2 / +17.0 | 59.7 % | +9.0 / +11.8 / +14.8 | 17.2 % | -4.1 / -2.9 / -1.8 |
| **r1-full-fp32** | 67.4 % | +15.5 / +18.1 / +20.9 | **61.7 %** | **+10.6 / +13.9 / +17.1** | **15.7 %** | **-5.5 / -4.4 / -3.5** |

**Corrected findings.**
1. **Over-normalisation is real but smaller than first reported:** on the French consonant contrasts, every British
   fine-tuning raises it, by +2.9 (S8) to +13.9 points (fp32 full fine-tuning), intervals above zero.
2. **The native gain is real, not mostly circular:** against human transcriptions of England natives, PER falls from
   20.1 % to 15.7 % (fp32) or 16.9-17.2 % (LP-FT variants), about half of the gain measured against G2P labels.
3. **The trade-off is monotone across recognizers:** the better a recognizer fits British natives, the more it
   over-normalises French learners (fp32 full fine-tuning is best on natives and worst on learners).
4. **L1-preserving replay is the best compromise so far:** S8 keeps most of the native gain (-2.9 points) with the
   smallest rise in over-normalisation on the consonant contrasts (+2.9).
5. The live-take H2 gains and these greedy-decoding results still need reconciling: posterior-based detection on the
   Archive's learners is next.

### Posterior-based detection of real learner errors (Speech Accent Archive, 43 French L1 speakers)

`saa_posterior.py`: canonical reading force-aligned (CTC Viterbi) to each speaker's full-precision outputs; each
canonical phone scored by its goodness of pronunciation (mean log posterior of its tokens over its frames); AUC of that
score separating the positions the judges heard as wrong from the right ones (convention-neutral, as above), pooled
over speakers; speaker-level bootstrap (5/50/95 %) of the difference with the base model.

| Recognizer | AUC, reliable positions | Δ vs base | AUC, consonant contrasts | Δ vs base |
|---|---|---|---|---|
| base | 0.800 | | 0.792 | |
| **r1-head (linear probe)** | 0.801 | -0.004 / +0.001 / +0.006 | **0.812** | **+0.009 / +0.020 / +0.033** |
| **r1-lpft-llrd-fr20 (S8)** | 0.786 | -0.020 / -0.015 / -0.010 | **0.806** | **+0.000 / +0.014 / +0.028** |
| r1-lpft-llrd | 0.784 | -0.023 / -0.017 / -0.011 | 0.795 | -0.012 / +0.003 / +0.018 |
| r1-llrd | 0.790 | -0.014 / -0.010 / -0.006 | 0.783 | -0.021 / -0.009 / +0.001 |
| r1-full | 0.767 | -0.040 / -0.034 / -0.027 | 0.763 | -0.046 / -0.028 / -0.011 |
| r1-lpft | 0.765 | -0.043 / -0.036 / -0.028 | 0.774 | -0.034 / -0.018 / -0.001 |
| r1-full-fp32 | 0.772 | -0.037 / -0.028 / -0.020 | 0.752 | -0.057 / -0.041 / -0.024 |
| GBPhone | 0.682 | -0.133 / -0.119 / -0.103 | 0.744 | -0.076 / -0.049 / -0.020 |

**The contradiction is resolved against the backbone fine-tunings.** With human ground truth on 43 learners, both the
decoded output (over-normalisation) and the posteriors (GOP detection) say the same: the more the backbone is adapted
to British natives, the worse the recognizer detects French learners' real errors (fp32 full fine-tuning, the best on
natives, loses 0.041 AUC on the consonant contrasts). Only the linear probe (backbone untouched) and S8 (French
replayed) keep detection, and both improve it on the consonant contrasts. The live-take H2 gains (one learner, the
app's comparison-plus-head verdict) are not confirmed at this scale.

**Round-1 conclusion.** Adapting a phone recognizer to the target accent with native speech and canonical labels
trades learner-error detection for native fit; the trade-off is monotone, bf16 training adds a collapse on top of it,
and preserving the backbone or replaying the learner's L1 are the two levers that keep detection. Round 2 explores the
replay lever in fp32 (`grid_fp32b.sh`) and whether a recognizer can fit British natives without losing detection.

### Control: alignment and calibration (`saa_control.py`, 2026-12-12)

An external review asked whether the detection losses come from each recognizer's own forced alignment or from
sharper, uncalibrated posteriors rather than lost signal. Recognizers sharing the base vocabulary were rescored with
the base model's alignment for all, with the log posterior ratio against the best other token (LPR, Witt & Young
2000), and at each recognizer's best temperature (T in 0.5-8, chosen in its favour). AUC, Δ vs base (5/50/95 %):

| Recognizer | Reliable: own alignment | Reliable: base alignment + LPR | Contrasts: own alignment | Contrasts: base alignment | Contrasts: base alignment + LPR | Contrasts: best T |
|---|---|---|---|---|---|---|
| base | 0.800 | 0.812 | 0.792 | 0.792 | 0.825 | 0.812 |
| r1-head (linear probe) | +0.001 | +0.002 | **+0.019** | **+0.025** | **+0.018** | **+0.020** |
| r1-lpft-llrd-fr20 (S8) | -0.015 | -0.016 | +0.014 | **+0.027** | **+0.009** | **+0.014** |
| r1-lpft-llrd | -0.017 | -0.015 | +0.002 | **+0.023** | +0.003 | +0.009 |
| r1-llrd | -0.010 | -0.009 | -0.010 | -0.005 | -0.008 | -0.006 |
| r1-full | -0.034 | -0.035 | -0.029 | -0.006 | +0.002 | -0.001 |
| r1-lpft | -0.035 | -0.040 | -0.018 | +0.006 | +0.000 | +0.001 |
| **r1-full-fp32** | **-0.029** | **-0.034** | **-0.041** | **-0.024** | **-0.031** | **-0.033** |

Bold: 5-95 % interval excludes zero in the stated direction (r1-head, S8 and r1-full-fp32 rows; every interval of the
reliable column excludes zero for all but r1-head). Findings:
1. **On all reliable positions** (vowels and consonants), every backbone adaptation loses detection, whatever the
   alignment, scoring rule or temperature (-0.009 to -0.040); the linear probe is level with the base.
2. **On the French consonant contrasts**, part of the loss of the bf16 runs was alignment: with the base alignment,
   r1-full and r1-lpft are level with the base. The fp32 full fine-tuning, which fits natives best (15.7 % PER against
   human transcriptions), loses in every setting (-0.024 to -0.041). The linear probe and S8 gain in every setting.
3. LPR detects better than the mean log posterior for every recognizer (base: 0.812 against 0.800 on reliable
   positions, 0.825 against 0.792 on contrasts); `saa_posterior.py` and `l2a_posterior.py` now report both.

The round-1 conclusion stands with this precision: the strongest native fit (fp32 full fine-tuning) robustly loses
learner-error detection; the bf16 runs' losses on consonants were partly an alignment artefact; the linear probe and
French replay robustly gain on consonants.

### Aspiration, a blind spot (`saa_aspiration.py`)

At the paragraph's stressed word-initial /p t k/ heard as the right consonant, the Archive's judges wrote aspiration
for **56 % of England natives' stops (98) and 26 % of French learners' (299)**: unaspirated stops are a large French
error. No recognizer's posterior separates the stops judged aspirated from the others (score log p(Cʰ) - log p(C) at
the stop's frames; the base vocabulary has pʰ tʰ kʰ from other languages): AUC 0.38-0.45 for base and every
fine-tuning, intervals at or below chance. Broad-IPA training, which never writes aspiration, cannot teach it and the
base model does not encode it in its outputs for English; a dedicated measure (voice onset time on frozen features,
wav2VOT) is left to future work and stated as a limitation. KoelLabs xlsr-english-01, whose vocabulary writes
aspiration for English, is queued for the same test.

### fp32 round 1 (`grid_fp32.sh`, 100 s batches, no augmentation)

| Run | PER asr-val (fp32, G2P labels) | England natives, PER vs human | French over-normalisation, consonant contrasts (Δ vs base) |
|---|---|---|---|
| base | 19.05 % | 20.1 % | 47.8 % |
| f1-head (linear probe) | 11.88 % | 18.4 % | 53.3 % (+3.9 / +5.4 / +7.2) |
| f1-lpft-llrd | 8.01 % | 15.8 % | 60.6 % (+10.1 / +12.7 / +15.4) |
| f1-full-8ep | 6.07 % | 15.3 % | 63.5 % (+12.3 / +15.6 / +18.9) |
| **f1-lpft** | **5.50 %** | **15.3 %** | 64.5 % (+13.3 / +16.7 / +19.5) |
| r1-full-fp32 (5 epochs) | 7.01 % | 15.7 % | 61.7 % (+10.3 / +13.8 / +16.9) |
| r1-lpft-llrd-fr20 (S8, bf16) | 10.96 % | 17.2 % | 50.8 % (+0.5 / +3.1 / +5.6) |

Without the bf16 collapse every strategy fits natives far better (LP-FT: 5.5 % against 11.3 % in bf16; all fp32 runs
monotone, no divergence) and the trade-off of round 1 holds and sharpens: the fp32 runs that fit natives best
over-normalise French learners the most (+13 to +17 points on the consonant contrasts); LLRD, which moves the lower
layers less, fits natives a little less and over-normalises a little less. S8 (French replay) remains the best
compromise; its fp32 version and the multilingual replay are in round 2 (`grid_fp32b.sh`).

## Round 3, first results (2026-12-12 night)

### Combining a native-fit recognizer with a detector, no training (`saa_ensemble.py`)

Log posterior ratio, Speech Accent Archive, 43 French L1 speakers; Δ vs base (5/50/95 %).

| Setting | Reliable positions | Consonant contrasts |
|---|---|---|
| base | 0.812 | 0.825 |
| f1-head (fp32 linear probe) | 0.812 (-0.006 / -0.001 / +0.004) | **0.842 (+0.009 / +0.017 / +0.027)** |
| r1-head (bf16 linear probe) | 0.812 | **0.839 (+0.007 / +0.014 / +0.023)** |
| f1-lpft (best native fit) | 0.768 (-0.044) | 0.777 (-0.048) |
| aligned by f1-lpft, scored by f1-head | 0.798 (-0.014) | 0.820 (-0.004) |
| aligned by f1-lpft, scored by base | 0.795 (-0.017) | 0.801 (-0.024) |
| mixture 0.5 r1-head + 0.5 base | **0.815 (+0.000 / +0.003 / +0.005)** | 0.834 (+0.009) |
| mixture 0.75 base + 0.25 f1-lpft | 0.811 (-0.001) | 0.819 (-0.005) |

The native-fit recognizer brings nothing to detection, not even its alignments: aligning with f1-lpft lowers every
detector's AUC, and every mixture with it is worse than the detector alone. The best detector of French learners'
consonant errors remains a linear probe on the frozen backbone (fp32: 0.842). Round 3 therefore gives the probe more
to read (`layer_probe.py`, a learned weighted sum of every layer, S11) rather than adapting the backbone.

## Connected speech (`saa_variants.py`, corrected truth, 2026-12-12)

Truth: a unit is a real error when the judges' realization is neither the citation form nor one produced by at least
three England natives (leave-one-out for natives); no knowledge rule enters it. England natives depart from citation
forms at 16.2 % of units, but only 6.4 % of their units are real errors by this truth; French learners: 19.8 % and
12.3 %. Log posterior ratio; Δ vs the citation reading C0, 95 % speaker bootstrap (2000).

| Recognizer, reading | Learners' AUC (Δ) | Phone-stratified AUC (Δ) | Natives' false alarms at half recall (Δ) | Units left out, natives / learners |
|---|---|---|---|---|
| base C0 citation | 0.791 | 0.728 | 16.9 % | 0 / 0 |
| base C1 knowledge rules | 0.752 (-0.054 / -0.039 / -0.025) | 0.690 (-0.038) | 14.8 % (-2.2) | 2.0 % / 1.8 % |
| **base C3 Phonon** | **0.792 (-0.003 / +0.001 / +0.005)** | 0.715 (-0.013) | **13.8 % (-4.5 / -3.3 / -2.0)** | 0.6 % / 0.4 % |
| base C3 Phonon slow | 0.793 (+0.001) | 0.720 (-0.007, n.s.) | 14.0 % (-3.2) | 0.6 % / 0.4 % |
| base C2 oracle (human natives) | 0.794 (+0.002) | 0.730 (+0.002) | 13.1 % (-3.8) | 1.5 % / 1.1 % |
| r1-head C3 Phonon | 0.793 (+0.001) | 0.744 (+0.005, n.s.) | 13.2 % (-1.9) vs 15.1 % | 0.3 % / 0.2 % |
| r1-lpft-llrd-fr20 C3 Phonon | 0.780 (-0.001) | 0.733 (+0.003) | 9.4 % (-2.6) vs 12.1 % | 0.3 % / 0.2 % |
| f1-lpft C3 Phonon | 0.753 (-0.005) | 0.714 (+0.002) | 10.7 % (-1.9) vs 12.6 % | 0.7 % / 0.2 % |

Agreement of Phonon's reductions with the natives' majority over the 39 units that have a knowledge alternative:
kappa 0.41-0.51 at normal speed, 0.51-0.56 with the slow voices (Phonon reduces 12-17 of them, natives 16).

**Findings.** (1) Knowledge rules alone are too permissive: they accept reductions natives do not make at that
position and lose learner detection (-0.03 to -0.04 AUC). (2) Letting the app's own British Phonon voices decide
which reductions apply (C3) removes a fifth of natives' false alarms (base: 16.9 % to 13.8 %, intervals below zero
for every recognizer) at unchanged learner detection, close to the human-native oracle (13.1 %): a deployable
correction, since the app already synthesises every sentence with these voices. (3) Phonon is a moderate proxy for
human connected speech (kappa ≈ 0.5); it articulates more carefully than people in places (the /ð/ of « the » after
/s/ in « What's the best book you've read? », which the native speaker drops and Phonon keeps).

## Corrected detection tables (after the adversarial review, 2026-12-12)

These supersede the « Posterior-based detection », « Control: alignment and calibration » and « Combining a
native-fit recognizer with a detector » tables above, which were segment-level (diphthongs counted twice), pooled
only and with 90 % intervals. Now: unit level, pooled and phone-stratified AUC (within each phone type: no
per-phone recalibration can raise it), 95 % intervals from 2000 speaker resamples. Speech Accent Archive, 43 French
L1 speakers, log posterior ratio with the base model's alignment (the control setting); Δ vs base.

| Recognizer | Reliable, pooled | Reliable, phone-stratified | Contrasts, pooled | Contrasts, phone-stratified |
|---|---|---|---|---|
| base | 0.811 | 0.767 | 0.825 | 0.859 |
| r1-head (probe, bf16) | +0.000 [-0.005, +0.004] | **+0.006 [+0.002, +0.010]** | **+0.018 [+0.011, +0.025]** | +0.001 [-0.003, +0.005] |
| f1-head (probe, fp32) | -0.001 [-0.007, +0.004] | **+0.005 [+0.001, +0.009]** | **+0.023 [+0.015, +0.031]** | -0.001 [-0.005, +0.003] |
| r1-lpft-llrd-fr20 (S8) | **-0.017 [-0.022, -0.011]** | -0.005 [-0.012, +0.001] | **+0.009 [+0.001, +0.017]** | -0.005 [-0.013, +0.002] |
| f1-lpft (best native fit) | **-0.046 [-0.059, -0.034]** | **-0.029 [-0.043, -0.015]** | **-0.034 [-0.055, -0.011]** | **-0.057 [-0.082, -0.035]** |
| r1-full-fp32 | **-0.035 [-0.045, -0.024]** | **-0.021 [-0.033, -0.008]** | **-0.031 [-0.048, -0.013]** | **-0.041 [-0.063, -0.020]** |

With each recognizer's own alignment the picture is the same (probes level or better, full adaptations worse in every
metric). Combinations (`saa_ensemble.py`): scoring over whole segments instead of CTC spike frames is far worse for
every recognizer (base 0.720 against 0.811 pooled); with segment scoring, aligning with f1-lpft is neutral (the spike
timing explained part of the cross-alignment loss), with spike scoring it lowers every detector; no mixture beats
the base or the probe in the phone-stratified AUC.

**Corrected conclusion of rounds 1-3 on detection.** Within a phone type, no tested adaptation detects French
learners' errors better than the base model, apart from a small gain of the frozen-backbone linear probes on all
reliable positions (+0.005); their larger gain on the consonant contrasts is a per-phone recalibration (pooled only).
Fitting British natives by adapting the backbone (fp32 LP-FT or full fine-tuning) robustly loses within-phone
detection (-0.02 to -0.06), and the bf16 runs' apparent consonant gains were partly alignment and recalibration.

## External 2025-2026 recognizers, and broad-phone posteriors (Speech Accent Archive, 2026-12-12)

43 French L1 speakers; log posterior ratio, own alignment, unit level; Δ vs base, 95 % speaker bootstrap (2000).
England PER is against the judges' transcriptions; over-normalisation on the French consonant contrasts (greedy).
KoelLabs xlsr-english-01 is excluded from L2-ARCTIC (trained on it) but the Speech Accent Archive is not in its data.

| Recognizer | England PER | Over-norm. contrasts | Reliable, pooled | Reliable, phone-stratified | Contrasts, pooled | Contrasts, phone-stratified |
|---|---|---|---|---|---|---|
| base | 20.1 % | 47.8 % | 0.812 | 0.768 | 0.825 | 0.859 |
| **base-broad** (variants summed) | | | **+0.015 [+0.012, +0.018]** | **+0.020 [+0.012, +0.028]** | -0.000 | +0.000 |
| **KoelLabs xlsr-english-01** | 21.3 % | 49.2 % | **+0.033 [+0.016, +0.053]** | **+0.039 [+0.014, +0.064]** | **+0.054 [+0.031, +0.081]** | -0.022 [-0.052, +0.004] |
| f1-head (our fp32 probe) | 18.4 % | 53.3 % | -0.003 | +0.005 [-0.002, +0.013] | **+0.017** | -0.001 |
| f1-lpft (our best native fit) | 15.3 % | 64.5 % | **-0.045** | **-0.022** | **-0.048** | **-0.056** |
| GBPhone | 16.8 % | 58.8 % | **-0.112** | **-0.050** | **-0.058** | **-0.093** |
| ZIPA-large CR-CTC | 20.0 % | 66.1 % | **-0.128** | **-0.071** | **-0.086** | **-0.131** |
| PhoneticXEUS (broad-grouped: 0.676 / 0.700) | 22.5 % | 76.8 % | **-0.189** | **-0.177** | -0.036 | **-0.115** |
| POWSM-CTC | 42.5 % | 5.5 % | -0.007 | **-0.050** | **-0.161** | **-0.075** |

**Findings.** (1) Summing each phone's variants in the base model's own vocabulary (length and diacritic variants,
`group_broad.py`) raises within-phone detection on all reliable positions by +0.020 with no training: the plain ratio
compared a phone with its own variants. (2) KoelLabs, the base model fine-tuned on about 41 h that include human
transcriptions of accented speech (none French), is the only recognizer that detects French learners' errors better
than the base within phone types (+0.039; +0.019 over base-broad), while fitting British natives no better: human
transcriptions of learner speech, not native fit, are what improve detection. Round 5 tests this with our own
training. (3) The multilingual 2025-2026 recognizers (ZIPA, PhoneticXEUS, POWSM) are worse detectors under this
protocol, even with their variants grouped; POWSM's 42.5 % PER suggests its 20 s windowing or prompting does not suit
these 20-40 s readings, so its row is reported with that caveat.

## Round 7: human-annotated errors at the scoring stage (`learned_scoring.py`, 2026-12-12)

Per-phone logistic regression (Hu et al. 2015) on features of the aligned frames, trained on the consonant errors of
the 18 L2-ARCTIC training learners (43 928 positions), penalty by leave-speakers-out cross-validation; « scalar » =
log posterior ratio, mean log posterior, log duration; « vector » = also the ratio against the recognizer's 64 most
emitted tokens. Phone-stratified AUC, Δ against the plain log posterior ratio of the same recognizer, 95 % speaker
bootstrap. The prompt-disjoint control trains on half of the prompts and tests the held-out learners on the other half
(the held-out learners otherwise read the training learners' sentences).

| Recognizer | Scoring | L2-ARCTIC held-out (6 learners) | same, prompt-disjoint | SAA French, reliable | SAA French, contrasts |
|---|---|---|---|---|---|
| base | plain ratio | 0.789 | 0.791 | 0.767 | 0.859 |
| base | scalar | +0.005 [+0.003, +0.007] | +0.003 [-0.001, +0.006] | +0.003 [-0.002, +0.007] | +0.003 [-0.005, +0.012] |
| base | vector | **+0.044 [+0.021, +0.078]** | **+0.037 [+0.019, +0.065]** | -0.001 [-0.012, +0.010] | -0.007 [-0.025, +0.009] |
| f1-head | plain ratio | 0.781 | 0.782 | 0.772 | 0.857 |
| f1-head | vector | **+0.049 [+0.022, +0.085]** | **+0.044 [+0.023, +0.077]** | -0.002 [-0.013, +0.009] | -0.009 [-0.026, +0.007] |
| r5-lpft-l2a | plain ratio | 0.788 | 0.797 | 0.753 | 0.846 |
| r5-lpft-l2a | vector | **+0.043 [+0.023, +0.067]** | **+0.031 [+0.012, +0.057]** | **+0.015 [+0.006, +0.025]** | **+0.010 [+0.002, +0.019]** |

**Findings.** (1) Learned from human labels, the scoring detects errors of unseen learners of the same corpus much
better within phone types (+0.04), and not by learning where errors fall in the sentences (the prompt-disjoint control
keeps most of it). (2) It does not transfer to the French learners of the Speech Accent Archive (other annotators, an
L1 no training learner has) beyond bringing a weaker recognizer back to the base level (r5-lpft-l2a, below): the
gain is L1-specific or learns the L2-ARCTIC annotators' conventions (flaps, glottal stops against the en-us
reference), which the per-phone breakdown should separate. (3) The round-5 recognizer, trained on the same
human labels, is a worse detector than the base on the Speech Accent Archive with the plain ratio (0.753 against 0.767,
reliable) and no better on the held-out learners (0.788 against 0.789); the learned scoring only brings it back to the
base level. Neither way of using L2-ARCTIC's 2.6 h reproduces what KoelLabs' 41 h give (+0.039 on the Speech Accent
Archive, « External » above).

## Round 8: late fusion of two detectors (`a+b`, 2026-12-12)

Mean of the per-unit log posterior ratios of two recognizers, fixed equal weights, each with its own alignment;
Speech Accent Archive, 43 French learners, phone-stratified AUC, 95 % speaker bootstrap (2000). Broad grouping changes
nothing measurable for KoelLabs (it keeps aspiration, and its 79 tokens' other variants carry little mass). Every
pair tried is in `saa/posterior-fusion.json`. The pair was chosen because both were the best detectors on this same
test set: see « Review of the night's conclusions » below for the selection check.

| Recognizer | Reliable, pooled | Reliable, phone-stratified | Δ vs base | Δ vs KoelLabs | Contrasts, phone-stratified | Δ vs KoelLabs |
|---|---|---|---|---|---|---|
| base | 0.811 | 0.767 | | | 0.859 | |
| base-broad | 0.826 | 0.787 | **+0.020 [+0.012, +0.028]** | -0.019 [-0.040, +0.002] | 0.859 | +0.022 [-0.004, +0.051] |
| KoelLabs | 0.845 | 0.806 | **+0.039 [+0.014, +0.064]** | | 0.836 | |
| koel+base | 0.854 | 0.810 | **+0.043 [+0.027, +0.060]** | | 0.863 | |
| **koel+base-broad** | **0.859** | **0.816** | **+0.049 [+0.032, +0.068]** | **+0.010 [+0.001, +0.020]** | **0.863** | **+0.027 [+0.015, +0.040]** |

**Finding.** The two detectors are complementary: their equal-weight fusion is the best detector of French learners'
errors found so far, better than KoelLabs alone within phone types on all reliable positions and on the consonant
contrasts, where KoelLabs alone was weaker than the base. Its cost is two recognizers of the same size at inference.

## Night of 2026-12-11/12: rounds 2, 3 (first runs), 5, WiSE and MixGoP on the Speech Accent Archive

43 French learners; log posterior ratio, each recognizer's own alignment, unit level; Δ phone-stratified AUC vs base
(0.767 reliable, 0.859 contrasts), 95 % speaker bootstrap (2000). PER: British natives (`asr-val`), England natives
and French learners against the Archive's judges (`saa/eval.json`); over-normalisation on the consonant contrasts.
Full table: `saa/posterior-night.json`.

| Recognizer | asr-val PER | England PER | French PER | Over-norm. contrasts | Reliable, Δ strat. | Contrasts, Δ strat. |
|---|---|---|---|---|---|---|
| f1-head (probe) | 11.9 % | 18.4 % | 23.5 % | 53.3 % | +0.005 [-0.002, +0.013] | -0.001 [-0.011, +0.009] |
| f1-lpft | 5.5 % | 15.3 % | 23.1 % | 64.5 % | **-0.022 [-0.037, -0.008]** | **-0.056 [-0.084, -0.031]** |
| f1-lpft-llrd | 8.0 % | 15.8 % | 22.8 % | 60.6 % | -0.011 [-0.022, +0.001] | **-0.025 [-0.042, -0.008]** |
| *round 2* f1-head-fr20 | 11.9 % | 18.4 % | 23.5 % | 50.6 % | +0.003 [-0.004, +0.012] | +0.000 [-0.009, +0.010] |
| f1-lpft-llrd-fr20 (French replay) | 8.0 % | 15.7 % | 22.4 % | 54.2 % | **-0.015 [-0.025, -0.004]** | **-0.022 [-0.042, -0.005]** |
| f1-lpft-llrd-ml20 (7-language replay) | 8.1 % | 15.7 % | 22.3 % | 59.7 % | **-0.021 [-0.033, -0.011]** | **-0.026 [-0.046, -0.009]** |
| *round 5* r5-head-l2a | 12.8 % | 18.1 % | 22.2 % | 47.6 % | +0.001 [-0.005, +0.008] | +0.002 [-0.004, +0.010] |
| r5-lpft-l2a | 5.6 % | 15.5 % | **21.3 %** | 52.9 % | **-0.015 [-0.030, -0.000]** | -0.013 [-0.031, +0.007] |
| r5-lpft-llrd-l2a | 8.1 % | 16.3 % | 22.0 % | 51.0 % | -0.006 [-0.018, +0.007] | -0.005 [-0.019, +0.009] |
| *round 3 (flawed, see Deviations)* f1-lw-head | 11.1 % | 18.0 % | 23.9 % | 52.9 % | +0.003 [-0.004, +0.011] | -0.005 [-0.015, +0.003] |
| f1-lw-head-l2a | 11.9 % | 17.9 % | 22.0 % | 47.6 % | +0.004 [-0.003, +0.011] | +0.007 [-0.001, +0.017] |
| *WiSE* f1-lpft 0.25 | 14.5 % | 18.2 % | 21.8 % | 52.9 % | -0.002 [-0.008, +0.004] | -0.008 [-0.019, +0.002] |
| f1-lpft 0.5 | 9.8 % | 16.1 % | 21.6 % | 57.9 % | -0.006 [-0.015, +0.004] | **-0.019 [-0.037, -0.004]** |
| f1-lpft 0.75 | 6.2 % | 15.4 % | 22.4 % | 62.0 % | **-0.014 [-0.026, -0.002]** | **-0.035 [-0.055, -0.018]** |
| *MixGoP* best layer (L9 / L12) | | | | | -0.021 / -0.020 (n.s.) | **-0.045 / -0.071** |

**Findings.** (1) *Replay* (round 2): neither French nor seven-language replay keeps within-phone detection when the
backbone adapts; multilingual replay is no better than French (reliable -0.021 against -0.015). (2) *Human-annotated
learner speech in training* (round 5, one seed, preliminary until round 6): r5-lpft-l2a loses less on the consonant
contrasts than f1-lpft at the same native PER (-0.013 against -0.056; 5.6 % against 5.5 %), with less
over-normalisation (52.9 % against 64.5 %) and the lowest PER on French learners (21.3 %); no paired interval is
computed and r5 also differs by its 30 % replay. The comparison with replay on both sides (r5-lpft-llrd-l2a against
f1-lpft-llrd-fr20: -0.005 against -0.022 on the contrasts) points the same way. It does not beat the base within
phone types. (3) *WiSE*: interpolating between the base and f1-lpft traces a monotone front;
at 0.5 the native PER halves against the base (9.8 %) with no significant loss on all reliable positions, but the
contrasts already lose. (4) *MixGoP* (Gaussian mixtures on frozen layers) is below the CTC posteriors at every
layer, significantly at most of them (not at L9 and L12 on all reliable positions), most on the contrasts.

Round 8 on the app's live takes (`live_variants.py`, C0 citation reading; no human annotation, so only the native's
false alarms and the learner/native separation; 53 native and 65 learner takes):

| Recognizer | Native units not best (false alarms) | Learner units not best | Learner vs native AUC |
|---|---|---|---|
| base | 27.0 % | 37.5 % | 0.549 |
| KoelLabs | 27.7 % | 31.4 % | 0.544 |
| koel+base | **25.3 %** | 34.7 % | **0.552** |

These takes do not corroborate the Archive's ranking: on them f1-lpft, the worst Archive detector, has the fewest
native false alarms (19.0 %) and the best separation (0.585), and r1-head (23.2 %, 0.570) also beats the fusion. The
measure rewards fitting the native and separating takes as wholes (an accent score), not finding the wrong phone; a
cut at ratio 0 is not a matched operating point (the learners' rate falls too), and three speakers give no interval.

## Review of the night's conclusions (`saa_compare.py`, second adversarial review, 2026-12-12)

**Two-way bootstrap.** The Speech Accent Archive is one paragraph: intervals that resample only the learners hold for
these 181 units. Resampling the learners and the words together (2000 draws, `saa/compare.json`) widens them; paired
differences of the phone-stratified AUC (point, then 95 % speakers-only, then speakers and words):

| Comparison | Reliable: point | speakers | speakers + words | Contrasts: point | speakers | speakers + words |
|---|---|---|---|---|---|---|
| base-broad − base | +0.020 | [+0.013, +0.028] | **[+0.005, +0.041]** | 0.000 | | |
| KoelLabs − base | +0.039 | [+0.014, +0.064] | [-0.005, +0.087] | -0.023 | [-0.053, +0.003] | [-0.065, +0.022] |
| koel+base-broad − base | +0.049 | [+0.032, +0.068] | **[+0.019, +0.084]** | +0.004 | [-0.013, +0.019] | [-0.021, +0.030] |
| koel+base-broad − KoelLabs | +0.010 | [+0.001, +0.020] | [-0.010, +0.031] | +0.027 | [+0.015, +0.040] | **[+0.005, +0.049]** |
| same, scores standardised on England natives | +0.008 | [-0.004, +0.020] | [-0.018, +0.033] | +0.030 | [+0.014, +0.047] | **[+0.001, +0.056]** |
| f1-head − base | +0.005 | [-0.002, +0.013] | [-0.011, +0.023] | -0.001 | [-0.011, +0.010] | [-0.019, +0.021] |
| f1-lpft − base | -0.022 | [-0.036, -0.008] | [-0.057, +0.014] | -0.056 | [-0.084, -0.031] | **[-0.106, -0.009]** |
| WiSE 0.5 − base | -0.005 | [-0.014, +0.004] | [-0.029, +0.018] | -0.019 | [-0.037, -0.005] | [-0.050, +0.006] |
| r5-lpft-l2a − f1-lpft | +0.007 | [-0.009, +0.024] | [-0.029, +0.043] | +0.044 | [+0.022, +0.068] | **[+0.006, +0.086]** |
| r5-lpft-llrd-l2a − f1-lpft-llrd-fr20 | +0.009 | [-0.003, +0.020] | [-0.012, +0.031] | +0.017 | [-0.001, +0.036] | [-0.011, +0.046] |
| ml20 − fr20 replay | -0.007 | [-0.012, -0.002] | [-0.018, +0.004] | -0.004 | [-0.010, +0.002] | [-0.018, +0.008] |

**Round 8's choice of components.** Choosing the two best single recognizers on a random half of the 43 learners
and testing on the other half (200 splits): the same pair (KoelLabs, base-broad) is chosen every time, and on the
other half the fusion beats the best single recognizer of the first half (KoelLabs) by +0.011 [+0.002, +0.023], in
98.5 % of the splits. The gain over KoelLabs is not an artefact of choosing on the test speakers; whether it holds for
other words is not established (two-way interval above).

**Round 7, per learner.** With the doubtful positions judged by the training learners only (14 730 held-out
positions), the « vector » scoring gains for each of the six held-out learners, with shared and with disjoint prompts
(base: +0.004 to +0.057 and +0.009 to +0.039; sign test p = 0.031, the smallest possible with six); the « scalar »
scoring is not consistent (p = 0.22). Per phone (base, held-out learners pooled, AUC gain with errors/positions),
the gain is broad rather than confined to the en-us flaps and glottal stops: z +0.076 (460/800), ð +0.072
(452/747), t +0.071 (283/1473), p +0.065, n +0.062, l +0.049, d +0.025; it is largest on the phones L2-ARCTIC's
annotators mark wrong most often (z and ð, more than half of their tokens), where the competitor ratios can learn
the typical substitutions (z → s, ð → d). The same substitutions are French learners' errors, yet the scoring does
not improve the Archive's contrasts: the learned weights carry these annotators' or these L1s' realisations.

**What survives.** (1) The fusion of KoelLabs and the base with broad grouping detects French learners' errors better
than the base, robustly to learners, words and the choice of components (+0.048 [+0.019, +0.084]); over KoelLabs
alone it is better on the consonant contrasts and suggestive on all reliable positions. (2) Broad grouping alone is a
robust gain over the plain ratio (+0.018), partly by adopting the judges' length-blind convention. (3) KoelLabs alone
is no longer distinguishable from the base once words are resampled. (4) Fitting British natives by adapting the
backbone loses detection on the consonant contrasts robustly (-0.053), and human-annotated learner speech in
training removes most of that loss (+0.041 [+0.006, +0.086], paired), pending round 6's seeds. (5) Replay source,
WiSE and probes make no difference that survives the two-way bootstrap.

## L2-ARCTIC, all recognizers (night of 2026-12-11/12)

Consonant positions of the canonical reading against the annotators' perceived phones (`l2a/posterior-night.json`,
24 learners of six L1s, 58 577 positions; `l2a/posterior-ABA-ASI-HJK-BWC-EBVS-HQTV.json`, the six held-out learners,
14 649 positions, doubtful positions still judged by all learners in this run). Phone-stratified AUC of the log
posterior ratio, Δ vs base (0.789 both), 95 % speaker bootstrap. The *-l2a recognizers were trained on 18 of the 24
learners: their all-learner rows are contaminated and only the held-out column counts for them.

| Recognizer | All 24 learners | Six held-out learners |
|---|---|---|
| f1-head | -0.009 [-0.013, -0.005] | -0.009 [-0.015, -0.001] |
| f1-lpft | **-0.038 [-0.047, -0.030]** | **-0.041 [-0.059, -0.021]** |
| f1-lpft-llrd / -fr20 / -ml20 | -0.020 / -0.024 / -0.019 | |
| r1-* (bf16) | -0.007 to -0.027 | |
| WiSE 0.25 / 0.5 / 0.75 | -0.006 / -0.014 / -0.025 | |
| r5-head-l2a | (contaminated) | -0.008 [-0.013, +0.001] |
| r5-lpft-l2a | (contaminated: +0.015) | -0.001 [-0.024, +0.018] |
| r5-lpft-llrd-l2a | (contaminated) | -0.004 [-0.021, +0.011] |
| GBPhone / ZIPA / PhoneticXEUS / POWSM | -0.046 / -0.084 / -0.133 / -0.048 | |
| MixGoP, best layers (L6-L12) | -0.020 to -0.023 | |

**Findings.** The second corpus repeats the first: every adaptation to British natives loses within-phone detection
of learners' errors in proportion to how well it fits the natives (f1-lpft -0.038, WiSE monotone), replay changes
little, and the 2025-2026 multilingual recognizers and MixGoP are worse. On learners no recognizer saw, the round-5
recognizer trained with human labels removes the native-fit loss (-0.001 against f1-lpft's -0.041 at the same native
PER) but does not beat the base.

## Round 4 scoring and connected speech for the night's recognizers (`saa/scoring.json`, `saa/variants-all.json`)

**Round 4** (Δ phone-stratified AUC against the same recognizer's plain log posterior ratio, Speech Accent Archive):
scores relative to the England natives or to the eight Phonon renditions lower within-phone detection for every
recognizer that detects well (base, probes, LP-FT, round 5, KoelLabs: -0.008 to -0.060), and help only recognizers
whose plain ratio is poor (ZIPA, PhoneticXEUS). The targeted ratio (against French learners' typical substitutions)
leaves the base and the probes unchanged and gives back part of the native-fit models' loss (f1-lpft +0.015,
f1-lpft-llrd-ml20 +0.015, WiSE 0.75 +0.012 on reliable positions); it never lifts a recognizer above the base.

**Connected speech** (C0 citation forms; C3 plus the knowledge-rule alternatives Phonon's voices choose; C2 the
human-native oracle; native false alarms = the England natives' units scored as errors that the corrected truth does
not count as errors):

| Recognizer | Native false alarms C0 → C3 (C2 oracle) | Learner AUC, phone-stratified C0 → C3 | Phonon-natives agreement (κ, normal / slow) |
|---|---|---|---|
| base | 16.9 % → 13.8 % (13.1 %) | 0.728 → 0.715 | 0.42 / 0.52 |
| f1-head | 12.5 % → 10.8 % (11.8 %) | 0.739 → 0.742 | 0.51 / 0.56 |
| f1-lpft | 12.6 % → 10.7 % (9.9 %) | 0.712 → 0.714 | 0.41 / 0.51 |
| r5-head-l2a | 12.7 % → 10.3 % (10.4 %) | 0.737 → 0.738 | **0.68 / 0.68** |
| r5-lpft-l2a | **9.8 % → 7.2 %** (6.3 %) | 0.721 → 0.723 | 0.41 / 0.56 |
| KoelLabs | 19.7 % → 17.2 % (16.8 %) | 0.740 → 0.715 | 0.02 / -0.04 |

Phonon's choices cut the natives' false alarms by 13-26 % for every recognizer, close to the human oracle, without
changing learner detection within phones (except KoelLabs and the base, -0.013 to -0.025 on this measure). The
round-5 recognizers agree best with the natives on which reductions Phonon makes and have the fewest native false
alarms; KoelLabs' choices on Phonon's voices do not match the natives' at all (κ ≈ 0), so C3 should be derived with
the base or a round-5 recognizer even when KoelLabs scores.

*Corrected 2026-12-12 (recomputed with merged spelling by the article's session, `paper/connected.py`):* « without
changing learner detection » holds for the ranking inside a phone only (base, forms the synthetic voices choose: AUC
+0.007 [-0.014, +0.039]). With limits set on calibration speakers, accepting connected-speech forms also lets learners'
errors through: the base catches 5.4 points fewer of them [-10.5, -1.9] for 4.5 points fewer native sounds flagged
[-7.1, -2.3] with the forms the voices choose, and 9.8 fewer [-16.4, -4.8] for 5.7 fewer [-9.0, -3.0] with every rule. It is a
trade, not a free gain.

**Aspiration** (`saa/aspiration.json`, rerun after a crash on vocabularies without aspirated stops; judges: 56 % of
the England natives' stops aspirated, 26 % of the French learners'): AUC of the aspirated-minus-plain log posterior
for the judges' aspiration, within groups. Every wav2vec2 recognizer of the bench stays at or below chance (base
0.450 [0.39, 0.51], the night's runs 0.385-0.454, the corrected layer-weighted probes 0.451-0.454, KoelLabs 0.451);
only POWSM is marginally above (0.559 [0.495, 0.622]), PhoneticXEUS 0.519. Aspiration remains a blind spot that no
training tried here addresses; an aspiration verdict in the app should not come from these posteriors.

## Broad grouping for the night's recognizers (`saa/posterior-broad.json`, `saa/compare-broad.json`)

Speech Accent Archive, phone-stratified AUC with each recognizer's variants summed (`group_broad.py`); Δ against
base-broad (0.787 reliable, 0.859 contrasts), 95 % speaker bootstrap.

| Recognizer (broad) | Reliable | Δ vs base-broad | Contrasts | Δ vs base-broad |
|---|---|---|---|---|
| f1-head | 0.787 | -0.001 [-0.007, +0.007] | 0.857 | -0.001 |
| f1-lw-head-l2a (probe, L2-ARCTIC replay) | 0.793 | +0.006 [-0.001, +0.012] | 0.866 | +0.007 [-0.001, +0.017] |
| r5-head-l2a | 0.791 | +0.004 [-0.001, +0.010] | 0.860 | +0.001 |
| r5-lpft-l2a | 0.775 | -0.012 [-0.026, +0.002] | 0.846 | -0.013 |
| f1-lpft-llrd-fr20 / -ml20 | 0.765 / 0.757 | **-0.022 / -0.030** | 0.837 / 0.833 | **-0.022 / -0.026** |
| KoelLabs | 0.806 | +0.019 [-0.002, +0.040] | 0.836 | -0.022 [-0.051, +0.004] |

Grouping adds about +0.02 on reliable positions to every recognizer of the base's vocabulary (r5-lpft-l2a 0.753 →
0.775) and nothing on the contrasts (no variants there); the ranking is unchanged. With these broad versions among the
candidates, round 8's selection check (choose the best pair on half of the learners, test on the other half, 200
splits) chooses KoelLabs with a base-family broad recognizer in 90 % of the splits (with f1-lw-head-l2a-broad 133
times, r5-head-l2a-broad 31, base-broad 9), and the fusion beats the first half's best single recognizer on the
second half by +0.014 [0.000, +0.032] (97.5 % of splits). Which base-family member is fused matters little; the
untrained base-broad is the simplest.

## Round 3 corrected: layer-weighted probes that learn their mixture (`f1-lw2-*`)

Uniform initial mixing weights, mixing learning rate 100 × the head's, 5 epochs (`queue_morning.sh`). The learned
weights now move: f1-lw2-head puts 0.60 on layer 21, 0.19 on 24, 0.10 on 23, 0.04 on 22 and little elsewhere. Native
PER 11.3 % (f1-lw2-head) and 11.6 % (with L2-ARCTIC replay), against 11.1 % for the 5-epoch plain probe (f1-lw-head,
the right control) and 11.9 % for f1-head (3 epochs). Speech Accent Archive, phone-stratified AUC, Δ vs base:

| Recognizer | Reliable | Contrasts |
|---|---|---|
| f1-head | +0.005 [-0.002, +0.013] | -0.001 [-0.011, +0.009] |
| f1-lw-head (mixture frozen on the last layer) | +0.003 [-0.004, +0.011] | -0.005 [-0.015, +0.003] |
| f1-lw2-head (learned mixture) | +0.004 [-0.004, +0.012] | -0.007 [-0.018, +0.004] |
| f1-lw2-head-l2a (learned mixture, L2-ARCTIC replay) | +0.008 [+0.000, +0.016] | +0.005 [-0.004, +0.019] |

**Finding.** Letting the output layer read lower layers changes nothing measurable: the probe prefers layer 21 to the
last one but detects French learners' errors no better (speaker-only intervals; the two-way bootstrap would be wider
still). Round 3's question is answered negatively.

## Round 6: three seeds of the round-5 comparison (`saa/seeds.json`)

Head stage then LP-FT, fp32, 8 epochs, seeds 0-2 for both recipes (best in-training native val PER: f1-lpft 5.65 /
5.64 / 5.59 %, r5-lpft-l2a 5.72 / 5.82 / 5.78 %). Speech Accent Archive, phone-stratified AUC; mean over seeds of the paired
difference, 95 % bootstrap over learners, then over learners and words (same draws for every seed).

| Comparison | Per seed | Mean | Learners | Learners + words |
|---|---|---|---|---|
| contrasts: r5-lpft-l2a − f1-lpft | +0.044 / +0.035 / +0.029 | **+0.036** | **[+0.015, +0.058]** | [-0.002, +0.077] |
| contrasts: f1-lpft − base | -0.056 / -0.049 / -0.048 | **-0.051** | **[-0.076, -0.028]** | **[-0.100, -0.007]** |
| contrasts: r5-lpft-l2a − base | -0.012 / -0.015 / -0.019 | -0.015 | [-0.036, +0.003] | [-0.049, +0.016] |
| reliable: r5-lpft-l2a − f1-lpft | +0.007 / +0.003 / +0.003 | +0.005 | [-0.011, +0.020] | [-0.031, +0.039] |
| reliable: f1-lpft − base | -0.022 / -0.020 / -0.023 | -0.022 | **[-0.034, -0.008]** | [-0.055, +0.013] |
| reliable: r5-lpft-l2a − base | -0.015 / -0.017 / -0.020 | -0.017 | **[-0.033, -0.003]** | [-0.058, +0.017] |

**Finding.** The criterion fixed before the runs (§4.6: the mean over three seeds with a learner-bootstrap interval
excluding zero) is met: human-annotated learner speech in training keeps +0.036 of consonant-contrast detection that
native-only fine-tuning loses. The seed-0 run overstated it (+0.044 against +0.029-0.035), and with the paragraph's
words resampled as well the interval just touches zero. The loss from native-only fine-tuning itself is robust across
seeds, learners and words (-0.051). Neither recipe beats the base.

Round 6 on the six held-out L2-ARCTIC learners (doubtful positions judged by the training learners, 14 730 positions;
`l2a/posterior-ABA-ASI-HJK-BWC-EBVS-HQTV-seeds.json`), phone-stratified Δ vs base (0.790): f1-lpft -0.041 / -0.039 /
-0.040 over the three seeds, r5-lpft-l2a -0.001 / +0.001 / +0.001. On learners no recognizer saw, the human labels
remove the native-fit loss at every seed. On the Speech Accent Archive with broad grouping (`saa/posterior-seeds.json`),
r5-lpft-l2a-broad is +0.004 to +0.008 above the plain base and below base-broad (+0.020); f1-lpft-broad -0.015 to
-0.018. Native PER (`asr/per_eval-morning.json`): f1-lpft 5.50 / 5.48 / 5.42 %, r5-lpft-l2a 5.57 / 5.56 / 5.59 %.

## Round 9: fusion at the frame level fails (`fuse_posteriors.py`, `saa/posterior-r9.json`, `-r9b.json`)

KoelLabs' posteriors mapped onto base-broad's vocabulary (every token maps) and averaged frame by frame, then scored
with one alignment. Speech Accent Archive, phone-stratified AUC, Δ vs base-broad (0.787 reliable, 0.859 contrasts):

| Fusion | Reliable | Contrasts |
|---|---|---|
| round 8, per-unit scores, each recognizer's own alignment | **0.816, +0.029 [+0.016, +0.044]** | 0.863, +0.004 |
| frame level, log-linear (pre-registered) | 0.778, -0.009 [-0.027, +0.011] | 0.839, **-0.020** |
| frame level, arithmetic (added after the log-linear one lost) | 0.759, **-0.028** | 0.816, **-0.042** |

**Finding.** The pre-registered criterion fails: frame-level fusion loses round 8's gain and falls below base-broad.
The two recognizers' CTC spikes do not fall on the same frames, so any frame-wise average blurs both; the gain of
round 8 comes from scoring each recognizer at its own spikes. Round 10 (distilling the frame-level fusion into one
model) was conditional on round 9 and is not run: a student trained on these targets would learn a worse detector.
Keeping the fusion's gain needs both recognizers at inference (or a student trained on per-unit scores, a different
design not tested).

## Round 11: human-perceived phones only, no G2P-labelled natives (`saa/posterior-r11.json`)

Trained on the perceived phones of the 18 L2-ARCTIC training learners alone (2.59 h; `finetune.py --no-native`),
head 10 epochs then LP-FT 8 epochs, checkpoints on the L2-ARCTIC validation utterances (PER 34.6 % base → 23.9 %
head → 19.1 % LP-FT; British natives' PER rises to 29.4 %, the labels being American-reference perceived phones).

| Recognizer | England PER | French PER | Over-norm. contrasts | SAA reliable, Δ vs base | SAA contrasts, Δ vs base | L2-ARCTIC held-out, Δ vs base |
|---|---|---|---|---|---|---|
| base | 20.1 % | 22.6 % | 47.8 % | (0.767) | (0.859) | (0.790) |
| r11-head-l2a-only | 24.7 % | 23.9 % | 37.4 % | -0.003 [-0.011, +0.006] | -0.000 [-0.008, +0.008] | -0.006 [-0.014, +0.005] |
| r11-lpft-l2a-only | 22.8 % | 22.1 % | **36.9 %** | -0.014 [-0.029, +0.002] | -0.001 [-0.017, +0.016] | +0.013 [-0.004, +0.035] |
| r5-lpft-l2a (natives + L2-ARCTIC) | 15.5 % | 21.3 % | 52.9 % | **-0.015** | -0.013 | -0.001 |
| r11-head-l2a-only, broad | | | | +0.023 (base-broad +0.020) | | |
| r11-lpft-l2a-only, broad | | | | +0.015 (base-broad +0.020) | | |

**Finding.** The hypothesis fails: without G2P labels the recognizer does not detect French learners' errors better
than the base. It confirms the mechanism, though: dropping the natives' citation-form labels removes the
consonant-contrast loss entirely (-0.001 against r5's -0.013 and f1-lpft's -0.051) and gives the least
over-normalisation of any recognizer measured (36.9 % against the base's 47.8 %). 2.6 hours of human transcriptions
are enough to stop the damage, not to add detection; KoelLabs' advantage would need its far larger human-transcribed
corpus (41 h, natives included), or comes from data we cannot rule out (Speech Accent Archive).

## Round 12: more human labels, but nearly canonical ones (`saa/posterior-r12.json`)

speechocean762 (4 527 training sentences, 4.83 h) joined to L2-ARCTIC's 18 learners (7.42 h in all), round 11's
recipe. Validation PER on the human-labelled utterances 37.7 % → 17.8 % (round 11: 19.1 %).

| Recognizer | England PER | French PER | Over-norm. contrasts | SAA reliable, Δ vs base | SAA contrasts, Δ vs base | L2-ARCTIC held-out |
|---|---|---|---|---|---|---|
| r11-lpft (L2-ARCTIC only, 2.6 h) | 22.8 % | 22.1 % | **36.9 %** | -0.014 | -0.001 | +0.013 |
| r12-head (7.4 h) | 22.8 % | 22.9 % | 44.4 % | -0.003 [-0.014, +0.005] | -0.009 | -0.012 |
| r12-lpft (7.4 h) | 21.6 % | 22.5 % | 56.7 % | **-0.023 [-0.041, -0.007]** | **-0.026 [-0.051, -0.004]** | +0.004 |
| r12-head, broad | | | | +0.014 (base-broad +0.020) | | |

**Finding.** The hypothesis fails, and the reason sharpens round 11's: speechocean762's experts marked only clear
mispronunciations, so only 3.6 % of its 94 445 phones differ from the dictionary form (L2-ARCTIC's free perceived
transcriptions: about 15 % of consonants). Its labels are nearly G2P labels, and adding them brings
over-normalisation back (36.9 % → 56.7 %) with the detection loss of the native-fit models. What reduces
over-normalisation is labels that transcribe what was said, not the amount of human-checked data; the next step
needs narrow perceived transcriptions (L2-ARCTIC-like, Buckeye, TIMIT) or a teacher trained only on them.

## Test A: over-normalisation and sentence context (`windowed_logits.py`, `saa/eval-testA.json`, `saa/posterior-testA.json`)

Outputs computed with a limited view (each frame from the centre of a W-second window run alone; frame counts
identical to the full outputs). French learners of the Speech Accent Archive; over-normalisation and faithfulness on
the consonant contrasts (greedy decoding), phone-stratified AUC (Δ vs the full-context base, 95 % speaker bootstrap).

| View | Recognizer | French PER | Over-norm. contrasts | Faithful contrasts | AUC reliable | AUC contrasts |
|---|---|---|---|---|---|---|
| whole utterance | base | 22.6 % | 47.8 % | 36.9 % | 0.767 | 0.859 |
| | f1-lpft | 23.1 % | 64.5 % | 20.3 % | 0.745 | 0.802 |
| 2 s | base / f1-lpft | 23.6 / 24.8 % | 42.8 / 57.6 % | 39.6 / 24.4 % | 0.781 / 0.742 | 0.842 / 0.792 |
| 1 s | base / f1-lpft | 25.6 / 26.6 % | 36.9 / 54.7 % | 38.7 / 23.5 % | 0.786 / 0.756 | 0.836 / 0.801 |
| 0.5 s | base / f1-lpft | 31.5 / 32.1 % | 22.6 / 33.9 % | 46.2 / 31.0 % | 0.770 / 0.774 | 0.795 / 0.791 |
| 0.3 s | base / f1-lpft | 40.5 / 40.0 % | 9.3 / 13.4 % | 43.0 / 33.3 % | 0.741 / 0.745 | 0.782 / 0.771 |

**Findings.** (1) Context drives part of the over-normalisation: as the view shrinks both recognizers normalise less
and transcribe more of the learners' deviations as they were heard (base faithful 36.9 % → 46.2 % at 0.5 s), although
their PER rises (they were trained on whole utterances). (2) The prediction holds: the native-fit recognizer's extra
damage lives in context beyond half a second; at 0.5 s its detection gap to the base closes (contrasts -0.004,
reliable +0.004, against -0.057 and -0.022 with the whole utterance). (3) Windowing at inference is no free gain:
detection on the contrasts falls for both (0.859 → 0.795 at 0.5 s); the base gains on all reliable positions at 1 s
(+0.019 [-0.000, +0.038]) but loses on the contrasts. The test supports training with a short view (local attention)
rather than restricting the view at inference.

## Test B: frozen w2v-BERT 2.0 with a CTC probe on British G2P labels (`ssl_probe.py`, `saa/posterior-testB.json`)

Backbone frozen (600M parameters, 4.5M hours unlabelled); probe = learned weighting of its 25 hidden states
(0.37 on layer 15 at the end, the rest spread over layers 3-16), layer norm, linear layer, trained 6 epochs from
scratch on the same 7.27 h of British natives and G2P labels as f1-head. No human annotation.

| Recognizer | asr-val PER | England PER | French PER | Over-norm. / faithful contrasts | SAA reliable, Δ vs base | SAA contrasts, Δ vs base | L2-ARCTIC held-out, Δ vs base |
|---|---|---|---|---|---|---|---|
| base | 19.1 % | 20.1 % | 22.6 % | 47.8 / 36.9 % | (0.767) | (0.859) | (0.790) |
| f1-head (probe on the base) | 11.9 % | 18.4 % | 23.5 % | 53.3 / 32.6 % | +0.005 [-0.002, +0.013] | -0.001 [-0.011, +0.009] | -0.009 [-0.015, -0.002] |
| w2vbert-probe | 16.7 % | 28.9 % | 36.8 % | 45.6 / 21.2 % | -0.013 [-0.037, +0.011] | **-0.063 [-0.094, -0.035]** | +0.009 [-0.019, +0.039] |

**Finding.** The hypothesis is not supported at this scale: the probe reads the British validation speakers better
than the base but degrades on the Speech Accent Archive (other recording conditions, a paragraph, foreign accents),
and loses detection on the consonant contrasts. Its lower over-normalisation comes with lower faithfulness: it
mishears more, rather than hearing the learners better. The confound is the probe's supervision: 7 h of one domain
and a linear layer from scratch, against the base's hundreds of hours of multilingual CommonVoice phonemizations. The
test says nothing against a frozen self-supervised backbone whose probe sees far more and more varied G2P speech.

## Test C: native fine-tuning with a bounded view (`saa/posterior-testC.json`, `saa/eval-testC.json`)

f1-lpft's recipe with the encoder limited to independent blocks of 0.5 s or 1 s (`bounded_context.py`), read at the
centre of windows of the same length. Best British validation PER (block evaluation): 12.9 % (0.5 s), 9.7 % (1 s),
against f1-lpft's 5.6 %.

| Recognizer (view) | England PER | French PER | Over-norm. / faithful contrasts | SAA reliable, Δ vs base | SAA contrasts, Δ vs base | L2-ARCTIC held-out, Δ vs base |
|---|---|---|---|---|---|---|
| base (whole) | 20.1 % | 22.6 % | 47.8 / 36.9 % | (0.767) | (0.859) | (0.790) |
| base (0.5 s window) | 33.8 % | 31.5 % | **22.6 / 46.2 %** | +0.003 | -0.065 | |
| f1-lpft (whole) | 15.3 % | 23.1 % | 64.5 / 20.3 % | -0.022 | -0.056 | -0.041 |
| c1-lpft, trained and read at 0.5 s | 21.0 % | 36.9 % | 53.8 / 21.4 % | -0.007 [-0.023, +0.010] | **-0.073 [-0.101, -0.045]** | -0.019 [-0.044, +0.013] |
| c1-lpft, trained and read at 1 s | 17.8 % | 29.6 % | 61.1 / 18.7 % | **-0.022 [-0.042, -0.001]** | **-0.060 [-0.087, -0.035]** | -0.026 [-0.047, -0.001] |

**Finding.** The prediction fails: trained with half a second of speech, native fine-tuning still over-normalises
(53.8 %, against the base's 22.6 % read through the same window) and detects French learners' consonant errors no
better than f1-lpft, below the base. Test A had shown that f1-lpft's extra damage needs its long view; Test C shows
that when the long view is denied, training on British G2P labels finds the same shortcut within half a second (about
six phones, most short words). Sentence context (about
six phones, most short words). *Corrected after the third review:* against the base read through the same window, its
contrast loss is -0.010 [-0.052, +0.037] at 0.5 s and -0.037 [-0.081, +0.005] at 1 s; test C therefore does not rule
context out, it shows that bounding the view does not bring the detection back. The labels remain the more likely
cause: G2P citation forms assign the dictionary phone to whatever the native said (round 11's perceived phones
removed the loss, round 12's near-canonical ones brought it back). A remedy must change the labels, not the view.

## Test G: aspiration from voice onset time (`vot.py`, `saa/vot.json`)

**The measurement.** A first version (periodicity of the low band) fired on aspiration noise: natives' median came out
at 28 ms. It was corrected and validated on a contrast known from English phonology, without the judges' marks: in
the British training natives, utterance-initial /p t k/ before a vowel (aspirated, n = 461) measure 61 ms, after /s/
(unaspirated, n = 44) 26 ms, AUC 0.915.

**On the Speech Accent Archive** (397 stops of please, call, peas, plastic, toy, kids, train): natives' median 57 ms,
French learners' 45 ms (natives longer, AUC 0.576). Against the judges' aspiration marks the VOT is at chance: 0.542
[0.489, 0.597] within groups, 0.425 for the England natives, whose stops marked aspirated are no longer than the
unmarked ones (54 against 60 ms); only « toy » agrees (0.81). KILL by the pre-registered rule (< 0.65). *Corrected
after the third review:* part of that comes from pooling words the judges mark very differently (natives' « please »
13 of 14, « kids » 0 of 14); within words the VOT follows the marks weakly, 0.596 [0.521, 0.682], and 0.637 [0.560,
0.722] for stops before a vowel. The marks are noisy and word-dependent rather than contradicted. The measurement
itself misses some natives (20 % of their target stops under 20 ms, half of « plastic »): it is validated for stops
before a vowel, not in clusters (pl, tr), and the pre-registered physical check, natives clearly longer than the French
learners, was weak (0.576).

**Correction to the aspiration results (§6.3, « Aspiration » above).** AUCs near or below 0.5 against those marks do
not show that recognizers are deaf to aspiration. Against the measured VOT (score log p(Cʰ) − log p(C); AUC for a VOT
above 35 ms, Spearman for natives / French): PhoneticXEUS 0.69, ρ 0.27 / 0.32; base 0.57, 0.21 / 0.14; POWSM 0.57;
the British fine-tunings 0.47-0.53; KoelLabs 0.44. The multilingual recognizer trained on languages where aspiration
distinguishes words hears it partly; the wav2vec2 family hardly does, and training on English labels lowers what
little the base has. An aspiration verdict could be built on the measured VOT for stops before a vowel.

## Test D: learner errors made out of real British speech (`saa/posterior-testD.json`, `saa/compare-testD.json`)

d1-lpft-synth: f1-lpft's recipe, data and labels, with half of each epoch from the same British speech where about
9 900 sounds were replaced by another sound of the same speaker and labelled as what was put there, and 6 200 by the
same sound (`synth_errors.py`). No human annotation, British voices only. Best British validation PER 4.74 %
(f1-lpft 5.65 %).

| Recognizer | England PER | French PER | Over-norm. / faithful contrasts | SAA reliable | SAA contrasts | L2-ARCTIC held-out |
|---|---|---|---|---|---|---|
| base | 20.1 % | 22.6 % | 47.8 / 36.9 % | 0.767 | 0.859 | 0.790 |
| f1-lpft | 15.3 % | 23.1 % | 64.5 / 20.3 % | 0.745 | 0.802 | 0.750 |
| **d1-lpft-synth** | 15.7 % | 22.6 % | 55.1 / 29.4 % | **0.781** | **0.844** | 0.766 |

Paired differences of the phone-stratified AUC, resampling learners and words together: d1 − f1-lpft **+0.036
[+0.009, +0.065]** on all reliable positions, **+0.041 [+0.005, +0.082]** on the contrasts; d1 − base +0.014
[-0.024, +0.050] and -0.015 [-0.055, +0.029]. On the six held-out L2-ARCTIC learners (other L1s) d1 recovers part of
the loss (-0.026 [-0.043, -0.006] against the base, f1-lpft -0.041). On the live takes it keeps f1-lpft's low rate of
native false alarms (19.2 %) with the best learner/native separation so far (0.594).

**Finding.** The pre-registered prediction holds: the first recipe of this project that reads British natives far
better than the base (4.7 % against 19.1 %) without losing detection of French learners' errors, with no annotation.
It does with synthetic contradictions what round 5 did with human transcriptions (+0.036 on the contrasts), and
beyond it on all reliable positions (round 5 +0.005). Broad grouping adds nothing to it: its labels already use one
symbol per sound. It does not beat the base: the scaling question (more speech, more varied errors) is open.

## Test H: a frozen text-to-speech model as judge of single consonants (`saa/tts_counterfactual.json`)

Matcha-TTS (VCTK, 109 voices, phoneme input, 21M parameters), velocity error under the expected consonant against
the 20 others, noise level t = 0.2 chosen on British natives (the expected consonant beats 85.8 % of the others
there). KILL by the pre-registered rule: alone 0.582 on the French contrasts and 0.575 on the reliable consonants
(base 0.859 / 0.839 at the same positions), 0.548 on the held-out L2-ARCTIC learners; fused with base-broad
(standardised on natives) -0.016 [-0.043, +0.011] on the contrasts, with KoelLabs + base-broad -0.003. At correctly
produced consonants of England natives it still prefers another consonant 72 % of the time. Liu (2026) reports r =
0.58-0.63 with human scores for whole utterances with much larger TTS models; at the single consonant, with this small
one, the difference between two texts is mostly noise. Not evidence against larger phoneme-conditioned TTS models.

## Operating point: errors caught at 5 % of natives flagged (`operating_point.py`, `saa/operating.json`)

The phone-stratified AUC compares learners' wrong sounds with learners' right ones; it never looks at natives. The
app must not flag natives. With each recognizer's threshold set so that 5 % of the England natives' correct units are
flagged (« matched »), and, as the app would do, with per-phone thresholds from other British natives (OpenSLR 83
validation speakers), on the Archive's reliable units (95 % bootstrap over learners and natives):

| Recognizer | Errors caught, matched | Learners' right units flagged | Errors caught, per-phone thresholds | Right units flagged | Natives flagged |
|---|---|---|---|---|---|
| base | 34.4 % [27, 42] | 5.7 % | 47.0 % | 10.2 % | 6.2 % |
| KoelLabs | 17.9 % [15, 23] | 4.7 % | 34.5 % | 6.6 % | 5.7 % |
| koel+base-broad (round 8's best AUC) | **24.0 %** [19, 29] | 4.2 % | | | |
| f1-lpft | 45.3 % [39, 52] | 8.6 % | 45.6 % | 10.9 % | 6.1 % |
| **d1-lpft-synth (test D)** | **57.9 %** [50, 64] | 11.1 % | **58.0 %** | 12.8 % | 6.6 % |
| d1+base-broad | 53.1 % [45, 61] | 8.2 % | | | |
| r5-lpft-l2a (human labels) | 63.4 % [56, 69] | 21.2 % | 68.2 % | 23.8 % | 7.1 % |
| r11-lpft-l2a-only | 17.4 % | 6.4 % | 35.7 % | 7.3 % | 6.0 % |

Paired differences from the base, matched: d1 **+23 points [+18, +28]** (contrasts +10 [+2, +22]), r5 +29 [+23, +34]
(but a fifth of the learners' correct units are flagged too), f1-lpft +11 [+6, +16], koel+base-broad **-11 [-16,
-5]**, KoelLabs -16 [-23, -9].

**Correction to round 8.** The KoelLabs fusion ranks learners' sounds best but scores British natives badly (its
training speech is mostly American), so a threshold that spares natives leaves it blind: it is the wrong choice for
an app that must accept a native. On that criterion the best single recognizer without annotation is
**d1-lpft-synth**. Both measures are kept from here on: the AUC (what the recognizer hears within a learner's speech)
and the errors caught at 5 % of natives flagged (what the app can show).

## Test E: retrieval without training or annotation (`retrieval.py`, `saa/retrieval.json`)

Frozen w2v-BERT 2.0, 10 nearest neighbours per phone; pools of 209 807 British and 210 563 French native phones
aligned automatically, 74 154 learner phones with L2-ARCTIC's human labels. Phone-stratified AUC, margin score:

| Pool (layer 15, centred) | SAA reliable | SAA contrasts | L2-ARCTIC held-out |
|---|---|---|---|
| base (reference, trained) | 0.767 | 0.859 | 0.790 |
| **British + French (primary, no annotation)** | 0.756 | 0.785 | 0.735 |
| British only | 0.738 | 0.785 | 0.727 |
| British + French + L2-ARCTIC (human) | 0.756 | 0.786 | 0.740 |
| L2-ARCTIC only (PER-MDD's setting) | — | 0.733 | 0.720 |

Layers 10 and 20, or raw instead of centred embeddings, change it by at most 0.008; the paper's neighbour vote is
below the margin everywhere. Two-way intervals of the primary score: against the base -0.013 [-0.068, +0.044]
(reliable), **-0.073 [-0.131, -0.021]** (contrasts); against base-broad -0.032 and -0.074. The prediction fails.

*(The British pool held the Archive's paragraph, §4.23: the scores above are, if anything, too high; the base scores
0.848 at the positions retrieval could score.)*

**Findings.** Without any training a frozen self-supervised model comes near the base on all reliable positions but
not on French learners' consonants. Opening the inventory to French speech helps (0.738 → 0.756). Human labels of
learner speech add nothing to an unannotated pool, and PER-MDD's own setting ranks learner errors below a plain
posterior ratio on its own corpus (0.720 against 0.790, other speakers): its F1 measures decisions at one threshold
under a protocol that ignores insertions.

## Test F stopped before training: the native labels are already right (`variant_labels.py`)

Relabelling the 226 016 phones of the British training natives with what the base model hears changes 0.4 % of them
with the connected-speech rules and 2.2 % with any sound it hears clearly, a quarter of those a notation difference
(ɒ written ɔ, 1 114). The reason was missed when the test was designed: these labels are the app's British reading,
whose weak forms and variants were already chosen on the base model's outputs (METHODOLOGY.md §3.3). Training on
nearly identical labels could not answer the question, so neither run was trained.

**What it says about the cause.** « The labels cause over-normalisation » cannot mean that they misdescribe the
natives. They describe them well, and *never contradict the dictionary*: in training, the word always predicts the
sound, so nothing rewards listening when the two disagree. What removes the loss are examples where they disagree:
human transcriptions of learners (rounds 5, 11) or spliced ones (test D); human labels that rarely disagree bring it
back (round 12, 3.6 % of phones).

## Round K, first seed, and round L's dose (2026-12-12, `saa/core.json`, `core/dev.json`)

Clean data and scoring (METHODOLOGY.md §4.23). AUC phone-stratified; « caught » and « right flagged »: learners' errors
caught and right units flagged with per-phone thresholds at 5 % of calibration natives; last column, errors caught when
5 % of the learners' right units are flagged.

| Recognizer | Seeds | British PER, unseen sentences | Archive, reliable | contrasts | L2-ARCTIC | caught | right flagged | caught at 5 % |
|---|---|---|---|---|---|---|---|---|
| base | 1 | 19.6 % | 0.784 | 0.850 | 0.787 | 0.470 | 0.076 | 0.412 |
| KoelLabs | 1 | | 0.807 | 0.836 | trained on it | 0.393 | 0.072 | 0.318 |
| KoelLabs + base | 1 | | 0.815 | 0.860 | trained on it | 0.459 | 0.073 | 0.394 |
| neutral, 10.9 h | 2 | 6.3, 6.4 % | 0.757 | 0.810 | 0.747 | 0.488 | 0.121 | 0.324 |
| synth, 10.9 h | 1 | 6.5 % | 0.783 | 0.848 | 0.768 | 0.540 | 0.133 | 0.362 |
| wide, 10.9 h | 1 | 6.6 % | 0.772 | 0.825 | 0.765 | 0.518 | 0.125 | 0.348 |
| synth, 4-bit (as shipped) | 1 | | 0.781 | 0.844 | 0.772 | 0.532 | 0.130 | 0.354 |

P1 holds on L2-ARCTIC in the first seed (neutral − base -0.039 [-0.050, -0.027]) and not on the Archive (-0.029 [-0.066,
+0.006]). P2 holds on both (synth − neutral +0.028 [+0.007, +0.050], +0.020 [+0.013, +0.028]), P3 on both against neutral
(+0.017 [+0.000, +0.036], +0.017 [+0.010, +0.023]). No arm beats the base: synth − base -0.001 [-0.036, +0.030] and -0.019
[-0.030, -0.006]. Intervals with one seed do not carry the seeds' variance; the other seeds decide.

Round L1, development set (709 errors, 125 speakers): base 0.898, wide 7 % 0.889, 25 % in half of the audio 0.891, 25 %
in nine tenths 0.889, every interval against the base across zero. The predicted rise with the dose does not appear.

The 4-bit export (`export_app.py`, 241 MB against 1.26 GB) costs nothing measurable: -0.002 [-0.016, +0.012] on the
Archive, +0.004 [+0.001, +0.007] on L2-ARCTIC, -0.7 points [-3.7, +2.0] of errors caught.

## Round L2: an encoder trained for ASR (development set 2026-12-12, then the tests, seed 0)

Development AUC: self-supervised encoder 0.878, the same encoder after English ASR training 0.905, base 0.898: the
predicted order, and the first arm above the base there (+0.006 [-0.014, +0.027]). On the tests it is not: Archive 0.777
(-0.007 [-0.053, +0.038]), contrasts 0.801 (-0.049 [-0.100, +0.007]), L2-ARCTIC 0.741 (-0.046 [-0.064, -0.029]). Its British
PER on unseen sentences is the lowest of all, 4.97 %: better at native speech, worse at learners', again. Development set and
tests disagree on the order of the arms, so 709 consonant errors of Mandarin speakers are too weak a guide to choose on.
By §4.24's rule no recipe is claimed better than the base.

## The application's own verdict against the human transcriptions (`app_verdict.py`, `app_levels.py`, `verdict_mix.py`)

The app's value (comparison with four native voices, averaged with its GOPT-style head) for each sound of the
Archive's paragraph, one limit for every sound; four England natives are the references, ten are judged.

| Verdict | AUC, reliable | contrasts | caught at 5 % of these natives | right flagged there |
|---|---|---|---|---|
| base 4-bit, comparison and head (shipped) | 0.692 | 0.736 | 0.433 | 0.118 |
| synth 4-bit, comparison and its own head | 0.697 | 0.680 | 0.404 | 0.116 |
| base, comparison alone | 0.681 | 0.728 | 0.407 | 0.114 |
| base, head alone | 0.596 | 0.581 | 0.357 | 0.088 |

The plain posterior ratio ranks the sounds better (0.784) with a limit per sound. Added to the app's value on a native
scale, equal weights fixed before looking (`verdict_mix.py`): errors caught when 5 % of the learners' right sounds are
flagged 0.378 against 0.319 (+0.059 [+0.022, +0.112]), at 10 % 0.518 against 0.409 (+0.110 [+0.048, +0.178]), at 1 % no gain
(+0.017 [-0.010, +0.043]). On the app's live takes, at its own strict levels, it flags fewer of the learner's sounds at
the same native rate (0.90 against 1.61 per sentence, 90 % of the difference -0.88 to -0.04): not adopted (`app-rarity/`).
One native and one learner there, no label; the two findings are compatible, the gain lies where the app does not go.

The 4-bit base model the application ships (`app-base`) loses nothing either against full precision: Archive 0.789 against 0.784
(+0.005 [-0.007, +0.018]), contrasts +0.002 [-0.014, +0.021], L2-ARCTIC +0.002 [-0.001, +0.006], errors caught +0.6 points
[-1.7, +3.1]. The ASR-trained encoder's second seed confirms the first: L2-ARCTIC -0.047 [-0.065, -0.029] over two seeds.

## Round K with two seeds, round L's choice with three (2026-12-12, 19:30; `saa/core.json`)

Replaces the one-seed table above until round K's third seed.

| Arm, 10.9 h | Seeds | Archive, reliable | contrasts | L2-ARCTIC | caught | right flagged | caught at 5 % |
|---|---|---|---|---|---|---|---|
| base | 1 | 0.784 | 0.850 | 0.787 | 0.470 | 0.076 | 0.412 |
| neutral | 2 | 0.757 | 0.810 | 0.747 | 0.488 | 0.121 | 0.324 |
| synth | 2 | 0.782 | 0.848 | 0.767 | 0.537 | 0.132 | 0.367 |
| wide | 2 | 0.771 | 0.822 | 0.765 | 0.506 | 0.124 | 0.348 |
| ASR encoder, wide 25 % | 3 | 0.774 | 0.789 | 0.740 | 0.448 | 0.160 | 0.272 |

- P1, neutral − base: L2-ARCTIC -0.040 [-0.050, -0.028], holds; contrasts -0.040 [-0.088, +0.009], does not.
- P2, synth − neutral: reliable +0.025 [+0.003, +0.048], contrasts +0.038 [+0.003, +0.078], L2-ARCTIC +0.020 [+0.013, +0.029]: holds on
  both corpora.
- P3, wide − neutral: L2-ARCTIC +0.018 [+0.011, +0.024], holds; Archive +0.013 [-0.004, +0.033], no longer. Wide − synth on
  L2-ARCTIC -0.003 [-0.010, +0.004]: the predicted advantage is not there.
- Round L's choice, three seeds: above the base on the development set every time (0.905, 0.909, 0.909 against 0.898, each interval
  across zero), below it on both tests: contrasts -0.061 [-0.114, -0.001], L2-ARCTIC -0.046 [-0.065, -0.029]. The claim of §4.24 is
  rejected, and speechocean762's test half is shown to be a misleading development set here.

## Round K, three seeds, with the unspliced control (2026-12-12, 21:15; `saa/core.json`)

| Arm, 10.9 h | Seeds | Archive, reliable | contrasts | L2-ARCTIC | caught | right flagged | caught at 5 % |
|---|---|---|---|---|---|---|---|
| base | 1 | 0.784 | 0.850 | 0.787 | 0.470 | 0.076 | 0.412 |
| plain (no splice, §4.25) | 1 | 0.753 | 0.807 | 0.745 | 0.472 | 0.114 | 0.322 |
| neutral | 3 | 0.758 | 0.813 | 0.748 | 0.480 | 0.120 | 0.323 |
| synth | 3 | 0.783 | 0.850 | 0.767 | 0.541 | 0.131 | 0.369 |
| wide | 3 | 0.772 | 0.821 | 0.765 | 0.511 | 0.124 | 0.347 |

- **The splices are not the cause.** Plain − base on L2-ARCTIC -0.042 [-0.053, -0.030]; neutral − plain +0.003 [-0.002, +0.007], inside
  the ±0.01 predicted. P1 stands on L2-ARCTIC (neutral − base -0.039 [-0.050, -0.028]), not on the Archive (contrasts -0.037
  [-0.082, +0.011]).
- P2 stands on both corpora: synth − neutral reliable +0.024 [+0.004, +0.045], contrasts +0.037 [+0.004, +0.073], L2-ARCTIC +0.020
  [+0.013, +0.028]. P3 stands on L2-ARCTIC (+0.018 [+0.012, +0.024]), not on the Archive (+0.013 [-0.003, +0.031]).

## How much of the loss is the score's? (§4.26; `sf_score.py`, `saa/sf.json`, seed 0)

GOP-SF-SD (Cao et al., arXiv:2507.16838) sums over every CTC path and needs no alignment. Checked against PyTorch's CTC loss
on 60 random cases with every replacement enumerated (largest difference 1e-14).

| Minus the base, L2-ARCTIC | Posterior ratio | GOP-SF-SD | Change of the loss |
|---|---|---|---|
| output layer alone (`k-head`) | -0.010 [-0.016, -0.004] | -0.007 [-0.013, -0.002] | +0.003 [-0.004, +0.009] |
| plain | -0.042 [-0.053, -0.030] | -0.046 [-0.059, -0.033] | -0.004 [-0.016, +0.008] |
| neutral | -0.039 [-0.050, -0.027] | -0.040 [-0.053, -0.026] | -0.001 [-0.013, +0.011] |
| synth | -0.019 [-0.030, -0.006] | -0.022 [-0.036, -0.008] | -0.003 [-0.015, +0.008] |
| wide | -0.022 [-0.033, -0.009] | -0.021 [-0.034, -0.007] | +0.001 [-0.011, +0.013] |
| ASR encoder, wide 25 % | -0.046 [-0.064, -0.029] | -0.038 [-0.056, -0.021] | +0.008 [-0.004, +0.021] |

- **S1 holds in sign, not in size:** the loss is the same with a score free of alignment. It is in what the recognizer hears.
  The halving seen on one recognizer by leaving the blank out does not carry over to a score that sums over paths.
- **S2 holds:** neutral − head -0.029 [-0.039, -0.019]. Training the output layer alone on the same British labels costs a quarter of
  the loss; the rest comes from training the encoder on them. GOP-SF-SD does not detect better than the plain ratio (base
  0.779 against 0.787 on L2-ARCTIC, 0.782 against 0.784 on the Archive).

## The 500 ms control (§4.25; `saa/core.json`, seed 0)

Every recognizer read in windows of 500 ms. L2-ARCTIC, all 24 learners:

| Comparison | L2-ARCTIC | Archive, contrasts |
|---|---|---|
| base at 500 ms - base | +0.002 [-0.011, +0.015] | -0.060 [-0.111, -0.007] |
| plain - base, whole utterances | -0.042 [-0.053, -0.030] | -0.043 [-0.090, +0.005] |
| plain read at 500 ms - base at 500 ms | -0.030 [-0.042, -0.017] | -0.002 [-0.039, +0.036] |
| plain trained and read at 500 ms - base at 500 ms | -0.019 [-0.034, -0.003] | -0.003 [-0.046, +0.048] |

- **The prediction holds:** without the sentence, in training or in reading, dictionary labels still cost detection on
  L2-ARCTIC. The loss is about half the one with whole utterances, so context beyond half a second carries part of it, not all.
- Training with the short view is better than only reading with it: +0.011 [+0.002, +0.021].
- The window itself costs the base 0.060 on the French contrasts, where no difference between recognizers is left to see.
  The base catches 24 % of the errors there against 47 % with whole utterances: a short view is no remedy.
- Replaces test C. One seed. For scale, the three runs of an arm at 10.9 h differ by at most 0.002 on L2-ARCTIC (neutral 0.7465 to
  0.7483, synth 0.7673 to 0.7677, wide 0.7647 to 0.7658) and 0.012 on the contrasts.

## §4.26 with every seed (`saa/sf.json`, « arms »)

Three seeds for neutral, synth, wide and round L's choice, runs resampled within each draw. Minus the base on L2-ARCTIC with
GOP-SF-SD: neutral -0.039 [-0.052, -0.026], synth -0.023 [-0.035, -0.008], wide -0.021 [-0.034, -0.008], ASR encoder -0.042 [-0.059,
-0.024], f1-head -0.006 [-0.012, -0.001] (contaminated speech, for information).

**P2 holds with a score free of alignment, on both corpora:** synth - neutral reliable +0.024 [+0.004, +0.045], contrasts +0.040 [+0.005,
+0.075], L2-ARCTIC +0.017 [+0.011, +0.024]. P3 as with the ratio: L2-ARCTIC +0.018 [+0.013, +0.025], Archive +0.015 [-0.004, +0.032].

## Phonological features on a frozen encoder (issue #6, §4.30; `saa/features.json`, `saa/issue6.json`)

Best layer by encoder on the 18 development learners of L2-ARCTIC (base recognizer: 0.787):

| Encoder | Features alone | Added to the base recognizer |
|---|---|---|
| WavLM-Large | 0.750 (layer 11) | **0.801 (layer 24, SPAM's published choice)** |
| XLS-R 300M | 0.740 (18) | 0.795 (15) |
| base recognizer's own encoder | 0.726 (7) | 0.792 (7) |
| w2v-BERT 2.0 | 0.708 (8) | 0.783 (8) |

The combination passed its gate, +0.014 [+0.004, +0.027] on development; both choices were then read once on the tests:

| Minus the base | Held-out L2-ARCTIC learners | Archive, reliable | Archive, contrasts |
|---|---|---|---|
| WavLM features alone (layer 11) | -0.043 [-0.069, -0.004] | -0.087 [-0.157, -0.010] | -0.155 [-0.267, -0.034] |
| base + WavLM features (layer 24) | **+0.014 [+0.001, +0.035]** | +0.002 [-0.026, +0.030] | -0.019 [-0.056, +0.022] |

- Alone, below the base, as predicted.
- Combined, the first method without any annotation to beat the starting recognizer on a test of this project, on learners of six
  first languages. It does not on the French learners of the Archive: the prediction asked for both, so it fails as written.
- The gain needs a second encoder as large as the recognizer. The two scores are standardised within each sound over all the
  learners scored, held-out ones included, without their labels: an application would have to fix these constants on natives.

## What the F1 published on L2-ARCTIC measures (`f1_protocol.py`, `per_mdd.py`, `saa/f1-protocol.json`, §4.34)

Standard split (900 test files, six learners), the corpus' own reference phones and transcriptions; 14.4 % of the phones are missed.
Usual F1: the rule of the public code, where an added phone is never a false alarm. Strict F1: an added phone counts. « Places only »:
each reference phone judged right or wrong, added phones left out.

| Output | usual F1 | strict F1 | places only | phone error rate |
|---|---|---|---|---|
| All 39 phones for each reference phone (hears nothing) | **87.7** | 0.0 | 0.0 | 3894 % |
| What other learners said in the same sentence (hears nothing) | 43.0 | 39.8 | 40.7 | 28 % |
| the same, readers of the same first language counted three times | 45.7 | 42.7 | 43.8 | 22 % |
| PER-MDD, reproduced from its paper | 71.5 | 4.9 | 24.8 | 113 % |
| PER-MDD, neighbours from other sentences only | 70.2 | 5.0 | 25.6 | 119 % |
| Base recognizer, never trained on learners | 44.3 | 38.7 | 40.3 | 23 % |
| Base, its second choice added after each phone | **74.6** | 8.2 | 35.3 | 110 % |
| Base, one random phone added after each phone | 68.3 | 10.2 | 38.8 | 119 % |
| Base, four random phones added after each phone | 69.7 | 2.5 | 33.6 | 415 % |

The reproduction is close to the paper's own figures (precision 77 / recall 67 / false rejections 3.3 % / diagnosis errors 35 %, against
72 / 68 / 4.4 / 38, phone error rate 104 %). Three other alignments (other ties, plain edit distance) move the usual F1s by two points
at most.

- **Adding phones at random raises the usual F1 by 24 points**, and a system that says every phone scores 88. The rule rewards long
  outputs: a missed error becomes a « detection » as soon as the phone heard by the annotator is paired with any other phone than
  the reference one. The two highest F1 known to us (69.6 and 71.8) come with phone error rates of 104 % and 47 %; published F1s
  can be compared only between systems of similar phone error rates.
- **A baseline that never hears the audio reaches 43 to 46**: 896 of the 900 test sentences are read by the training learners, and
  learners miss the same places. It beats our base recognizer on the strict score too (39.8 and 42.7 against 38.7).
- Predictions: all phones above 80, held; text only above 30, held; random phones raise the score, held; PER-MDD below 50 on the strict
  score, held; its loss without the same sentence, 1.3 points instead of the 3 predicted: **failed**, retrieval hardly uses the overlap.
- What this does not say: that retrieval or CROTTC hear badly. « Places only » is also unkind to long outputs (the reference phone is
  found by chance), and CROTTC-IF was not rerun. Without a threshold or an output to align, test E gives retrieval an AUC of 0.720
  against 0.790 for a plain posterior score.
- Two searches (2026-12-13) found no earlier report of either effect. **Corrected the same day** (METHODOLOGY §4.48): the unscored
  insertions and the overlapping sentences are both known and said in passing by several authors; what is not published is their
  measured size on padded outputs and a baseline without audio.

## One verdict per sound over several words (`sound_profile.py`, `saa/profile.json`, §4.31)

524 learner x consonant cells of L2-ARCTIC, 85 of them missed in 30 % or more of the words not shown to the recognizer. Base.

| Words heard | AUC, mean of native-scale scores | AUC, count of red words | missed sounds found (mean) | (count) |
|---|---|---|---|---|
| 1 | 0.662 | 0.518 | 16 % | 8 % |
| 5 | 0.765 | 0.560 | 36 % | 15 % |
| 10 | 0.791 [0.725, 0.845] | 0.577 [0.491, 0.670] | 42 % | 17 % |
| 20 | 0.805 [0.739, 0.855] | 0.593 [0.501, 0.671] | 46 % | 20 % |

(« Found »: while 5 % of the sounds that are not missed are named.) The mean beats the count at every size, as predicted; it does not
reach the 0.9 predicted at ten words.

**Counting is fine, the severity is not** (exploratory). Beyond a limit passed by 5 or 10 % of native sounds instead of 0.5 %, counts come
to the mean's level: 0.777 at ten words, 40 % of missed sounds found. A verdict on one word must spare natives; a profile over ten words
need not, since a native's chance misses do not pile up on one sound.

With the application's own verdict on the Archive's 43 French learners (`app_profile.py`, `saa/app-profile.json`; 1 118 cells of three words or
more, 108 missed in half of them or more, heard and judged on the same words):

| What « Mes sons » adds up | natives' sounds beyond | AUC | missed sounds found at 5 % |
|---|---|---|---|
| red at Intermédiaire | 0.1 % | 0.600 [0.538, 0.660] | 29 % |
| red or orange at Intermédiaire | 0.6 % | 0.655 [0.594, 0.718] | 33 % |
| beyond a limit passed by 2 % of natives' sounds | 2.0 % | 0.738 [0.686, 0.788] | 37 % |
| mean of the scores | | 0.727 [0.666, 0.778] | 40 % |

The app counts the first two together (red + half the orange). The limits are read on ten England natives who read the same paragraph.

**Checked on the live takes before touching the app** (the application's `research/pronunciation-bench/app-bench/history_limits.py`; the Go rule
with its caps and day weights; 200 times, half of the native's takes against as many of the learner's):

| History limits on the app's score (red, orange) | native: halves with a weak sound | learner: weak sounds per half |
|---|---|---|
| Intermédiaire, shipped (-1.071, -0.896) | 0 % | 2.7 |
| Natif (-0.896, -0.435) | 0 % | 3.2 |
| -0.896, -0.22 | 0.5 % | 4.2 |
| -0.22 for both | 21 % | 6.8 |

The direction holds: more of the learner's sounds, none of the native's, up to an orange limit of -0.22. Not shipped yet, for two
reasons measured the same day. The spaced drills ask for under 15 % of misses in a day: at Natif's limits the native would fail 6 to
11 % of her drill days against 2 to 4 %. And a recording without signal gets about -0.65 on every sound, above those limits: six such
takes (digital silence, 2026-12-12), weighted as recent, first made this check say the opposite. On the live takes with synthetic
reference voices, 4.6 % of the native's sounds are under -0.22, against 2 % of the Archive's natives judged against real ones.

## Aspiration of /p t k/ without annotation (`aspiration.py`, `aspiration_small.py`, `saa/aspiration-*.json`, §4.33)

1 555 stops of British natives, 347 from speakers kept apart; the model hears 160 ms from the release, never the /s/.

| | natives kept apart, AUC | England natives vs French learners, one stop | by speaker, four words | phoneticians' marks, inside each word |
|---|---|---|---|---|
| Frozen base, layer 7 | 0.997 | 0.762 | 0.894 | 0.730 |
| Frozen WavLM, layer 8 | 0.996 | 0.756 | 0.869 | not read |
| Small network on log-mel bands, 326 KB | 0.983 | 0.696 | 0.850 | 0.683 |
| Voice onset time, no model | 0.947 | 0.627 | not read | 0.639 |

The two kinds are separated almost perfectly in natives, above the 0.9 predicted, and better than the voice onset time. French learners
fall between the two (median score 0.4 against 6.2 in England and -3.7 after /s/, WavLM); the score follows their measured voice
onset time (rank correlation 0.66, 0.5 predicted). One stop alone is not a safe verdict: the small network calls 9 % of England natives'
aspirated stops unaspirated. Over four words it is close to usable, so it belongs in a profile by sound, not in the colour of a word.

## More native speech does not help: 1.5 to 19.6 h (`core_eval.py`, `saa/core.json`, P4)

One seed per size except 10.9 h (three), as decided (METHODOLOGY, Deviations): indicative.

| Native hours | neutral, L2-ARCTIC | synth, L2-ARCTIC | neutral, contrasts | synth, contrasts |
|---|---|---|---|---|
| 1.5 | 0.741 | 0.766 | 0.802 | 0.848 |
| 2.8 | 0.744 | 0.768 | 0.810 | 0.852 |
| 5.5 | 0.746 | 0.767 | 0.806 | 0.850 |
| 10.9 | 0.748 | 0.767 | 0.813 | 0.850 |
| 19.6 | 0.746 | 0.769 | 0.815 | 0.848 |

Slope per doubling of hours (1.5 to 10.9 h): neutral +0.002 [+0.001, +0.004] on L2-ARCTIC and +0.003 [-0.003, +0.009] on the
contrasts; synth +0.001 [-0.001, +0.002] and +0.000 [-0.004, +0.006]. The gain of French-typical splices over neutral ones is there
at every size (+0.021 to +0.024 on L2-ARCTIC, +0.033 to +0.046 on the contrasts) and does not grow with hours (slope of the
difference -0.002 [-0.003, -0.000]). Thirteen times more native speech moves detection by less than 0.01: the loss comes with the
first hour and a half, and more of the same data repairs nothing.

## Context consistency does not help (issue #2, `saa/issue2.json`, §4.27)

Pairs of the same sound in two words, with a symmetric divergence between the two answers, at weights 0, 0.3, 1 and 3 (seed 0).
Development learners: 0.766, 0.765 (-0.001 [-0.004, +0.001]), 0.762 (-0.004), 0.760 (-0.006 [-0.012, +0.000]); the base is at
0.787. Tests opened once for weights 0 and 0.3: held-out learners +0.001 [-0.004, +0.006], Archive contrasts -0.000
[-0.013, +0.018], reliable -0.001. **The prediction fails**: asking the recognizer for the same answer in every word does not
bring back what the native labels took away, and more weight costs a little.

## Minutes of transcribed learner speech (issue #4, `saa/issue4.json`, §4.28)

| L2-ARCTIC transcriptions used | held-out learners, minus base | Archive contrasts, minus base | Archive reliable, minus base |
|---|---|---|---|
| 10 min | +0.013 [-0.008, +0.040] | -0.002 [-0.032, +0.030] | -0.024 [-0.052, +0.007] |
| 30 min | +0.013 [-0.006, +0.037] | +0.004 [-0.025, +0.034] | -0.015 [-0.045, +0.015] |
| 75 min | +0.016 [-0.004, +0.044] | +0.007 [-0.023, +0.038] | -0.008 [-0.037, +0.019] |

75 minutes against 10: +0.003 [-0.007, +0.012] on the held-out learners, +0.009 [-0.008, +0.024] on the contrasts. Ten minutes
already hold most of what 2.6 h give, and nothing here separates from the base on French learners. The held-out learners read the
sentences of the training learners (§4.34): their small gain may be the sentences, not the hearing. The practical arms (§4.32) keep
sentences apart.

## The listening index does not predict error detection across recognizers (issue #1, `saa/index.json`, §4.29)

43 recognizers that never trained on L2-ARCTIC, each scored on the same clean sounds placed in two words (the index: how much more
often the word's expected consonant is preferred when the word expects it) and on L2-ARCTIC with the same positions and labels
(`core_eval.py <run>`; the report first failed on older scores computed on other positions).

- Rank correlation of the index with the AUC on L2-ARCTIC: **-0.161** (predicted: -0.7 or stronger; stop: weaker than -0.5).
  Leaving a family out: ASR encoder -0.42, contradictions -0.15, external -0.33, native labels +0.34, output layer only -0.08. One point per family: 0.6.
  With the Archive's contrasts: 0.209.
- **The prediction fails.** Inside one lineage the direction is there: the base 0.790 (AUC 0.787), output layer only 0.795 (0.777),
  French-typical splices 0.82 (0.767), native labels 0.84 to 0.87 (0.745 to 0.750). Across lineages it is not: the recognizers with
  an encoder trained for speech recognition lean least on the word (0.56 to 0.60) and detect worse (0.74), and three external
  recognizers with the base's index or lower detect far worse (ZIPA 0.792 and 0.706, POWSM 0.545 and 0.736).
- What it leaves: leaning on the word is one way to lose detection, not the measure of it. The index compares a recognizer with
  its own ancestor, not two recognizers with each other. The neighbours' traces of the original sound are still not separated from
  the word's effect.

## Reading the base at an earlier layer loses detection (`logits.py base-x<N>`, §4.35)

Development learners of L2-ARCTIC, the base read after fewer encoder layers, same output layer: layer 22, 0.781 (-0.006
[-0.011, -0.001]); layer 20, 0.756 (-0.031 [-0.048, -0.016]); layer 18, 0.737 (-0.050). **The prediction fails** and the stop rule
applies: no layer passes the base, the tests stay closed. The lower phone error rate reported for this checkpoint at layer 22 on an
unseen language (arXiv:2602.10350) does not carry over to learners' errors scored against the expected phone.

## A second recognizer beside the base: the first gain without learner annotation (`queue_huper.sh`, `saa/second-opinion.json`, §4.35)

HuPER (arXiv:2602.01634, WavLM-Large, MIT; trained on TIMIT then on LibriSpeech with corrected labels, read in its paper: no learner
speech, no L2-ARCTIC) writes 39 American phones; /ə/ is read as its AH, /ɒ/ and /ɔː/ as its AA. Fusion: the mean of the two
recognizers' scores, equal weights, as round 8.

| | development learners | held-out learners | Archive, reliable | Archive, contrasts |
|---|---|---|---|---|
| base | 0.787 | 0.784 | 0.784 | 0.850 |
| HuPER alone, minus base | -0.012 [-0.024, +0.001] | -0.009 [-0.035, +0.022] | -0.015 [-0.068, +0.036] | -0.050 [-0.112, +0.010] |
| **HuPER + base, minus base** | **+0.015 [+0.008, +0.024]** | **+0.018 [+0.003, +0.035]** | +0.023 [-0.011, +0.054] | +0.005 [-0.022, +0.037] |

Chosen on development, tests opened once. Alone HuPER is below the base everywhere; averaged with it, it passes the base on learners of
six first languages, with an interval that leaves zero out, and nothing here was trained on learners. On French learners the gain is
not established (the direction is the same on all reliable positions, nothing on the contrasts, where HuPER alone is weakest: its
American inventory has no /ɒ/ and no /ɔː/). It is the cross-reading of the literature that held: a second opinion beside the frozen
base, not another training of its encoder. Cost for an app: a second model of 315 million parameters.

## The best recognizer with human transcriptions allowed: nothing for French learners (`queue_practical.sh`, `saa/practical.json`, §4.32)

Four arms trained on 12 learners of L2-ARCTIC, a third of the sentences kept out of training, chosen on six other learners.

| Arm (what fills the audio) | choosing learners, new sentences, minus base | sentences heard in training |
|---|---|---|
| (a) learners only | **+0.024 [-0.012, +0.076]** | +0.036 [+0.009, +0.075] |
| (b) half natives, half learners | +0.011 [-0.022, +0.046] | +0.019 |
| (c) half natives, a quarter learners, a quarter splices | +0.006 [-0.024, +0.037] | +0.015 |
| (d) half learners, half splices | +0.016 [-0.020, +0.054] | +0.029 |

The prediction ((c) best) fails: the more native speech with dictionary labels, the smaller the gain. Tests opened once for (a):
held-out learners on new sentences +0.021 [-0.028, +0.075], on sentences heard in training +0.046 [+0.013, +0.093]; Archive, reliable
-0.002 [-0.037, +0.029], contrasts +0.004 [-0.032, +0.042].

- **Half of the gain usually reported on L2-ARCTIC is the sentences**: +0.046 where the sentences were heard, +0.021 where they were
  not, same learners, same model.
- **Nothing passes to French learners.** The app's recognizer stays the base; §4.32's export and verdict steps are not run.

**More opinions** (exploratory on the tests, which were opened for HuPER + base; chosen on development, equal weights). Added one
at a time while development rises by 0.003 or more: the French-typical splices run joins (+0.007 [+0.002, +0.012]); a fourth
(ASR-encoder run +0.002, POWSM +0.002, GBPhone 0.000) does not; XEUS lowers it (-0.014), ZIPA adds nothing.

| HuPER + base + French-typical splices, minus base | development | held-out learners | Archive, reliable | Archive, contrasts |
|---|---|---|---|---|
| | +0.022 [+0.014, +0.031] | +0.020 [+0.008, +0.034] | **+0.033 [+0.003, +0.058]** | +0.018 [-0.007, +0.050] |

It is the first reading that passes the base on French learners (0.784 to 0.817 on reliable positions). Recognizers of the base's own
kind alone give less: base + splices + ASR encoder +0.011 [+0.002, +0.021] on development, and two seeds of the same recipe add
nothing (+0.001): what helps is a different history, not more copies.

## Two public recognizers averaged pass the base on every test (`queue_opinions.sh`, `saa/timit.json`, `saa/opinions4.json`, §4.35)

`vitouphy/wav2vec2-xls-r-300m-timit-phoneme` (Apache-2.0; XLS-R 300M fine-tuned on TIMIT alone, by its model card: a few hours of
American natives with phones labelled by hand, no learner). It has no /ʌ/, /ɒ/, /ɔː/ or /ʒ/ of its own (read as its ə, ɑ, ɑ, ʃ).
Exploratory on the tests (opened earlier for HuPER + base); every choice made on development.

| minus base | development | held-out learners | Archive, reliable | Archive, contrasts |
|---|---|---|---|---|
| TIMIT recognizer alone | +0.021 [+0.008, +0.039] | +0.018 [-0.010, +0.054] | +0.011 [-0.028, +0.050] | +0.006 [-0.039, +0.051] |
| **base + TIMIT recognizer** | **+0.033 [+0.025, +0.045]** | **+0.033 [+0.016, +0.054]** | **+0.027 [+0.000, +0.053]** | +0.025 [-0.002, +0.059] |
| all four (with HuPER and the splices run) | +0.034 [+0.025, +0.045] | +0.034 [+0.019, +0.052] | +0.038 [+0.006, +0.065] | +0.027 [-0.002, +0.064] |

- Two recognizers of the app's size class, both Apache-2.0, reach 0.817 on held-out learners (base 0.784), 0.811 on French learners'
  reliable positions (0.784) and 0.875 on their contrasts (0.850). The two others add 0.001 on development.
- A recognizer trained on **hand-labelled native speech** hears learners at least as well as the base, alone; every recognizer we
  trained on **dictionary-labelled** native speech hears them worse. Same kind of speech, other labels: the labels are the lever.
- Open: one seed of nothing here (public weights); the fusion is a plain mean of scores on different scales; the app's own verdict
  (native voices, head, levels) is not measured with it.

**It replicates with a second TIMIT recognizer** (`jimregan/wav2vec2-xls-r-300m-phoneme-timit`, Apache-2.0, another author, a richer
symbol set), on development: alone +0.020 [+0.006, +0.037], with the base +0.032 [+0.024, +0.043] (the first: +0.021 and +0.033).
Both with the base: +0.037 [+0.027, +0.050], +0.004 over one. A small one (`oosawy/wav2vec2-base-timit-phoneme`, 95 million
parameters, TIMIT's 61 symbols with stop closures) scores at chance (0.511) and adds nothing.

**Corrected the same day** (`queue_small.sh`, `saa/small.json`). That small recognizer was not misread: its public weights give
nearly uniform outputs (mean highest probability 0.03 per frame): no trained output layer, unusable. The second large one
leaves two outputs without a symbol; the one it writes for the vowel of « bring », « six », « thick » is now read as /ɪ/, which
changes nothing on development (consonants only there).

**A recognizer three times smaller gives nearly the same gain.** `mostafaashahin/wav2vec2-base-timit-phoneme-arpa-39`
(wav2vec2-base, 95 million parameters, TIMIT's 39 folded phones; no model card: its training set is known from its name only).
Development:

| minus base | alone | with the base |
|---|---|---|
| first large TIMIT recognizer (300 M) | +0.021 [+0.008, +0.039] | +0.033 [+0.025, +0.045] |
| second large one (300 M) | +0.020 [+0.006, +0.037] | +0.032 [+0.024, +0.043] |
| **small one (95 M)** | +0.004 [-0.011, +0.024] | **+0.029 [+0.018, +0.042]** |
| base + first large + small | | +0.039 [+0.028, +0.053] |

Alone the small one only equals the base; averaged with it, it brings +0.029, within 0.005 [-0.003, +0.012] of the large one. The
second opinion need not be a good recognizer on its own: it has to err elsewhere. By §4.36's rule (two thirds of the large one's
gain) the small one is the partner for the measure with the application's own verdict. Not opened on the tests.

## A second opinion without a second recognizer: a small head on the frozen base (`second_head.py`, `queue_head2.sh`, `saa/head2.json`, `saa/head2-open.json`, §4.37)

Heads on the base's frozen encoder learned the first TIMIT recognizer's frame posteriors from speech alone (10.9 h of British
natives, 1.2 h of the 12 training learners; no transcription; 3 passes, about an hour on one GPU). How far each head is from the
teacher at the end (KL per frame, natives / learners; 3.7 before): linear on the last layer 0.36 / 0.49, linear on a learned sum of
layers 0.24 / 0.35, two narrow transformer layers on that sum 0.11 / 0.18. The learned sum puts 97 % of its weight on layer 17 of
24: the teacher's answer is read in the middle of the base, not where the base's own output layer reads.

Chosen on the six learners recipes are chosen on, new sentences (base 0.792):

| averaged with the base, minus base | six choosing learners, new sentences | share of the teacher's gain |
|---|---|---|
| the teacher itself (a second 300 M recognizer) | +0.038 [+0.016, +0.071] | |
| linear head, last layer | +0.005 [-0.014, +0.016] | 13 % |
| linear head, sum of layers | +0.014 [-0.003, +0.034] | 37 % |
| **two transformer layers on the sum (3.9 M parameters)** | **+0.031 [+0.013, +0.056]** | **82 %** |

§4.37's prediction (at least half) holds for the transformer head; alone it scores 0.815 against the teacher's 0.825. Tests,
opened once for that head (exploratory, as §4.35):

| minus base | held-out learners, new sentences | Archive, reliable | Archive, contrasts |
|---|---|---|---|
| base + the teacher | +0.026 [+0.007, +0.052] | +0.027 [+0.000, +0.053] | +0.025 [-0.002, +0.059] |
| **base + the head** | **+0.022 [+0.005, +0.044]** | +0.010 [-0.017, +0.038] | +0.007 [-0.019, +0.036] |
| the head alone | +0.003 [-0.027, +0.043] | -0.015 [-0.058, +0.030] | -0.024 [-0.071, +0.023] |

- On learners nobody trained on, a 3.9 M-parameter head keeps most of the second recognizer's gain at almost no cost: one
  encoder pass, two outputs. Most of that gain is therefore the hand-labelled convention, which the base's encoder already holds
  in its middle layers and its own output layer does not use; the second encoder adds little there.
- On French learners the head keeps a third (+0.010 of +0.027) and nothing is established. The head heard no French speaker of
  English; the teacher's gain itself touches zero there. Next: the same distillation with French speakers' English in the pool
  (speech alone is enough), one seed, chosen on development as before.
- One seed, one teacher. *(Superseded on the last point above: the next section shows that French speech is not what the head lacks.)*

### What the head lacks is fidelity, not accented speech (`head_fidelity.py`, `queue_head2n.sh`, `queue_head3.sh`, `saa/head2n.json`, `saa/head3.json`, `saa/head3-open.json`)

The training script now reads padded batches (5 times faster); the first heads trained again this way end at the same distances.

| Transformer head | speech it heard | KL to the teacher: French / held out | with the base, minus base: choosing learners, new sentences |
|---|---|---|---|
| `h2x` | 10.9 h natives, 1.2 h learners, 3 passes | 0.169 / 0.184 | +0.031 [+0.013, +0.056] |
| `h2n` | 10.9 h natives alone, 3 passes | 0.183 / 0.220 | +0.028 [+0.008, +0.054] |
| **`h3`** | 19.6 h natives, 1.2 h learners, 8 passes | **0.144 / 0.153** | **+0.035 [+0.012, +0.066]** (teacher: +0.038) |

- The head copies its teacher on French learners as well as on others, and natives alone teach it nearly as well: learners' or
  French speakers' speech is not its lever (the prediction that `h2n` loses a third of the gain fails). The web runs were not run.
- `h3` keeps 92 % of the teacher's gain (predicted: 90 % or more, holds); KL on French learners 0.144 (predicted under 0.14, missed).
- Tests, opened once for `h3` (exploratory), base + `h3` minus base: held-out learners' new sentences +0.024 [+0.006, +0.045]; Archive,
  reliable +0.022 [-0.005, +0.051] (teacher +0.027); contrasts +0.019 [-0.007, +0.050] (teacher +0.025). On French learners the closer copy
  brings most of the teacher's gain back (`h2x`: +0.010); it is still not established.
- The layers it reads: 17 (0.23), 15 and 16 (0.11 each), 7 (0.10), then 4 to 10; nearly nothing above 18.

## The second opinion does not survive the application's own verdict (`fuse_verdicts.py`, `app_verdict.py`, §4.36)

Partner by §4.36's rule: the small TIMIT recognizer, with a head trained for it. Archive, 43 French learners, the app's value:

| minus the base alone (0.694, contrasts 0.733) | reliable | contrasts | errors caught at 5 % of natives |
|---|---|---|---|
| the small recognizer alone | -0.036 [-0.097, +0.038] | -0.074 [-0.171, +0.027] | -0.093 |
| both verdicts averaged | +0.016 [-0.014, +0.055] | +0.009 [-0.034, +0.066] | +0.000 [-0.120, +0.059] |
| comparisons averaged, the base's head | +0.015 [-0.014, +0.054] | +0.004 [-0.037, +0.061] | -0.002 |

- Predicted +0.015 with an interval above zero: the size is there, the interval holds zero. By the rule written before, the gain
  of §4.35 does not survive the app's verdict. No error more is caught at the app's native rate.
- Live takes (one native, one learner; 2 303 of 2 410 sounds judged by both): the learner's flags per sentence fall from 1.52 to 1.35 at
  the same native rates, -0.35 [5 to 95 %: -0.93, +0.04]. The condition written before (not wholly below zero) is met, narrowly, and the
  direction is wrong.
- The same with the first distilled head (`h2x`) as the partner, exploratory: reliable +0.010 [-0.017, +0.042], contrasts +0.015
  [-0.024, +0.061], errors caught at 5 % of the learners' right sounds +0.030 [-0.005, +0.070]; live takes +0.02 [-0.60, +0.23]. Nothing
  established either.
- **Decision: not proposed to the application**, no 4-bit export. The app's value ranks the Archive's sounds at 0.694 where the bare score of the same
  recognizer reaches 0.784: what limits the app there is its verdict (one limit for every sound, four reference voices, a small
  head), not its recognizer.

## The second opinion holds on 972 learners nobody had read (`saa_others.py`, `others_eval.py`, `saa-others/eval.json`, §4.38)

The Speech Accent Archive's transcribed learners whose first language is neither English nor French: 972 speakers, 178 languages,
the same paragraph, no choice of this project made on them. Read once; predictions written before (base + TIMIT at least +0.02, base +
`h3` at least +0.015, intervals above zero): **both hold**.

| minus the base (reliable 0.785, contrasts 0.780) | reliable sounds | French learners' contrasts |
|---|---|---|
| TIMIT recognizer alone | +0.007 [-0.013, +0.020] | +0.019 [-0.004, +0.040] |
| **base + TIMIT recognizer** | **+0.026 [+0.012, +0.034]** | **+0.031 [+0.020, +0.042]** |
| head `h3` alone | +0.000 [-0.021, +0.016] | +0.011 [-0.011, +0.028] |
| **base + head `h3`** (3.9 M parameters on the base's encoder) | **+0.019 [+0.006, +0.028]** | **+0.023 [+0.014, +0.032]** |

- The 159 speakers of Romance languages, the nearest to French: +0.034 [+0.015, +0.046] and +0.023 [+0.006, +0.035] on the reliable sounds.
- Alone, the head is no better than the base: it errs elsewhere, and the mean gains.
- One paragraph: the intervals resample its 69 words as well as the speakers, and the words are what keeps them wide.

## The application's verdict against the bare posterior ratio: better on the Archive, not on the app's takes (`verdict_loss.py`, `verdict_limits.py`, `verdict_places.py`, §4.38)

**The suspect was wrong.** Without the clip that sends 56 % of the sounds to exactly 0, the comparison ranks worse (choosing set, 813 learners:
0.682 against 0.690). The posterior ratio alone beats every value built from the app's parts: 0.783 against 0.701 shipped; a regression of
all of them reaches 0.779.

| posterior ratio minus shipped | Romance (159) | French (43) |
|---|---|---|
| AUC, reliable sounds | +0.084 [+0.050, +0.117] | +0.084 [+0.026, +0.140] |
| AUC, contrasts | +0.125 [+0.063, +0.175] | +0.113 [+0.013, +0.199] |
| flags that are errors, at 5 % of the natives' reliable sounds | 0.525 against 0.334 | 0.497 against 0.315 |

**It cannot be the app's verdict.** On the live takes it finds 0.27 flags per learner sentence where the shipped value finds 2.24, at the
native's rate of 0.44: the recognizer does not write /ɒ/, /əʊ/ or /eə/, natives score low there, and the « reliable » places of every
table of this file leave those places out. A result on reliable places says nothing of them: to be said in the papers.

**Read against the native voices at the same place** (amendment; chosen on the choosing set: the ratio less the natives' mean, a fifth of it
added to the shipped value), natives' false alarms counted everywhere:

| minus shipped | choosing (813) | Romance (159) | French (43, not fresh) |
|---|---|---|---|
| AUC, reliable sounds | +0.060 [+0.041, +0.083] | +0.064 [+0.041, +0.090] | +0.068 [+0.012, +0.118] |
| errors caught at 1 % of the natives' sounds | +0.020 [-0.017, +0.174] | +0.017 [-0.021, +0.173] | +0.006 [-0.036, +0.125] |
| at 2 % | +0.071 [+0.002, +0.158] | +0.074 [-0.007, +0.154] | +0.024 [-0.036, +0.136] |

Live takes, mean over the native's rates 0.01 to 0.44: 0.73 flags per learner sentence against 1.91 (5 to 95 % of the difference: -1.67 to +0.87).
**The condition written before (not lower) fails: the application keeps its verdict.** The ranking gain is real on 1 015 transcribed learners; at the
app's strict limits it is not established on the French ones, and one native speaker's few outlying sounds decide the live comparison. What
would settle it is several native speakers on the app's own sentences, not another value.

### Corrected the same day: one broken take had decided (`verdict_gpu.py`)

25 of the native's 28 lowest values on the live takes came from a single recording, where she says the first word of the sentence, other words, and
stops. It had been a « perfect reading » of the bench since November. Without it (47 native takes), the value read against the native
voices finds 3.49 flags per learner sentence against 3.19 for the shipped one (difference 5 to 95 %: -0.38 to +1.16): the condition of §4.38
holds, and a private diagnostic set of annotated takes agrees. **The application adopts it**, with new limits per level. Red or orange at Intermédiaire,
before and after: errors flagged 17.0 and 28.5 % on the 43 French (+11.5 [+7.2, +16.8]), 12.6 and 28.8 % on the 813 others; flags that are errors
68 and 59 %, 63 and 62 %.

- Every earlier decision taken on the live takes (round 8 and after, the rarity score, the second opinion of §4.36) leaned on that recording. The second opinion is
  to be read again against the new value before anything is concluded about it in the app.
- `verdict_gpu.py` runs the app's verdict on the GPU: equal to the browser code (largest difference under 0.00001 on 12 paragraphs), 0.33 s per paragraph
  instead of about 40.

## The distilled head passes inside the application's new verdict (`verdict_second.py`, §4.39)

Errors caught where 1 and 2 % of all the natives' sounds are flagged; chosen on the 813 choosing learners: the base's and the head's
differences with the native voices, averaged (`mean`).

| mean minus shipped | AUC | at 1 % | at 2 % |
|---|---|---|---|
| choosing (813) | +0.013 [-0.000, +0.023] | 0.141 to 0.159 (+0.018 [-0.033, +0.050]) | 0.218 to 0.240 (+0.021 [+0.001, +0.052]) |
| Romance (159) | +0.013 [-0.004, +0.029] | 0.124 to 0.146 (+0.022 [-0.034, +0.052]) | 0.208 to 0.227 (+0.019 [-0.002, +0.056]) |
| French (43) | +0.016 [-0.010, +0.044] | 0.168 to 0.191 (+0.024 [-0.039, +0.065]) | 0.226 to 0.253 (+0.027 [-0.007, +0.067]) |

Every point estimate goes up; on the Archive alone only the choosing set's 2 % is established. The private set decides by the rule written before:
more errors caught at 1 and at 2 %, both intervals above zero. The recorded native: one sound more or less in 47 sentences. **The rule is met**;
the export to a browser comes next.

### In the application, as a graft (`export_second.py`, the application's PR 2705)

The head in 4 bits (2.5 MB) appended to the published 4-bit model: first output unchanged, second output at KL 0.005 per frame from full precision,
the same symbol on 98.5 % of the frames; 0.3 s per sentence on WebGPU. With each level's limit set again at the natives' rates, transcribed learners, red or orange at
Intermédiaire: errors flagged 28.5 and 29.3 % (French, [-1.2, +3.5]), 28.8 and 28.3 % (813 others); flags that are errors 59 and 64 %, 62 and 65 %; reds
that are errors 71 and 78 %, 71 and 77 %. On real learners the second opinion buys precision; the private set shows more errors caught.

## Accent groups inside the encoder: the measure works, fine-tuning shrinks every distance at the top, and that is not where detection is lost (`latent_frames.py`, `latent_accents.py`, §4.40)

1 200 Archive speakers (14 natives of England, 120 of the United States, 43 French, 972 other learners; 11 first languages with at least
20 speakers), 219 sounds, 25 layers, 12 encoders. Distance: squared distance between two centroids in units of the within-group spread,
sampling noise subtracted (§4.40). One seed unless said.

**Known answers first.** Two halves of one group: between -0.08 and +0.01 for the 43 French at every layer of every encoder (limit set
before: 0.1), under 0.003 for the 972. One half moved by one unit: 0.91 to 1.04. The intervals of two halves hold zero at all 25 layers.
An output layer trained alone (`k-head`) moves nothing before the last layer, as it must.
**A fault found on the way**: the first intervals did not hold their own estimate for small groups (a resampled centroid carries the
sample's noise twice). The sample's noise term is now subtracted from every resampling; the check above is run with it.

**Base, what the literature lets expect** (Törö et al. 2026; Bartelds et al. 2022): the distance England - French is above zero at every
layer, rises from 8.2 [3.7, 15.7] at the encoder's entry to 13.2 [9.7, 18.9] at layer 17 of 24 and falls to 8.9 [6.1, 13.2] at the top.
The three groups nearest to the French are Italian (3.1), Spanish (3.7) and Portuguese (4.0); Cantonese, Korean and Mandarin are the
farthest learners. England - United States is 11.3 where England - French is 13.2 (no interval computed for it).
The published cosine measure does not see this: it gives two halves of the French 0.75 to 0.88, as much as it gives England - French
(about 1.0), because it ignores group size.

| prediction (§4.40) | result |
|---|---|
| 1. the measure sees accents; largest in layers 8 to 20; Romance groups near French | **holds** (layer 17; the three Romance groups are the three nearest) |
| 2. across sounds, distance follows the share of French heard to err (Spearman at least +0.3) | **fails**: +0.15 [-0.02, +0.31] against England; +0.24 [+0.09, +0.38] against the United States natives |
| 3. dictionary labels pull learners towards natives at the top, where they err; lower layers unchanged | **half**: last layer, French, -1.19 [-2.31, -0.11] (seeds: -1.24, -1.18); other learners -0.59 [-1.52, +0.30] against England, -0.65 [-0.88, -0.47] against the United States natives. But the distance falls as much **where learners are right** (-1.53; -0.64), and layers 4 to 12 move too, upwards (+1.07 at layer 8, a tenth of the distance) |
| 4. contradictions keep them apart | **fails as written** (England reference): +0.07, interval with zero; +0.09 [above zero] against the United States natives, a hundredth of the distance |
| 5. same encoder: hand labels keep more of the distance at the top than dictionary labels | **holds**: last layer as a share of the encoder's largest, TIMIT recognizer 0.50, control 0.37, difference +0.14 [+0.01, +0.25] (England), +0.17 [+0.09, +0.24] (United States natives); the base keeps 0.67 |
| 6. England - United States above zero and under England - French | point estimates agree (11.3 and 13.2); not tested |

**What it says.** Fine-tuning on native speech makes every group of speakers a little closer in the upper half of the encoder (about a
tenth), natives of another accent included, at sounds said right as much as at sounds said wrong. It is a general loss of accent, not
learners' errors merging with the natives' sound. Contradictions bring back +0.029 of AUC and almost none of that distance. So the
distance between the centroids of groups of **speakers** does not carry what detection needs: prediction 2 failing says the same. What it
does carry is the speaker: a learner's distance to the England centroid follows the number of errors the phonetician heard (Spearman
+0.73 for the French, +0.66 for the 972, at the last layer of the base; +0.51 and +0.35 at the entry; not predicted, exploratory).
The control with the TIMIT recognizer's encoder loses the most distance at the top (-4.1 to -5.0 from the base at the last layer), the
TIMIT recognizer less (-2.6 to -2.7): consistent with the paper's claim on labels, and confounded like it (accent, corpus, speakers)
until the matched control of §4.41 is read the same way.

**Next, from prediction 2's failure**: the groups to compare are not speakers by accent but, at one sound, the learners heard to say it
wrong against those heard to say it right (protocol to write before measuring).

## The detection lost follows how far the outputs moved from the base; contradictions lose half as much for the same move (`drift_kl.py`, §4.42, prediction A)

35 fine-tuned recognizers that share the base's outputs and never heard L2-ARCTIC (rounds 1, D, F, K, L; they are families and seeds,
not independent draws). Mean frame-level KL divergence from the base's posteriors to theirs, on 400 L2-ARCTIC utterances, against
the AUC lost on L2-ARCTIC.

- **Prediction A holds**: Spearman +0.82 (predicted at least +0.5). From the nearest (a quarter of the fine-tuned weights mixed into the
  base's: KL 0.03, 0.006 lost) through the output layer alone (0.07, 0.008 to 0.010), lower rates for lower layers (0.12 to 0.19, 0.017
  to 0.022) to dictionary labels with every layer trained (0.34 to 0.38, 0.038 to 0.042) and an English encoder (1.9, 0.046).
- **The move is the same on natives**: the KL on the Archive's United Kingdom natives ranks the loss as well (+0.81), and the two KLs
  are nearly equal for every recognizer. Nothing here is special to learners' speech.
- **Contradictions leave the line**: French-typical or any-sound contradictions move the outputs as far as dictionary labels or farther
  (0.37 to 0.43) and lose half as much (0.018 to 0.022). What matters is not only how far the recognizer goes but where to.
- **What follows for a remedy**: staying near the base limits the loss and, on this line, never turns it into a gain: the nearest
  recognizer still loses. A penalty on the move (EWC, L2-SP) can at best bring the loss back to zero.

## Inside the encoder, the fine-tuned recognizers tell wrong from right no worse than the base: the loss is not there (`latent_errors.py`, §4.44)

143 reliable sounds with at least 20 learners heard wrong and 20 heard right (25 590 wrong and 119 555 right productions, 1 015 learners),
12 encoders. Measure (b): a production's distance to the centroid of the right ones, AUC of wrong against right within each sound.
**Known answers**: with shuffled labels (b) is 0.496 to 0.503 at every layer (expected one half); the distance (a) is 0.01 to 0.17 where
zero was expected, against 3 to 7 measured: a small upward bias of (a), not removed.

| prediction (§4.44) | result |
|---|---|
| 1. base: above one half everywhere, largest in layers 13 to 24 | **holds**: 0.568 [0.546, 0.593] at the entry, 0.666 [0.639, 0.697] at layer 18, 0.664 at the top |
| 2. dictionary labels: lower than the base at the last layer | **fails, the other way**: +0.009 [+0.002, +0.017], the same for the three seeds; higher from layer 8 on |
| 3. contradictions above dictionary labels at the last layer | **fails, the other way**: -0.004 [-0.007, -0.001] |
| 4. the last layer ranks the three recognizers as the output's AUC does | **fails**: dictionary labels 0.673, contradictions 0.670, base 0.664; the output ranks them in the reverse order |

The same score to the centroid of the natives, which needs no learner's label, gives the same picture (base 0.673 at the top, dictionary
labels +0.008 [+0.001, +0.015]). The TIMIT recognizer, the best partner and the best alone at the output, is the lowest here (0.650).

**What it says, and what it does not.** By this reading, fine-tuning on dictionary labels does not remove from the encoder what tells
a learner's wrong sound from a right one; if anything the right productions gather a little more tightly. So the loss measured at the
output is made in how the recognizer turns its last layer into phones (the output layer and the encoder's top moving together so that
more of a learner's deviations fall inside the dictionary phone), which agrees with what it writes: the dictionary phone at 63 % of the
errors against 48 %. **Limits**: this reading is weak (0.66, where the output's posterior ratio reaches 0.78 on the same learners), it
re-estimates its centroids for each encoder, and it ranks recognizers against the output: it shows that the information is still there,
not that a detector can use it. The causal test is to swap layers between the base and the fine-tuned recognizer (§4.46).

## The other side of the base loses too (`contrast_eval.py`, §4.45)

| score | chosen a | development (18) | held out (6) | 972 learners |
|---|---|---|---|---|
| base + a (base - dictionary labels) | 0.25 | -0.012 [-0.016, -0.008] | -0.010 [-0.018, -0.003] | -0.014 [-0.019, -0.010] |
| base + a (contradictions - dictionary labels) | 0.5 | +0.004 [-0.000, +0.008] | +0.003 [-0.001, +0.009] | +0.004 [+0.000, +0.009] |

**Both predictions fail.** Moving the base's score away from the dictionary-taught recognizer's loses at every weight (down to -0.13 at
a = 2), as averaging with it did (-0.005): the base is the best point on that line, and the fine-tuned recognizer's score is not « the base plus
a harmful direction » that one could subtract. The expert and anti-expert form gains less than the +0.005 asked for on development and
is not established anywhere. The one idea two opposed reviewers kept from issues 10 to 14 does not work in this cheap form.

## The matched control: American speech of 251 speakers with dictionary labels brings nothing as a partner either (`us_labels.py`, `queue_us_control.sh`, §4.41)

`x-xlsr-us3-s0`: the TIMIT recognizer's encoder (XLS-R 300M) and recipe (learning rate 3e-5, 10 000 steps of 100 s, one seed) on 3.11 hours of
LibriSpeech train-clean-100 (1 432 utterances, 251 speakers; the 2.8 hours planned, passed because each speaker's last utterance
goes over the quota), labels from eSpeak NG en-us, aligned by no recognizer. Native PER on 0.54 hour of dev-clean (40 other speakers,
same kind of labels): 3.1 %. Read like the TIMIT recognizers (58 symbols; /ɒ/ as its /ɔ/, /əʊ/ as its /oʊ/). The first control,
`x-xlsr-cl3-s0` (2.8 hours, 14 British speakers, labels aligned by the base), had 5.6 % on its own validation.

| change in AUC, the paper's score | L2-ARCTIC (24) | 972 learners |
|---|---|---|
| American control alone - base | -0.058 [-0.074, -0.041] | -0.054 [-0.071, -0.034] |
| British control alone - base | -0.041 [-0.057, -0.022] | -0.052 [-0.064, -0.037] |
| TIMIT recognizer alone - base | +0.021 [+0.007, +0.037] | +0.007 [-0.013, +0.021] |
| base + American control - base | -0.006 [-0.014, +0.002] | -0.005 [-0.013, +0.006] |
| base + British control - base | +0.006 [-0.004, +0.019] | -0.005 [-0.012, +0.003] |
| base + TIMIT - base | +0.034 [+0.025, +0.043] | +0.026 [+0.011, +0.034] |
| (base + TIMIT) - (base + American control) | **+0.039 [+0.030, +0.050]** | **+0.031 [+0.014, +0.041]** |

**The prediction holds** (written and pushed before the training, commit 6d1fb79): the control brings less than half of the TIMIT
recognizer's gain (it brings none), and the difference is above zero with its interval on both corpora, under the three scores and with
ranks averaged (+0.034 [+0.019, +0.044] on the 972; +0.031 [+0.023, +0.040] on L2-ARCTIC). It also holds on the six held-out learners'
new sentences (+0.036 [+0.004, +0.068]), where the British control left it open (+0.021 [-0.007, +0.055]); on the 43 French it is not
established (+0.033 [-0.005, +0.062]). Where the 972 err, the American control writes the dictionary phone 62.9 % of the time, as our
fine-tuned recognizer does (63.0 %); the TIMIT recognizer 44.7 %, the base 47.7 %.

**What it rules out**: that the partner's gain comes from American speech, from many speakers, or from labels that owe nothing to the base.
With the same encoder, recipe, accent and amount of speech, dictionary labels give a recognizer that leans on the dictionary and helps
nobody; hand labels give one that helps. **What still differs**: the corpus (audiobooks against TIMIT's read sentences), 251 speakers
against TIMIT's several hundred, one run. The claim on labels stands better than this morning; it is still one pair of recognizers.

## Corrected the same day: the latent analyses after an independent review of their code (`latent_common.py`, `tests_latent.py`)

A review of `latent_accents.py` and `latent_errors.py` by another model found faults that the first known answers could not see; they
are repaired and tested on simulated data (`tests_latent.py`), and both analyses were run again on 14 encoders. The two sections above
keep their first numbers; what follows replaces them where they differ.

**What was wrong.** (1) The whitening was estimated on the speakers it then measured (distances biased upward): it is now cross-fitted,
one half of each group for the whitening, the other for the centroids. (2) In a resampling, a speaker drawn twice was compared with
itself. (3) A sound drawn k times counted k squared in the AUC of §4.44. (4) The « natives » score of §4.44 was whitened with the learners'
wrong and right labels: it now uses none. (5) Ranks broke ties by row order. (6) The check « moved by one » could not fail: it now plants
the shift before the whitening. (7) The share of the largest layer chose its layer on the estimate.

**What the new known answers say, and the limit they set.** Two halves of the 972 learners: -0.004 to -0.001; of the 120 United States
natives: -0.03 to -0.005; of the 43 French: **-0.34 to -0.23**, beyond the 0.1 fixed in §4.40. The corrected measure leans slightly
low for groups of some twenty speakers. A planted shift of length one is recovered at 0.40 to 0.92 with the large groups and 0.22 to 0.69 with
the French halves: the shrinkage of the whitening (0.1) damps directions of small variance, more in some layers than in others
(England - French at layer 17: 24.0, 13.7 and 10.5 with shrinkages 0.01, 0.1 and 0.3; the profile over the layers keeps its shape, the
top layer at 0.73, 0.68 and 0.69 of the largest). **So**: distances are in shrunk units, not exact units of spread; comparisons that
rest on the 972 learners and the 120 United States natives are read; those that rest on the 14 natives of England are indications.

**§4.40 again.**

| prediction | first reading | corrected |
|---|---|---|
| 1. the measure sees accents, largest in layers 8 to 20, Romance groups near French | holds | **holds**: United States natives - French 6.4 [5.0, 7.8] at the entry, 10.7 [8.7, 12.6] at layer 17, 7.8 [6.2, 9.5] at the top; England - French 7.8, 13.7, 9.3 (indication); nearest to French: Italian 2.6, Portuguese 4.0, Spanish 4.1 |
| 2. across sounds, distance follows the share of learners heard to err (at least +0.3) | fails | **fails**: +0.25 [+0.07, +0.37] (United States natives - French); +0.13 [-0.08, +0.26] (England) |
| 3. dictionary labels pull learners towards natives at the top, where they err | half | **the sign holds, not the specificity**: United States natives - other learners at the last layer -0.71 [-0.99, -0.45] where they err and -0.70 [-0.94, -0.50] where they are right (three seeds: -0.71, -0.80, -0.71); with England -1.06 [-2.66, +0.49], no longer established. Layers 4 to 8 move up by 0.2 to 0.3, under a tenth |
| 4. contradictions keep them apart | fails as written | **fails**: +0.07 [-0.02, +0.17] (United States natives), +0.02 (England) |
| 5. same encoder: hand labels keep more of the distance at the top | holds | **holds with the large groups**: last layer as a share of the largest, TIMIT recognizer 0.56 [0.51, 0.60], British control 0.40 [0.34, 0.47], difference +0.15 [+0.07, +0.22]; the base 0.74 |
| 6. England - United States under England - French | point estimates | point estimates still (11.7 and 13.7) |

Amount of speech: with 1.5 or 19.6 hours instead of 10.9 the last layer moves as much (-0.80 and -0.74 against -0.71), as the loss of
AUC does. A learner's distance to the England centroid follows the number of errors heard, with tied ranks now counted properly: +0.70
for the French and +0.67 for the 972 at the last layer (+0.49 and +0.44 at the entry).

**§4.44 again**: nothing changes sign. Oracle AUC of the base 0.663 [0.644, 0.683] at the last layer; dictionary labels +0.009
[+0.004, +0.014] (seeds +0.010, +0.009); contradictions - dictionary labels -0.004 [-0.006, -0.002]; shuffled labels 0.495 to 0.503;
the shuffled distance now -0.08 to +0.08 (it was 0.01 to 0.17). The label-free score to the natives' centroid: base 0.665, dictionary
labels +0.010 [+0.005, +0.015]. The TIMIT recognizer is the lowest (0.648, -0.015 [-0.027, -0.004] from the base).

**Reading unchanged**: fine-tuning brings every group about a tenth closer in the upper half of the encoder, at right sounds as at wrong
ones, and leaves the separation of wrong from right productions intact or slightly better; contradictions change neither. My first
intervals were wrong in both directions (too wide by the self-pairs, too narrow where the whitening was in-sample), and one claim
established with England alone (prediction 3 on the French, -1.19 [-2.31, -0.11]) is withdrawn.

## On every sound of the paragraph the loss stays, and fine-tuning does not help on the excluded ones (`all_units_eval.py`, §4.47)

| change in AUC, 972 learners | 181 reliable units | all 219 units | the 38 excluded |
|---|---|---|---|
| dictionary labels - base | -0.033 [-0.045, -0.019] | -0.020 [-0.034, -0.009] | -0.015 [-0.036, +0.005] |
| contradictions - dictionary labels | +0.029 [+0.016, +0.043] | +0.020 [+0.011, +0.032] | +0.005 [-0.001, +0.013] |
| (base + TIMIT) - base | +0.026 [+0.014, +0.034] | +0.024 [+0.003, +0.040] | +0.030 [-0.007, +0.068] |

Predictions 1 and 3 hold; **prediction 2 fails**: on the units the paper leaves out, where the base does not write the British vowels,
fine-tuning on British speech does not detect learners' errors better (the point estimate is still a loss). The reviewer's objection
(« measured only where the base already works ») does not turn the result. The 43 French give the same signs, none established.
The reference is less sure on those units (natives do not follow the dictionary there). Short paper: limit 6 gives these numbers; its
title now says « without Training on Annotated Learner Speech ».

## A public system's released output re-scored: 64 under the usual F1, 42 when added phones count (`f1_public.py`, `saa/f1-public.json`, §4.48)

The hypotheses released for the 900 standard test files by the authors of CROTTC (Hugging Face `Haopeng/l2_arctic_OTTC`, `mpd.txt`,
commit bd8c377a; no licence tag, so nothing of it is redistributed; by its configuration it is the CROTTC acoustic model, not the full
CROTTC-IF system). The file carries its authors' two summaries, 63.18 and 42.32: the first never counts an added phone, the second counts
it as a false rejection unless the annotator heard a phone there, which is our strict rule (read in their `mpd_eval_v4.py`).

**Check before reading**: our scoring finds 63.78 and 42.29. It holds (limit: one point). The 900 ids match; four files have other
heard phones than ours and one another canonical sequence, which is most of the 0.6 point.

| | usual F1 | strict F1 | places only | phone error rate |
|---|---|---|---|---|
| released output (CROTTC) | 63.8 [52.4, 73.7] | 42.3 [29.6, 55.2] | 52.4 [37.7, 66.1] | 18.6 % [16.7, 20.4] |
| base recognizer, never trained on learners | 44.3 [33.7, 56.4] | 38.8 [28.7, 50.8] | 40.4 [29.3, 53.3] | 22.8 % [20.7, 25.2] |

| one random phone added with probability | 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| released output: usual / strict / PER | 63.8 / 42.3 / 19 % | 68.9 / 23.6 / 45 % | 73.7 / 16.3 / 71 % | 81.0 / 10.0 / 123 % |
| base: usual / strict / PER | 44.3 / 38.8 / 23 % | 51.8 / 23.2 / 46 % | 58.0 / 16.4 / 71 % | 68.3 / 10.2 / 119 % |

- **Predictions 1 to 3 hold**: the check; the released output loses 21.5 points under the strict rule (at least 15 predicted); padding
  raises its usual F1 by 17 points and lowers its strict F1 by 32.
- **Prediction 4 holds**: PER-MDD reproduced (71.5 usual, 4.9 strict) is above the released output under the usual rule and far below it
  under the strict one; so is it against the base.
- **What it shows beyond the predictions.** The released output is not long (phone error rate 19 %, lower than the base's): a few added
  phones are enough to cost 21 points, because errors are 14 % of the phones and each added phone is a false rejection. The strict rule is
  therefore severe, and « places only » is the fair middle: there the released system is clearly ahead of the base (52 against 40).
  Under the strict rule it is level with a baseline that hears no audio (42.3 against 39.8 to 42.7, §4.34's table).
- **Limit**: six test speakers; every interval is some twenty points wide, and no difference between two systems under one rule is
  established by them alone. The effect of padding is within one output and does not depend on that.
- **Next (GPU, not run)**: the public checkpoints of the same authors, in a container without network and with read-only mounts (their
  weights are pickled files).

## Attention limited to a window: the fine-tuned recognizer leans on near context more than the base, in the middle layers (`logits.py` @a, `window_eval.py`, `saa/windows.json`, §4.43)

Base and dictionary labels (`k-neutral-cl11-s0`), one seed; the contradictions' outputs are still being computed. Checks: a window wider than
the utterance gives the stored outputs exactly (difference 0), and a real window changes them. « Beyond the base's »: (fine-tuned, limited -
free) - (base, limited - free), the hypothesis' measure.

| layers limited, to k frames each side | base, limited - free: L2-ARCTIC / 972 | fine-tuned, limited - free: L2-ARCTIC / 972 | beyond the base's: L2-ARCTIC / 972 |
|---|---|---|---|
| 17-24, k = 12 (the prediction) | -0.005 / -0.016 | -0.004 / -0.011 | +0.001 [-0.004, +0.005] / **+0.006 [-0.004, +0.015]** |
| 9-16, k = 12 | +0.015 [+0.006, +0.025] / +0.002 | +0.024 [+0.017, +0.034] / +0.016 [+0.000, +0.033] | +0.009 [+0.000, +0.019] / +0.014 [+0.003, +0.024] |
| 1-8, k = 12 | -0.007 / -0.065 | -0.002 / -0.021 | +0.005 / +0.044 [+0.030, +0.059] |
| 17-24, k = 3 | -0.012 / -0.029 | +0.002 / -0.010 | +0.014 [+0.007, +0.021] / +0.019 [+0.009, +0.028] |
| 9-16, k = 3 | +0.004 / -0.031 | **+0.043 [+0.030, +0.058]** / +0.001 | +0.039 [+0.028, +0.052] / +0.032 [+0.017, +0.046] |
| 1-8, k = 3 | -0.071 / -0.145 | -0.026 / -0.112 | +0.045 / +0.034 |

- **Prediction 1 fails on the 972** (the base loses 0.016 with its upper layers limited to half a second, more than the 0.01 allowed);
  it holds on L2-ARCTIC (-0.005).
- **Prediction 2 fails as written**: with the upper layers limited to half a second, the fine-tuned recognizer gets back +0.006
  [-0.004, +0.015] more than the base on the 972. Not established.
- **What the other settings show, not predicted**: in all sixteen comparisons the limit costs the fine-tuned recognizer less than the
  base or helps it more, and thirteen intervals exclude zero. The effect is largest in the middle layers (9 to 16) and with the
  narrowest window (three frames each side, about one sound). There, on L2-ARCTIC, the fine-tuned recognizer gains +0.043 and is level
  with the untouched base (+0.004 [-0.008, +0.020] from it): the whole loss of fine-tuning comes back with a change made at
  inference. On the 972 it does not (-0.033 from the base), and the base itself loses there.
- **Reading, exploratory**: fine-tuning on dictionary labels made the recognizer use the neighbouring sounds more, in the middle of the
  encoder, and that is part of what it lost; it is not far context, which agrees with the 0.5 s input of §4.25. The two corpora
  disagree on what a window costs (short sentences against a 22 s paragraph), and the lower layers need the long view in both.
  To be confirmed before any claim: the same settings on the two other seeds and on the contradictions, with the middle layers and
  k = 3 named beforehand.

## Fisher information: learners and natives lean on the same weights, and the diagonal form does not predict the move (`fisher.py`, `saa/fisher.json`, §4.42)

Diagonal Fisher of the base, one symbol drawn per frame, 500 L2-ARCTIC utterances (the 18 learners that are not held out) and 500 of
British natives (training speakers, since the validation set has 291 utterances: a deviation from the protocol; the base never heard
either), two draws each, each set kept in two halves.

- **Prediction B holds**: the overlap of the learners' and the natives' Fisher (halves of 250, the four pairs averaged) is 0.94 to 0.998
  in every transformer layer, 0.94 to 0.96 in the feature projection, the positional convolution and the output layer. Two halves of
  one set give 0.95 to 1.00, so the two kinds of speech differ by 0.01 to 0.03 of overlap at most. The weights that matter to hear
  learners are those that matter to hear natives.
- **The check of the approximation fails, by far**: half the Fisher-weighted squared displacement gives 0.0009 for the dictionary-label
  recognizers where the measured KL is 0.35, and 0.0006 against 0.072 for the output layer trained alone. The limit was a factor 3; it is
  a factor of more than a hundred. The diagonal quadratic form does not describe a move of this size (the weights move together, which
  a diagonal ignores, and far from where it is exact). **Prediction C is therefore not read.**
- **Decision, by the rule written before**: no EWC run. No layer's overlap is under 0.9, which is the case where a penalty weighted by
  the learners' Fisher protects nothing that a plain pull to the base does not, and L2-SP has already failed here; and the Fisher at
  hand does not even predict the move it would penalise.
- Seen on the way, exploratory: a sixth to a quarter of the whole Fisher sits in layer 21 and an eighth in the feature projection.

What stays from §4.42 is prediction A (the loss follows the outputs' move from the base, +0.82) and its exception, the contradictions.

## Inside the encoder too, the matched control behaves like the British one and not like the TIMIT recognizers (`latent_accents.py`, `latent_errors.py`, §4.40, §4.41)

Same encoder (XLS-R 300M) in four recognizers; distance between the 120 United States natives and the 972 learners where learners err,
corrected method. (Run with `--memory=14g` on the container: without a limit the reading of the files fails for lack of memory.)

| recognizer, labels | largest distance (layer) | last layer | last layer as a share of the largest |
|---|---|---|---|
| base (another encoder, for scale) | 10.3 (16) | 7.6 | 0.74 [0.70, 0.78] |
| TIMIT recognizer, hand labels | 10.1 (12) | 5.6 | 0.56 [0.51, 0.60] |
| second TIMIT recognizer, other author, hand labels | 9.9 (12) | 5.9 | 0.60 [0.55, 0.64] |
| American control, dictionary labels, 251 speakers | 10.7 (12) | 4.3 | 0.39 [0.32, 0.47] |
| British control, dictionary labels, 14 speakers | 9.8 (12) | 4.1 | 0.40 [0.34, 0.47] |

- TIMIT recognizer - American control: +0.16 [+0.07, +0.24] of share, +1.34 [+0.28, +2.22] of distance at the last layer. American control
  - British control: -0.01 [-0.04, +0.03]. With the natives of England as reference the same order, intervals with zero.
- The four recognizers are alike up to layer 12. From there the two taught by a dictionary lose the distance layer after layer (8.2,
  7.0, 5.5, 4.3 at layers 18 to 24 for the American one); the two taught by hand keep it until layer 20 (9.4, 9.1, 8.3) and lose it in the
  last ones.
- Wrong against right productions (§4.44): the centroid distance at the last layer is larger in the TIMIT recognizer than in the American
  control by +2.06 [+0.64, +3.45]; the oracle AUC does not differ (-0.001 [-0.016, +0.015]).

**Reading**: prediction 5 of §4.40 now holds with the confound removed. In one encoder, dictionary labels bring natives and learners
together through the whole upper half, whatever the accent and the number of training speakers; hand labels keep them apart until the
last layers. Two recognizers per kind of label, one run each for the controls.

## Layers put back to the base's: the loss is spread over the depth, no third of the encoder carries it (`logits.py` @b, `window_eval.py`, `saa/swaps.json`, §4.46)

`k-neutral-cl11-s0` (dictionary labels; it loses 0.039 on L2-ARCTIC and 0.035 on the 972 learners). **Known answer**: with every block and
the output layer taken from the base, the 73 files of the check are byte for byte the base's. After the owner's call for economy, five
settings were run instead of the twelve planned (single layers and three combinations dropped).

| taken from the base | share of the loss recovered: L2-ARCTIC | 972 learners |
|---|---|---|
| output layer and final normalisation alone | 0.18 [0.06, 0.29] | 0.00 [-0.18, 0.13] |
| layers 17 to 24, the fine-tuned output layer kept | 0.00 [-0.19, 0.15] | 0.20 [0.02, 0.33] |
| layers 17 to 24 and the output layer | 0.41 [0.27, 0.55] | 0.43 [0.25, 0.58] |
| layers 9 to 16 | 0.43 [0.32, 0.59] | 0.40 [0.27, 0.51] |
| layers 1 to 8 | 0.24 [0.02, 0.42] | 0.29 [0.13, 0.45] |

- **Prediction 1 holds**: the output layer alone gives back less than a third.
- **Prediction 2 fails**: the upper third with the output layer gives back 0.41 and 0.43, not more than half; the lower third gives back a
  quarter, not under a fifth. The middle third gives back as much as the top.
- **Prediction 3 holds**: no setting reaches the base (every difference from it is below zero with its interval).
- **Reading**: the loss is not made in one place. Each third of the encoder carries a part of it, the parts overlap (they add to more
  than one), and the upper layers only give their part back together with the output layer that was trained on them. §4.44's reading
  (« the top of the encoder moving with the output layer ») was too narrow: the middle layers count as much. No hybrid of the two
  recognizers is a better detector than the base, so there is no free recognizer to take from this.

## The middle-layer window confirmed on the other seeds (`window_eval.py`, §4.43, confirmation written before)

Layers 9 to 16 limited to three frames each side, at inference only.

| recognizer | limited - free: L2-ARCTIC / 972 | beyond the base's: L2-ARCTIC / 972 | limited, against the free base: L2-ARCTIC |
|---|---|---|---|
| base | +0.004 / -0.031 | | |
| dictionary labels, seed 0 (read before) | +0.043 / +0.001 | +0.039 [+0.028, +0.052] / +0.032 [+0.017, +0.046] | +0.004 [-0.008, +0.020] |
| dictionary labels, seed 1 | +0.044 / +0.002 | +0.040 [+0.028, +0.053] / +0.033 [+0.017, +0.048] | +0.004 [-0.009, +0.020] |
| dictionary labels, seed 2 | +0.043 / +0.001 | +0.039 [+0.028, +0.051] / +0.032 [+0.017, +0.047] | +0.005 [-0.008, +0.020] |
| contradictions, seed 0 | +0.026 / -0.021 | +0.022 [+0.010, +0.036] / +0.010 [-0.002, +0.022] | +0.007 [-0.005, +0.024] |

- **The confirmation holds for dictionary labels**: both new seeds give the gain beyond the base's above zero on both corpora, and on
  L2-ARCTIC the limited recognizers are within 0.01 of the free base. It is not a chance finding of sixteen settings.
- **For the contradictions it holds on L2-ARCTIC only** (the two other seeds were not run, for economy): the limit helps them about half
  as much. Contradictions and the window act on the same thing: a recognizer taught that the word does not always give the sound has
  less to lose when it cannot look at its neighbours.
- **What it is not**: a better recognizer. On the 972 learners the limited fine-tuned recognizer stays 0.033 below the free base, and the
  base itself loses 0.031 under the same limit, which it never saw in training.

## Fine-tuning with the middle layers kept from their neighbours gives back the loss on L2-ARCTIC and two thirds of it on the 972 learners (`finetune.py --attend`, `attend_eval.py`, `saa/attend.json`, §4.49)

`k-plain-a3m-cl11-s0`: the free control's recipe (dictionary labels, 10.9 hours, no splice) with layers 9 to 16 limited to three frames
each side in training and in reading. One seed.

| change in AUC | L2-ARCTIC | 972 learners |
|---|---|---|
| free control - base | -0.042 [-0.053, -0.030] | -0.037 [-0.049, -0.024] |
| control, limited at inference only - free control | +0.047 [+0.033, +0.062] | +0.004 [-0.016, +0.023] |
| **trained with the limit - free control** | **+0.042 [+0.029, +0.055]** | **+0.023 [+0.007, +0.040]** |
| trained with the limit - control limited at inference | -0.005 [-0.015, +0.004] | +0.019 [+0.005, +0.034] |
| trained with the limit - base | -0.000 [-0.013, +0.015] | -0.013 [-0.025, -0.002] |

- **Prediction 1 fails**: native PER 12.6 % on the validation set, not under 9 % (free control 6.3 %; the base read with the same limit
  38 %, read free 19.6 %). The limit costs half of what fine-tuning gains on natives.
- **Prediction 2 holds**, the one that decided: +0.023 over the free control on the 972 learners, interval above zero (at least +0.015
  was asked).
- **Prediction 3 holds**: on L2-ARCTIC it is level with the free base.
- **Prediction 4 holds**: it does not beat the base on the 972 (-0.013, interval under zero).
- **Reading**: the first fine-tuned recognizer of this project that keeps the base's detection on one corpus, and it does so by a change
  the mechanism pointed to. Training with the limit is what makes it hold on the long paragraph, where the limit at inference alone did
  nothing. It is not better than the base, and the contradictions do as well on the 972 learners (-0.005) with a lower native PER
  (6.6 %) while losing on L2-ARCTIC (-0.019): the two act on the same thing by two means. One run.

## Sounds replaced by silence: recognizers taught by a dictionary go on writing them more often; the one taught by hand and the one kept from its neighbours, less (`silence_probe.py`, `saa/silence/`, §4.50)

142 natives of the Archive (22 of the United Kingdom, 120 of the United States), 5 184 sounds silenced, one in six. « Kept »: of the
sounds a recognizer writes when it hears them, the share it still writes when they are silence (a recognizer that writes the expected
phone more often on untouched speech has more to keep, so the raw share is not compared). Intervals over speakers.

| recognizer | written when heard | written when silenced | kept |
|---|---|---|---|
| base | 0.75 | 0.60 | 0.783 [0.768, 0.798] |
| dictionary labels | 0.88 | 0.76 | 0.854 [0.839, 0.868] |
| no splice | 0.87 | 0.76 | 0.856 [0.843, 0.868] |
| contradictions | 0.87 | 0.73 | 0.831 [0.817, 0.844] |
| TIMIT recognizer (hand labels) | | 0.52 | 0.636 [0.621, 0.653] |
| American control (dictionary labels, its encoder) | 0.91 | 0.77 | 0.842 [0.831, 0.854] |
| British control (dictionary labels, its encoder) | 0.86 | 0.66 | 0.756 [0.741, 0.769] |
| no splice, trained with layers 9 to 16 limited | 0.80 | 0.47 | 0.573 [0.557, 0.591] |

- **Prediction 1 holds**: dictionary labels - base +0.071 [+0.057, +0.084] (no splice: +0.073).
- **Prediction 2 holds**: contradictions - dictionary labels -0.023 [-0.029, -0.018].
- **Prediction 3 holds**: the TIMIT recognizer keeps 0.64, each control with its encoder more (0.84 and 0.76, intervals apart).
- Not predicted: trained with its middle layers limited, the recognizer keeps 0.57, less than the base (-0.21 [-0.23, -0.19]) and far less
  than its free twin (-0.28).
- **Limit of the probe**: the base itself keeps 0.78. A silence of one sound leaves its trace in the neighbouring sounds, so « written »
  is not all guessing; the comparisons between recognizers are what is read.

**The four results side by side.** Taught by a dictionary, a recognizer writes more sounds it cannot hear (here), brings natives and
learners together in the upper half of its encoder (§4.40), and loses detection in step with how far its outputs move (§4.42). Taught
that the word does not always give the sound (contradictions), it does a little less of each. Taught by hand (TIMIT), it does the least,
with the same encoder and against a control matched in accent and speakers. Kept from looking at its neighbours in the middle layers, it
guesses least of all, keeps the base's detection on L2-ARCTIC and two thirds of it on the 972 learners, and flags the most asked errors
on SynthAnglish (below).

## Contradictions and the limit together: no loss left on either corpus, half the fit to natives given up (`attend_eval.py`, `saa/attend.json`, §4.49's second run)

`k-synth-a3m-cl11-s0`: the recipe with French-typical contradictions, layers 9 to 16 limited to three frames each side in training and
reading. One run. British validation PER 12.9 % (contradictions read free: 6.6 %; the limit alone: 12.6 %).

| difference of AUC | L2-ARCTIC | 972 new learners |
|---|---|---|
| this run - base | +0.007 [-0.006, +0.024] | -0.005 [-0.018, +0.006] |
| this run - the limit alone | +0.007 [+0.004, +0.011] | +0.008 [+0.004, +0.012] |
| this run - contradictions, free | +0.026 [+0.016, +0.038] | -0.000 [-0.014, +0.014] |

- **Both predictions hold**: on each corpus the difference from the base has an interval that holds zero, and the PER is under 13 %.
  It is the first recognizer fine-tuned here on British speech with no measurable loss of detection on either corpus.
- **What each part gives**: on the 972 learners the contradictions alone were already level with the base and the limit adds nothing
  to them; on L2-ARCTIC the limit adds +0.026. The limit costs half of what fine-tuning gains on natives (12.9 % against 6.6 %).
- **What it is not**: a better detector than the base. It is the base's detection with a closer fit to British speech; whether that
  helps at a threshold is what the private pairs measure (next section).
- **Silence probe** (§4.50): it keeps 0.51 of the silenced sounds it writes when heard (0.41 written when silenced, 0.80 when heard),
  the lowest of all recognizers read.
- No other run of this family is planned (one seed, one width, as written).

## SynthAnglish, the owner's private set: the recognizer trained with its middle layers limited flags the most asked errors (local scripts; the set is not in the repository)

SynthAnglish is the owner's private synthetic set (named 2026-12-13 after the ANGLISH corpus of Tortel 2008, from which it does not
derive): synthetic British and French-accented voices read the same sentence with and without an asked learner's error, 1 429 takes, 660
changed sounds, plus traps and normal British variants. Nobody listened to the takes: an error is what was asked of the voice. It is
read from now on for every recognizer that is kept or compared, as the test nearest the owner's use; its audio and annotations stay
private, and conclusions about learners still rest on the human corpora. Threshold: 5 % of the phones of the British voices' error-free
takes flagged. « Paired »: how often the changed sound scores worse than in the error-free take of the same voice.

| recognizer | asked errors flagged | on French-accented voices | paired | writes the error / the expected phone (French-accented voices) |
|---|---|---|---|---|
| base | 0.19 [0.15, 0.23] | 0.18 [0.12, 0.25] | 0.83 | 0.36 / 0.43 |
| dictionary labels | 0.40 [0.33, 0.47] | 0.29 [0.20, 0.39] | 0.84 | 0.30 / 0.53 |
| contradictions | 0.45 [0.39, 0.52] | 0.33 [0.24, 0.42] | 0.84 | 0.39 / 0.44 |
| no splice (free control of §4.49) | 0.42 [0.36, 0.49] | 0.30 [0.22, 0.40] | 0.85 | 0.34 / 0.51 |
| **no splice, trained with layers 9 to 16 limited (§4.49)** | **0.66 [0.59, 0.73]** | **0.55 [0.46, 0.65]** | 0.84 | **0.47 / 0.31** |
| contradictions, trained with layers 9 to 16 limited (§4.49, second run) | 0.67 [0.60, 0.73] | 0.57 [0.48, 0.67] | 0.85 | 0.48 / 0.30 |
| the limit, started from Koel Labs' encoder (§4.51) | 0.68 [0.61, 0.74] | 0.58 [0.50, 0.67] | 0.86 | 0.59 / 0.24 (all voices) |
| TIMIT recognizer | 0.26 [0.21, 0.31] | 0.18 [0.11, 0.26] | 0.84 | 0.39 / 0.29 |
| base + TIMIT recognizer | 0.44 [0.37, 0.51] | 0.33 [0.24, 0.43] | 0.84 | (the base's) |
| American control; with the base | 0.38; 0.41 | 0.30; 0.34 | 0.83; 0.85 | 0.35 / 0.41 |
| British control; with the base | 0.46; 0.48 | 0.35; 0.36 | 0.83; 0.84 | 0.30 / 0.46 |

- **The recognizer trained with the limit is apart from all others**: two thirds of the asked errors flagged, against a fifth for the base
  and 0.38 to 0.48 for every other recognizer or pair; its interval touches none of theirs. On the French-accented voices it writes
  the asked error more often than the expected phone (0.47 against 0.31), the reverse of the free fine-tuned recognizers (0.30 to 0.34
  against 0.51 to 0.53). It flags the normal British variants as often as the others (0.52 [0.28, 0.77] of 23; base 0.43).
- **Contradictions add nothing to the limit here** (0.67 against 0.66, the same intervals); both flag the normal British variants
  about as often as the others (0.57 [0.33, 0.79] and 0.52 of 23).
- **« Paired » does not move** (0.83 to 0.85 for all): within one voice and sentence every recognizer ranks the changed sound alike. What
  differs is where the scores of right sounds sit, which a threshold set on natives rewards and a within-phone AUC does not see. On
  this set fine-tuning on British speech helps at the threshold (0.40 to 0.45 against 0.19), where on the human corpora it loses AUC:
  the two measures answer two questions, and the application works with thresholds.
- **Limits**: asked errors, not heard ones; synthetic voices; one threshold; the limited recognizer is one run. The TIMIT partner helps here
  too (0.44 against 0.19), no more than the dictionary-label controls as partners (0.41 and 0.48): on this set the partner's labels make
  no visible difference, unlike on the 972 learners.

## Started from Koel Labs' encoder: level with the base on the 972 learners, a little above the same recipe from the base, no better than what contradictions give (`koel_eval.py`, `saa/koel-start.json`, §4.51)

`m-koel-a3m-cl11-s0`: Koel Labs' encoder, a new output layer (816 steps), then §4.49's recipe with layers 9 to 16 limited. One run.
British validation PER 13.0 %. Nothing on L2-ARCTIC (Koel Labs' recognizer was trained on it).

| AUC within phone types | 972 new learners | 43 French |
|---|---|---|
| base | 0.785 | 0.784 |
| Koel Labs' recognizer | 0.796 | 0.807 |
| the limit, from the base (§4.49) | 0.771 | 0.788 |
| the limit, from Koel Labs | 0.783 | 0.792 |
| Koel Labs - base | +0.011 [-0.005, +0.027] | +0.022 [-0.018, +0.064] |
| from Koel Labs - from the base | +0.012 [+0.002, +0.020] | +0.004 [-0.029, +0.035] |
| from Koel Labs - Koel Labs | -0.013 [-0.030, +0.006] | -0.014 [-0.056, +0.027] |
| from Koel Labs - base | -0.002 [-0.018, +0.012] | +0.008 [-0.035, +0.051] |

- **Prediction 1 fails**: Koel Labs' recognizer is not established above the base on the 972 learners (+0.011, interval holding zero),
  nor on the 43 French under the merged scoring of this evaluation (+0.022, interval holding zero; the earlier +0.039 was under the
  scoring of round 8).
- **Prediction 2 holds, by little**: +0.012 [+0.002, +0.020] over the same recipe from the base, on the 972; nothing on the 43 French.
- **Prediction 3 holds**: the run stays within 0.02 of its start (-0.013), as the same recipe stayed within 0.013 of the base.
- **Prediction 4 holds**: PER 13.0 % against 12.6 %.
- **Prediction 5 holds**: in the silence probe Koel Labs' recognizer keeps 0.712 [0.695, 0.730] of the silenced sounds it writes when
  heard, less than the base (-0.071 [-0.089, -0.053]); the run keeps 0.393 [0.376, 0.410], the lowest of all recognizers read.
- **What it means**: the start moves the result by about what separates the two starts, no more. From Koel Labs the recipe ends level
  with the base (-0.002), which the contradictions already give from the base (-0.005, §4.49's second run) without a start trained
  on L2-ARCTIC and under AGPL-3.0. By the rule written before, it is a candidate for the application only; it is read on SynthAnglish
  next. No other setting is tried.

## Live takes: the free fine-tuned recognizers separate learners from the native best; the limited ones are level with the base (`live_variants.py`, local)

The application's own sentences read by one native and two French learners (47 and 64 takes, 30 sentences; no annotation: every sound
of a learner is compared with every sound of the native, so this measures accent as a whole, not where an error is). Separation:
probability that a learner's sound scores below a native's. Intervals over sentences.

| recognizer | separation | native's sounds not best | learners' sounds not best |
|---|---|---|---|
| contradictions, free | 0.643 [0.611, 0.675] | 10 % | 28 % |
| dictionary labels, free | 0.636 [0.601, 0.670] | 10 % | 27 % |
| the limit alone | 0.614 [0.582, 0.646] | 18 % | 37 % |
| contradictions and the limit | 0.612 [0.583, 0.643] | 18 % | 37 % |
| the limit, from Koel Labs | 0.609 [0.583, 0.640] | 17 % | 35 % |
| base | 0.600 [0.568, 0.630] | 19 % | 36 % |
| Koel Labs' recognizer | 0.595 [0.565, 0.632] | 20 % | 30 % |
| TIMIT recognizer | 0.561 [0.531, 0.591] | 23 % | 33 % |

- Contradictions free - contradictions and the limit: +0.031 [+0.010, +0.051]. The limited recognizers are not apart from the base
  (-0.012 [-0.038, +0.011] for the base against contradictions and the limit).
- At a threshold flagging 5 % of the native's sounds, 3 to 9 % of the learners' sounds are flagged, with intervals too wide to order
  any two recognizers (one native).
- **The two private benches disagree, and measure two things.** SynthAnglish knows where the asked error is and favours the limited
  recognizers (0.67 against 0.45); the live takes reward the fit to a British native and favour the free ones. No recognizer is first on
  both. §4.52 tries to get both from one recipe.

## Second paper: four more public recognizers re-scored, both expectations hold (`f1_public.py`, `l2a_test_logits.py`, §4.48's amendment)

All 900 test files decoded again from the copy of the audio the base uses (the stored outputs lacked 119 files and came from another copy).

| recognizer | usual | intermediate | strict | places | heard | PER |
|---|---|---|---|---|---|---|
| TIMIT A (vitouphy) | 46.0 | 43.2 | 40.6 | 42.1 | 31.4 | 25.6 % |
| TIMIT B (jimregan) | 47.5 | 39.5 | 36.4 | 42.1 | 30.7 | 30.7 % |
| HuPER | 43.7 | 41.3 | 37.9 | 39.6 | 27.9 | 27.8 % |
| Koel Labs, trained on L2-ARCTIC (not ranked) | 66.4 | 63.1 | 63.3 | 64.2 | 58.4 | 10.5 % |

- **(a) holds**: one random phone after each phone raises the usual F1 of each by 15.8 to 19.9 points and lowers its strict F1 by 25.8 to 50.0.
- **(b) holds**: three pairs are ordered differently by the usual and the strict rule, all with TIMIT B (against the base: +3.2
  [+0.5, +7.1] usual, -2.4 [-4.3, +1.0] strict).
- The paper is 8 pages; earlier numbers unchanged (largest gap 1e-4).

## Another encoder family as the listener: Whisper small does not reach the base (probe of §4.44 on the GPU, issue #10)

The probe of wrong against right sounds by layer, ported to the GPU and checked on the base first (every layer equal to the stored
numbers to the fourth decimal; natives best 0.665 at layer 24, oracle best 0.663 at layer 19). Whisper small's encoder, same speakers
and sounds: best at layer 8 of 12, natives 0.651 [0.633, 0.669], oracle 0.640 [0.623, 0.659]; against the base's best layer
-0.014 [-0.024, -0.004] and -0.023 [-0.033, -0.014] within shared resamplings. The bar written before (0.66) is not reached, so Whisper
large-v3 was not read and Qwen3-ASR not run (80 ms frames, a decoder trained to write words). The question is answered for Whisper
small only.

## Removals among the contradictions: nothing gained, the idea is dropped (`synth_errors.py … mute`, `mute_eval.py`, `saa/mute.json`, §4.52)

`k-mute-cl11-s0`: the recipe with contradictions where every second changed sound is removed (span filled with the quietest stretch of
the recording, label deleted): 7 170 substitutions and 7 171 removals in 10 066 utterances; the filled spans are quieter than the
originals in 99.97 % of cases, lengths unchanged, labels equal to the contradictions' once the removals are put back. One run.

| | L2-ARCTIC | 972 new learners | SynthAnglish, asked errors flagged | live takes, separation |
|---|---|---|---|---|
| base | 0.787 | 0.785 | 0.19 | 0.600 |
| contradictions | 0.768 | 0.779 | 0.45 [0.39, 0.52] | 0.644 |
| contradictions and removals | 0.763 | 0.770 | 0.45 [0.39, 0.52] | 0.635 |
| contradictions and the limit | 0.794 | 0.779 | 0.67 [0.61, 0.73] | 0.612 |
| removals - contradictions | -0.005 [-0.009, +0.000] | -0.010 [-0.015, -0.006] | | |
| removals - base | -0.024 [-0.036, -0.009] | -0.015 [-0.027, -0.004] | | |

- **Prediction 1 holds** (British validation PER 6.4 %). **Predictions 2, 3 and 4 fail**: not above the contradictions on L2-ARCTIC, below
  them on the 972 learners, the same share of asked errors flagged. By the rule written before, the idea is dropped.
- **What it teaches**: the run writes a silenced sound less often (it keeps 0.63 of those it writes when heard, against 0.83 for the
  contradictions; trained on a close condition) and detects no better. Writing less under silence is therefore not what gives the
  limited recognizers their detection: of the two things the limit changes, it is the cut from the neighbouring sounds that matters,
  not a general refusal to write without evidence. The silence probe stays a description, not a lever.
- On the live takes 6.5 % of the native's sounds were left out for this run (none for the others); not investigated, the run is not kept.

## The limited and the free recognizer together are above the base on both corpora; two free runs together are not (`two_readings_eval.py`, `saa/two-readings.json`, §4.53)

Inference only. « Limited run »: contradictions, layers 9 to 16 limited in training and reading. « Free run »: contradictions, no limit.
A fusion is the mean of the two scores.

| | L2-ARCTIC | 972 new learners | SynthAnglish, asked errors flagged | live takes, separation |
|---|---|---|---|---|
| base | 0.787 | 0.785 | 0.19 [0.15, 0.23] | 0.600 |
| free run | 0.768 | 0.779 | 0.45 [0.39, 0.52] | 0.643 |
| limited run | 0.794 | 0.779 | 0.67 [0.60, 0.73] | 0.612 |
| limited run, read free | 0.776 | 0.770 | 0.62 [0.55, 0.69] | 0.614 |
| its two readings together | 0.798 | 0.787 | 0.66 [0.59, 0.73] | 0.617 |
| **limited run + free run** | **0.801** | **0.797** | 0.59 [0.52, 0.66] | 0.634 |
| two free runs (seeds 0 and 1), control | 0.769 | 0.781 | | |

- **Limited + free against the base: +0.014 [+0.002, +0.030] on L2-ARCTIC and +0.012 [+0.002, +0.022] on the 972 learners.** It is the
  first system here made only of recognizers fine-tuned on British speech with dictionary labels that is above the base on both.
  Against the limited run alone +0.007 [+0.003, +0.011] and +0.018 [+0.012, +0.023]; against the free run alone +0.033 and +0.017.
- **The control holds**: two free runs together gain +0.001 [-0.001, +0.002] and +0.002 [+0.000, +0.003] over one, and stay below
  the pair by 0.033 [0.025, 0.041] and 0.016 [0.007, 0.026]. The gain is not that of any two fine-tuned recognizers: the limited and
  the free reading err in different places.
- **Prediction 1 holds**: read without its limit, the limited run loses 0.018 [0.009, 0.027] on L2-ARCTIC and 0.009 on the 972.
- **Prediction 2 holds** (above).
- **Prediction 3 holds on the live takes** (+0.022 [+0.013, +0.031] over the limited run; the free run alone stays first, 0.643) **and
  is not established on SynthAnglish**: 0.59 against the free run's 0.45, with intervals that touch and no paired interval computed;
  below the limited run alone (0.67).
- **One set of weights read twice** keeps the limited run's score on SynthAnglish (0.66), is a little above it on the 972 learners
  (+0.008 [+0.005, +0.011]), not established above the base (+0.011 [-0.002, +0.027]; +0.003), and gains nothing on the live takes.
  Both fusions flag the normal British variants as often as the base (0.43 of 23; the limited run alone 0.57).
- **Reading**: no single system is first everywhere. The pair is first on the two public corpora and second on each private bench; it
  costs two recognizers. By the rule written before, it is the candidate for the application, to be judged on the takes recorded on
  2026-12-13 evening, which none of these choices saw.

### Confirmed with another seed (`two-readings-s1.json`, §4.53's confirmation)

A second limited run (`k-synth-a3m-cl11-s1`, British validation PER 13.0 %) paired with the free run of the same seed:

| | L2-ARCTIC | 972 new learners |
|---|---|---|
| free run, seed 1 | 0.767 | 0.779 |
| limited run, seed 1 | 0.792 | 0.779 |
| the pair, seed 1 | 0.800 | 0.797 |
| the pair - base | +0.013 [+0.001, +0.029] | +0.012 [+0.002, +0.021] |
| the pair - limited run | +0.008 [+0.003, +0.012] | +0.018 [+0.012, +0.023] |
| the pair - free run | +0.033 [+0.025, +0.041] | +0.018 [+0.009, +0.026] |

Both predictions hold: above the base on both corpora, above its two halves with intervals excluding zero. The two seeds give the same
values to within 0.002. The claim « above the base on both corpora » stands on two pairs; the lower ends of the intervals stay close
to zero (they come from the learners and words, which the two seeds share), so the size of the gain is small and its sign is what is
established. No third seed.

### Is the limit needed, or is an untouched encoder enough? (`head_control_eval.py`, `saa/head-control.json`, §4.53's second control)

The run whose output layer alone was trained (`k-head-cl11-s0`, British validation PER 12.7 %) and the base itself, each averaged with
the free run, against the pair of §4.53.

| | L2-ARCTIC | 972 new learners | SynthAnglish, asked errors flagged |
|---|---|---|---|
| base | 0.787 | 0.785 | 0.19 [0.15, 0.23] |
| output layer only | 0.777 | 0.780 | 0.50 [0.43, 0.58] |
| limited run | 0.794 | 0.779 | 0.67 [0.61, 0.73] |
| base + free run | 0.792 | 0.794 | 0.47 [0.41, 0.54] |
| output layer only + free run | 0.787 | 0.791 | 0.50 [0.43, 0.57] |
| limited run + free run | 0.801 | 0.797 | 0.59 [0.52, 0.66] |

- **On L2-ARCTIC the limit is needed**: the limited run is above the output-layer-only run by +0.017 [+0.005, +0.033], and its pair above
  the other two pairs by +0.014 [+0.007, +0.024] and +0.009 [+0.001, +0.019]. Neither other pair passes the base there (-0.000
  [-0.007, +0.008] and +0.005 [-0.000, +0.013]).
- **On the 972 learners it is not established**: the limited run equals the output-layer-only run (-0.001 [-0.013, +0.013]); the base
  with the free run already gains +0.009 [+0.003, +0.015] (as the first paper reports for contradictions as a partner), and the pair
  with the limited run is not apart from it (+0.003 [-0.004, +0.010]) nor from the output-layer-only pair (+0.006 [-0.002, +0.014]).
- **On SynthAnglish the limit is needed**: 0.67 against 0.50 for the output-layer-only run, intervals apart. But training the output
  layer alone already takes the base from 0.19 to 0.50: most of what this bench shows over the base is the output layer fitted to
  British voices, which moves where a threshold falls, not what is heard (« paired » is the same for all).
- **By the rule written before**, the limit is kept as what matters (SynthAnglish, and the pair on L2-ARCTIC). What the papers may say:
  pairing a recognizer that kept the base's listening with a free fine-tuned one helps on new learners whatever the first is; only
  the recognizer trained with the limit makes the pair pass the base on L2-ARCTIC as well.

## Does the limit work from another encoder? (§4.54, one run, `other_encoder_eval.py` → `saa/other-encoder.json`)

The same limit (layers 9 to 16, three frames each side), unchanged, in training and reading, on the English ASR encoder of Round L2
(`l-asr-a3m-s0`, recipe of `l-asr-s0`). AUC, L2-ARCTIC | 972 learners: base 0.787 | 0.785; free run 0.741 | 0.762; limited run
0.769 | 0.771; output layer only 0.700 | 0.722; limited + free 0.773 | 0.782.

| Prediction (written before) | Result | |
|---|---|---|
| 1. limited above free on L2-ARCTIC | +0.029 [+0.018, +0.041] | holds |
| 2. not below free on the 972 | +0.010 [-0.008, +0.025] | holds |
| 3. pair above each half, both corpora | above free: +0.032 [+0.025, +0.040] and +0.020 [+0.009, +0.030]; above limited: +0.010 [+0.004, +0.018] on the 972, +0.003 [-0.002, +0.008] on L2-ARCTIC | partly: fails against the limited half on L2-ARCTIC |
| 4. British validation PER higher than the free run's | 7.2 % against about 5 % (the free run's 4.97 % on unseen sentences, Round L2) | holds |

- **The limit is not a property of one recognizer**: from an encoder it was not tuned on, it gives back +0.029 of the 0.046 this
  encoder loses on L2-ARCTIC, the largest effect of the limit measured so far, at the same price on native PER.
- It does not lift this encoder to the base: limited run - base -0.017 [-0.032, +0.000] and -0.013 [-0.028, +0.001]; the pair
  -0.014 [-0.030, +0.003] and -0.003 [-0.014, +0.009]. This encoder starts lower (its output-layer-only run is 0.700 against the
  base's 0.787), so the limit closes most of the fine-tuning loss, not the gap between encoders.
- What the papers may say: the effect of the limit on L2-ARCTIC is replicated on a second encoder with a setting chosen on the first;
  a pair above the base is shown for the first encoder only.

## Does fine-tuning make attention reach further? (exploratory, `mech_attention.py` → `saa/mech-attention.json`)

Not recorded before it was made; measured after the limit's effect and its training runs were known. 300 L2-ARCTIC utterances
(drawn with seed 0 among those with at least one error), 5 717 scored consonants (983 heard wrong), 24 speakers. At each
consonant's centre frame (the base's CTC alignment, as `unit_scores`), the attention row of every layer, averaged over heads:
the share of its mass more than 3 frames away (outside the window of §4.43). Intervals: 2 000 draws of speakers.
Recognizers: base, dictionary labels seed 0 (`k-neutral-cl11-s0`), the same read with layers 9-16 limited (`@a3-9-16`), and the
run trained with the limit (`k-plain-a3m-cl11-s0@a3-9-16`).

- **The base already attends mostly far**: in layers 9-16, 0.72 to 0.85 of the attention lies beyond ±3 frames.
- **Fine-tuning does not widen it**: dictionary labels minus base, layers 9-16: -0.028, -0.020, -0.025, -0.011, -0.007, +0.001,
  +0.003, +0.006 (intervals about ±0.001). It reaches slightly less in layers 9-13, not further.
- **Wrong and right productions are read alike**: wrong minus right is at most 0.008 in absolute value in layers 9-16, for the base
  and for the fine-tuned run.
- With the limit at inference, layers 17-21 of the fine-tuned run reach further than the base's (+0.13, +0.07, +0.15, +0.16, +0.09);
  the run trained with the limit much less so (+0.05, +0.01, +0.03, +0.04, +0.03).
- What the papers may say: the limit helps although the fine-tuned layers do not look further than the base's; it works by
  restricting what they can use, not by undoing a learned widening. One fine-tuned run, one corpus; attention weights describe,
  they do not show what the network uses.

## What the app's 4-bit copy loses, and two smarter copies (§4.55, `quant_variants.py`, `onnx_logits.py` on CUDA, `quant_eval.py` → `saa/quantization.json`)

The production recognizer `k-synth-cl11-s0` (fp32: its PyTorch reading, 1 264 MB as ONNX) against three WebGPU-legal files under
`asr/runs/k-synth-cl11-s0/app/`, all read on the GPU. AUC differences within `other_encoder_eval.py`'s resamplings; agreement on the
972 learners' recordings (1 413 786 frames), 95 % over speakers; PER on the 724 « asr-val » utterances, over speakers.

| file | MB | L2-ARCTIC - fp32 | 972 learners - fp32 | KL per frame | same token | PER - fp32, points | SynthAnglish, asked errors flagged |
|---|---|---|---|---|---|---|---|
| fp32 | 1 264 | 0.768 | 0.779 | | | 5.92 % | 0.45 [0.39, 0.52] |
| `model_q4.onnx` (current) | 241.5 | +0.004 [-0.000, +0.007] | -0.000 [-0.003, +0.004] | 0.0254 | 0.9820 | +0.11 [+0.07, +0.17] | 0.46 [0.39, 0.53] |
| `model_q4_mse.onnx` | 246.3 | +0.003 [-0.001, +0.007] | +0.001 [-0.002, +0.004] | 0.0223 | 0.9830 | +0.10 [+0.03, +0.17] | 0.45 [0.39, 0.52] |
| `model_q4_mix8.onnx` | 263.9 | +0.002 [-0.001, +0.006] | -0.001 [-0.003, +0.002] | 0.0165 | 0.9858 | +0.12 [+0.06, +0.18] | 0.45 [0.39, 0.53] |

KL intervals are about ±0.0005 and the same-token shares ±0.0003. Read on the CPU as in Round K, the current file gives +0.004
[+0.001, +0.007] on L2-ARCTIC, the same PER and 0.46 on SynthAnglish: the provider changes nothing.

| Prediction (written before) | Result | |
|---|---|---|
| 1. current file level with fp32 (within ±0.010, intervals within ±0.015) | +0.004 and -0.000, intervals within [-0.003, +0.007] | holds |
| 2. smarter files closer: KL ≤ 3/4 of the current one's, interval of the ratio below 1, more frames agreeing | MSE range: ratio 0.88 [0.86, 0.90], more frames agreeing; 8 bits where sensitive: 0.65 [0.64, 0.66], more frames | holds for the mixed file, fails for the MSE range |
| 3. neither smarter file moves AUC by more than 0.005 from the current one | MSE range -0.001 [-0.005, +0.004] and +0.001 [-0.003, +0.004]; mixed -0.001 [-0.004, +0.002] and -0.001 [-0.003, +0.001] | holds |
| 4. SynthAnglish within 0.03 of fp32 | 0.459, 0.453, 0.453 against 0.455 | holds |
| 5. PER within 0.5 points of fp32, smarter files no farther | +0.11, +0.10, +0.12 points | holds for the first part; the mixed file is 0.01 point farther, below what the resampling resolves |

- **The shipped file costs nothing the corpora can see**: no AUC loss on either corpus, a tenth of a point of PER, the same share
  of SynthAnglish's asked errors flagged. The cost is in the posteriors themselves: 1.8 % of frames change their most probable token.
- **The search of the range (GPTQ's data-free `mse` option) helps little**: an eighth of the KL, not the quarter predicted.
- **22 matrices in 8 bits take away a third of the KL for 22 MB** (+9 %). The sensitivity measure chose the feature projection (the
  largest error, 0.139; §7 had named it), the value projections of layers 11-13, 17, 20, 22, 23, the output of the feed-forward
  blocks of layers 9-15 and the attention outputs of layers 5-8, 10, 13, 18 (cut at 0.082; the output layer, 0.007, is among the
  least sensitive).
- **By the rule fixed before**, all three are candidates, and the app takes `model_q4_mix8.onnx` (SHA-256
  `64beb9e05b51d8cfae630e3d3c1c47170f017ce9b3ee3e3f7bf539919f903742`; the current file `b5dbff75…6ee8`, the MSE file
  `2e102d3f…db55`): the same detection, posteriors a third closer to those the thresholds and papers are computed with.
- **Before shipping, a check this machine cannot make**: ONNX Runtime 1.22's CPU kernel refuses 8-bit MatMulNBits (« Only 4b
  quantization is supported for unpacked compute »); CUDA runs it. The WebGPU kernel of onnxruntime-web 1.31.1 accepts 4 and 8 bits
  (read in its source), but whether its WebAssembly fallback does was not tested. The file must be opened once in the browser on both
  backends; if WebAssembly refuses it, the app keeps `model_q4.onnx`, whose loss is not measurable.
- HQQ was not tried: ONNX Runtime writes its zero points in float, which the WebGPU kernel rejects (§4.55). The CUDA provider needed
  `onnxruntime.preload_dlls()` in this image (its CUDA libraries are PyTorch's pip packages); `onnx_logits.py` now calls it.

## Is the limit's advantage on SynthAnglish a clean-audio effect? (§4.56, reading only, `saa/<prefix>-deg-{clean,phone,room,babble}.json`, local prefix)

The three recognizers read again on the bench's three degraded copies of every take (no training); the threshold is set again in
each condition at 5 % of the British voices' error-free sounds. 660 asked one-sound changes; intervals 95 %, voices then changes
within a voice, for limited − free the same draws for both recognizers (2 000 draws).

| Condition | base | free `k-synth-cl11-s0` | limited `k-synth-a3m-cl11-s0@a3-9-16` | limited − free |
|---|---|---|---|---|
| clean | 0.19 [0.15, 0.23] | 0.46 [0.39, 0.52] | 0.67 [0.61, 0.73] | +0.215 [+0.164, +0.263] |
| phone band | 0.15 [0.12, 0.19] | 0.41 [0.34, 0.47] | 0.61 [0.54, 0.67] | +0.200 [+0.155, +0.244] |
| room | 0.16 [0.12, 0.20] | 0.44 [0.37, 0.50] | 0.66 [0.60, 0.72] | +0.223 [+0.176, +0.271] |
| babble | 0.16 [0.12, 0.20] | 0.45 [0.39, 0.52] | 0.57 [0.51, 0.64] | +0.118 [+0.067, +0.168] |

| Prediction (written before) | Result | |
|---|---|---|
| 1. clean: limited − free +0.21 | +0.215 [+0.164, +0.263] | holds |
| 2. under at least two of three degradations the advantage shrinks to ≤ +0.10 | phone +0.20, room +0.22, babble +0.12: none at or below +0.10 | fails |
| 3. the base below both runs in every condition | 0.15–0.19 against at least 0.41 | holds |

- **The advantage is not a clean-audio effect for band limiting or reverberation**: the phone band costs both runs about the same
  (−0.05 free, −0.06 limited), and these short reflections cost each at most 0.02.
- **Babble is the one degradation that hurts the limited run more**: −0.10 for it, nothing for the free run; its advantage falls
  by close to half (+0.118), not to half, and stays above zero.
- **By the rule written before, the disagreement with the live takes has another cause** than the cleanness of synthetic audio as
  these three degradations imitate it (for instance the live takes' native PER, or what a real microphone and a real learner change
  that these filters do not). Babble, other voices under the voice, is where the limited run is most fragile, and the only hint in
  that direction.

## Same audio, other labels: TIMIT's hand labels make the partner, dictionary labels do not (§4.57, `timit_labels.py`, `queue_timit_control.sh`, `paper/timit_labels_eval.py` → `paper/results/timit-labels.json`)

Two runs, one seed each, the recipe of the earlier controls (XLS-R 300M, learning rate 3e-5, 10 000 steps of 100 s, fp32), on the
same audio: TIMIT TRAIN without the SA sentences (LDC93S1, not redistributed), 3 691 utterances, 462
speakers, 3.14 hours. Five utterances were left out of both sets for sharing four words in a row with a test text. None were left out
for a symbol the vocabulary lacks, a duration, or an empty label. Validation: 671 utterances, 0.57 hour, the 144 TIMIT TEST speakers
outside the core test set (five candidates left out for the same reason). Only the labels differ (asserted: same keys, same audio;
4 347 of the 4 362 label sequences differ).
- `x-xlsr-timitdict-s0`: eSpeak NG en-us labels (57 symbols, 56 heard at least 20 times). Validation PER 4.4 % at the end (best 4.3 %).
- `x-xlsr-timithand-s0`: TIMIT's `.PHN` labels mapped by the fixed table in `timit_labels.py`. Closures are merged with their release,
  and a lone closure is read as its stop. pau, epi and h# are dropped. The flap, the glottal stop, ix → ɨ, ux → ʉ, en → n̩ and el → əl are
  kept; elsewhere the table uses eSpeak's symbols (47 symbols, all heard at least 20 times). Validation PER 11.7 % at the end (best
  11.5 %), on its own hand labels. The two PERs are measured against different labels and are not comparable.

Both are read like the other TIMIT recognizers. Every British unit of the readout spells in both vocabularies (checked before training).
The base's and the public TIMIT recognizer's numbers reproduce `second_opinion.json` exactly.

| change in AUC | L2-ARCTIC (24), paper's score | 972 learners, paper's score | 972, without blank | 972, ranks averaged |
|---|---|---|---|---|
| dictionary run alone − base | −0.064 [−0.081, −0.045] | −0.056 [−0.073, −0.038] | −0.043 [−0.057, −0.027] | |
| hand run alone − base | +0.016 [+0.004, +0.030] | −0.003 [−0.029, +0.019] | −0.007 [−0.033, +0.016] | |
| public TIMIT alone − base | +0.021 [+0.007, +0.037] | +0.007 [−0.013, +0.021] | +0.005 [−0.016, +0.020] | |
| base + dictionary − base | −0.009 [−0.017, +0.000] | −0.005 [−0.012, +0.003] | −0.001 [−0.009, +0.007] | −0.006 [−0.015, +0.003] |
| base + hand − base | +0.029 [+0.021, +0.039] | **+0.019 [+0.004, +0.032]** | +0.017 [+0.001, +0.030] | +0.026 [+0.016, +0.034] |
| base + public TIMIT − base | +0.034 [+0.025, +0.043] | +0.026 [+0.011, +0.034] | +0.024 [+0.008, +0.033] | +0.027 [+0.012, +0.034] |
| (base + hand) − (base + dictionary) | **+0.038 [+0.029, +0.049]** | **+0.025 [+0.010, +0.038]** | +0.017 [+0.002, +0.030] | +0.032 [+0.022, +0.041] |
| (base + public TIMIT) − (base + hand) | +0.004 [−0.001, +0.010] | +0.006 [−0.007, +0.018] | +0.007 [−0.006, +0.020] | +0.000 [−0.010, +0.008] |
| (base + public TIMIT) − (base + dictionary) | +0.043 [+0.032, +0.054] | +0.031 [+0.017, +0.040] | +0.024 [+0.010, +0.034] | +0.033 [+0.020, +0.041] |

L2-ARCTIC without the blank: (base + hand) − (base + dictionary) = +0.036 [+0.028, +0.045]; ranks averaged: +0.032 [+0.024, +0.041].

Where the 972 err (reliable places), the share where the recognizer writes the dictionary phone:
- dictionary run: 66.8 % [61.2, 71.7]
- hand run: 42.7 % [38.7, 46.8]
- public TIMIT recognizer: 44.7 %
- base: 47.7 %

Dictionary run − hand run: +24.1 points [+19.7, +28.4].

**The four predictions hold** (written before the runs):
1. **Held.** The hand-label run averaged with the base gains +0.019 [+0.004, +0.032] on the 972 learners. That is at least the
   +0.013 asked for, and its interval is above zero.
2. **Held.** The dictionary-label run averaged with the base gains −0.005, less than half of the hand run's gain (+0.0095).
3. **Held.** (base + hand) − (base + dictionary) is +0.025 [+0.010, +0.038] on the 972 and +0.038 [+0.029, +0.049] on L2-ARCTIC. It
   holds under the score without the blank and with ranks averaged too.
4. **Held.** Where the 972 err, the dictionary run writes the dictionary phone 66.8 % of the time and the hand run 42.7 %
   (difference +24.1 points [+19.7, +28.4]).

**What it means.** By the rule written before: with the same audio, speakers, encoder and recipe, hand labels make the partner
useful and dictionary labels do not. As a partner our hand-label run reaches about three quarters of the public TIMIT recognizer's
gain on the 972 (+0.019 against +0.026) and most of it on L2-ARCTIC (+0.029 against +0.034): (base + public) − (base + hand) is
+0.006 [−0.007, +0.018] on the 972 and +0.004 [−0.001, +0.010] on L2-ARCTIC; without the blank the public recognizer stays ahead
on L2-ARCTIC, +0.0068 [+0.0005, +0.0133], an interval just above zero (correction 2026-12-14, after a referee: « not
distinguishable » said too much). The dictionary run
behaves like the American control `x-xlsr-us3-s0`: alone about −0.055 below the base, no gain as a partner, and it leans on the
dictionary (66.8 % here against 62.9 % there). One seed per recipe, as fixed in §4.57; no other seed, split, mapping or recipe is run.

**Checks after the results** (exploratory, asked by a referee, 2026-12-14; `paper/timit_labels_more.py` → `timit-labels.json`, 2 000
draws, the readout's own draws). The notation differs as well as the labels: the dictionary vocabulary keeps eSpeak's r-coloured
vowels as single symbols (aɪə, aɪɚ, iə, ɑːɹ, ɔːɹ, ɛɹ, ɪɹ, ʊɹ), the hand table writes vowel + ɹ, and `merged` does not count ɔːɹ as
the British ɔː (the comment of `timit_labels.py` that said otherwise is corrected). In the paragraph this concerns the vowels of
« for » and « store », one reliable unit (192 of the 972 learners' 25 062 errors); left out, (base + hand) − (base + dictionary) is
+0.025 [+0.010, +0.038], unchanged. L2-ARCTIC is scored on consonants. Partner weight chosen in hindsight (as `weights.py`): at its
best the dictionary run gains +0.006 [+0.003, +0.009] (λ 0.15) on the 972 and +0.006 [+0.003, +0.009] (λ 0.15) on L2-ARCTIC; the
hand run +0.022 [+0.012, +0.031] (λ 0.3) and +0.029 [+0.022, +0.039] (λ 0.45); hand at its best − dictionary at its best +0.017
[+0.007, +0.026] and +0.024 [+0.017, +0.032]. The difference survives both checks. Both checks were then recomputed on the GPU
(`paper/timit_labels_more.py` with `gpu_bootstrap.py`, through `run.sh`): identical numbers (largest difference 0.0).

**Seed 1 (§4.59, a deviation from §4.57's last line, predictions written before the runs)** (`paper/timit_labels_gpu.sh 1`, GPU
bootstrap; the GPU port gives seed 0's CPU readout exactly, largest difference 0.0). `x-xlsr-timitdict-s1`, `x-xlsr-timithand-s1`:
- (base + hand) − (base + dictionary): 972 +0.027 [+0.008, +0.043], L2-ARCTIC +0.037 [+0.028, +0.047]; without the blank +0.019
  [−0.002, +0.036] and +0.034 [+0.025, +0.043]; ranks averaged +0.037 [+0.023, +0.048] and +0.033 [+0.026, +0.043].
- base + hand − base: 972 +0.015 [−0.003, +0.029] (not established with this seed), L2-ARCTIC +0.027 [+0.019, +0.036].
- base + dictionary − base: 972 −0.012 [−0.020, −0.002], L2-ARCTIC −0.010 [−0.018, −0.002].
- Where the 972 err, the dictionary phone written: dictionary run 66.9 %, hand run 48.0 % (+18.9 points [+14.8, +23.2]).
- **P1 held** (« (base + hand) − (base + dictionary) is again above zero on the 972 learners with its interval, and positive on
  L2-ARCTIC »). **P2 held** (« the dictionary-label run again writes the dictionary phone more often than the hand-label run where the
  972 err »). The sentence that the labels decide whether the partner helps stays; the paper now says the hand-label partner's own
  gain on the 972 is not established with seed 1 and that the difference's interval without the blank reaches below zero.

## Hand-labelled speech in the app's recipe: TIMIT replayed gives back the app's loss on L2-ARCTIC, not the gain predicted on the 972 learners (§4.58, `finetune.py --extra-set`, `queue_timit_replay.sh`, `paper/timit_replay_eval.py` → `paper/results/timit-replay.json`)

`k-synthtimit-cl11-s0`: the app's `k-synth-cl11-s0` recipe unchanged (from `k-head-cl11-s0`, 2 720 steps of 100 s at 5e-6, fp32,
no augmentation, seed 0, contradictory splices `synth-cl11` at 0.5), plus TIMIT TRAIN with its hand labels (`timithand`, 3 691
utterances, 3.14 h) for a quarter of each epoch's audio, on top of the British and contradictory audio (10.87 h and 10.86 h per
epoch, as before). A quarter is 7.24 h per epoch, more than TIMIT TRAIN holds: the set is passed through about 2.3 times per epoch,
reshuffled at each pass. An epoch is then 1 069 steps instead of 804, so the 2 720 steps make 3 epochs instead of 4 (the checkpoint
is still chosen at the end of each epoch on the British natives' validation PER). One run.

The option was checked before the run, on the CPU without training: the old command, run by the previous `finetune.py` and by the
new one without the option, gives the same rows, the same batches (labels and audio fingerprinted) and the same random state after
the counting pass and each of the 4 epochs. Readout: second_opinion.py's paper score, test sets and 2 000 draws (speakers and words
or prompts, the same draws for every recognizer); the AUC of every draw computed on the GPU (`gpu_bootstrap.py`, equal to
`saa_common.Strata` draw by draw on L2-ARCTIC, and the base's values equal to `second_opinion.json`'s).

| | L2-ARCTIC (24) | 972 learners | SynthAnglish, asked errors flagged | British validation PER | where the 972 err, writes the dictionary phone / the phone heard |
|---|---|---|---|---|---|
| base | 0.787 | 0.785 | 0.19 [0.15, 0.23] | | 0.477 / 0.329 |
| app (`k-synth-cl11-s0`) | 0.768 | 0.779 | 0.45 [0.39, 0.52] | 6.51 % | 0.566 / 0.253 |
| **TIMIT replayed** | **0.784** | **0.785** | **0.49 [0.42, 0.56]** | 7.50 % | 0.571 / 0.271 |
| TIMIT replayed − app | +0.016 [+0.007, +0.025] | +0.006 [−0.003, +0.012] | +0.035 [+0.011, +0.059] | +0.99 point | +0.005 [−0.022, +0.039] / +0.017 [−0.000, +0.034] |
| TIMIT replayed − base | −0.003 [−0.013, +0.008] | +0.000 [−0.012, +0.012] | +0.30 [+0.24, +0.37] | | +0.094 [+0.044, +0.153] / −0.058 [−0.101, −0.022] |

| Prediction (written before) | Result | |
|---|---|---|
| 1. On the 972 learners at least +0.01 over the app, interval above zero; on L2-ARCTIC a positive point estimate | +0.006 [−0.003, +0.012] on the 972; +0.016 [+0.007, +0.025] on L2-ARCTIC | **fails** (the L2-ARCTIC part holds) |
| 2. Writes the dictionary phone on fewer learners' errors than the app | 0.571 against 0.566, +0.005 [−0.022, +0.039] | **fails** |
| 3. British validation PER at most 1 point worse | 7.50 % against 6.51 %, +0.99 point | holds, at the edge |
| 4. On SynthAnglish at least as many asked errors flagged as the app, within 0.02 | +0.035 [+0.011, +0.059] (paired over voices, then changes) | holds |

- **By the rule written before, prediction 1 fails**: hand-labelled American speech at a quarter of the audio does not bring the gain
  predicted on the 972 learners, and no other share is run. It is not a candidate for the app on that rule.
- **What it does instead**: it is level with the base on both human corpora (−0.003 and +0.000, intervals across zero), where the app
  is below it on L2-ARCTIC (−0.019 [−0.029, −0.007]). On L2-ARCTIC it gives back four fifths of the app's loss, as the attention
  limit did (§4.49), at a fifth of the limit's PER cost (+1.0 point against +6.3).
- **Not through the mechanism predicted**: where the 972 err, it writes the dictionary phone as often as the app (0.571 against 0.566),
  far more than the base (0.477). The hand labels did not teach this recognizer to write what it hears on the learners; whatever it
  gains is in the scores, not in the best path.
- **SynthAnglish**: a little above the app (0.49 against 0.45, paired interval above zero), far below the limited run (0.67); it flags
  the normal British variants as often as the app (0.39 of 23); « paired » unchanged (0.83 against 0.84).
- **Limits**: one run, one share. The epoch count fell from 4 to 3 (more audio per epoch for the same steps), so the British speech is
  heard three times instead of four; the PER cost may partly be that. TIMIT is passed about 2.3 times per epoch. The new run's scores
  were computed on 2 CPU cores (the paper's cache, `paper/data/scores`); its bootstrap and written alignments ran on the GPU.

## Paper 1's two claims on SynthAnglish: over-normalisation shows, the second opinion is not specific (§4.61, reading only, `paper/synth_eval.py` → `paper/results/synthanglish.json`)

Reading only, on the GPU (`run_x.sh`, the bench runner, with the set's local file prefix as argument): the four TIMIT-audio runs'
outputs on the 1 429 takes were written first (fp32, one take at a time); every other output was on disk. 660 asked changes by 30
voices, all scored by every recognizer (431 on consonants). Paper 1's score (summed by broad phone, blank among the competitors);
intervals: 2 000 paired draws of voices, then changes within a voice (`gpu_bootstrap.two_stage_weights`), seeds resampled for the
three-seed arm. The errors were asked of the voices; nobody checked that they were realised.

**Written at asked errors** (share of asked changes where the greedy output has the dictionary phone / the asked phone):

| | dictionary phone | asked phone | dictionary phone, consonants |
|---|---|---|---|
| base | 0.386 [0.317, 0.457] | 0.479 | 0.364 |
| dictionary labels (`k-neutral-cl11`, 3 seeds) | 0.485 [0.415, 0.557] | 0.452 | 0.446 |
| public TIMIT recognizer | 0.261 [0.204, 0.319] | 0.533 | 0.244 |
| TIMIT audio, dictionary labels, seed 0 / 1 | 0.367 / 0.386 | 0.479 / 0.486 | 0.334 / 0.355 |
| TIMIT audio, hand labels, seed 0 / 1 | 0.238 / 0.252 | 0.521 / 0.511 | 0.209 / 0.214 |
| dictionary labels − base | **+0.099 [+0.066, +0.134]** | −0.027 [−0.059, +0.006] | +0.082 [+0.043, +0.123] |
| TIMIT audio, dictionary − hand, seed 0 | **+0.129 [+0.092, +0.171]** | −0.042 [−0.080, −0.005] | +0.125 [+0.079, +0.175] |
| TIMIT audio, dictionary − hand, seed 1 | **+0.135 [+0.099, +0.176]** | −0.024 [−0.066, +0.015] | +0.142 [+0.098, +0.189] |
| public TIMIT recognizer − base | −0.126 [−0.175, −0.078] | +0.055 [+0.018, +0.093] | −0.121 [−0.175, −0.063] |

**Flagged at 5 % of the British voices' error-free phones** (share of asked changes):

| | flagged | − base |
|---|---|---|
| base | 0.199 [0.159, 0.241] | |
| dictionary labels alone (3 seeds) | 0.424 | +0.225 [+0.167, +0.284] |
| public TIMIT recognizer alone | 0.438 | |
| base + public TIMIT recognizer | 0.479 | **+0.280 [+0.220, +0.340]** |
| base + dictionary labels (3 seeds) | 0.467 | +0.269 [+0.209, +0.330] |
| base + TIMIT audio, dictionary labels, seed 0 / 1 | 0.453 / 0.433 | +0.255 / +0.235 |
| base + TIMIT audio, hand labels, seed 0 / 1 | 0.450 / 0.438 | +0.252 / +0.239 |
| base + TIMIT recognizer − base + dictionary labels | | +0.012 [−0.022, +0.044] |
| base + hand − base + dictionary, seed 0 | | −0.003 [−0.034, +0.030] |
| base + hand − base + dictionary, seed 1 | | +0.004 [−0.030, +0.037] |

| Prediction (written before) | Result | |
|---|---|---|
| 1. Dictionary labels write the dictionary phone more often than the base, at least +7.6 points, interval above zero | +9.9 [+6.6, +13.4] points | holds |
| 2. With each seed, TIMIT audio with dictionary labels writes it more often than with hand labels, at least +9.5 points, interval above zero | +12.9 [+9.2, +17.1] and +13.5 [+9.9, +17.6] | holds |
| 3. Base + TIMIT recognizer flags more asked errors than the base, at least +0.018, interval above zero | +0.280 [+0.220, +0.340] | holds |
| 4. With each seed, base + hand-label run flags more than base + dictionary-label run, interval above zero | −0.003 [−0.034, +0.030] and +0.004 [−0.030, +0.037] | **fails** |
| 5. Base + TIMIT recognizer flags more than base + dictionary labels, interval above zero | +0.012 [−0.022, +0.044] | **fails** |

- **Over-normalisation is there where errors were asked**: dictionary labels make the recognizer write the dictionary phone more
  often (+9.9 points, against +15.3 on the 972 learners), and on the same TIMIT audio dictionary labels against hand labels do the
  same with both seeds (+12.9 and +13.5, against +24.1 and +18.9 on learners). The hand-label runs and the public TIMIT recognizer
  write it less often than the base, as on learners (there: 42.7 / 48.0 % and 44.7 % against 47.7 %). The same holds on consonant
  changes alone.
- **The second opinion is not specific on this set**: every partner, whatever its labels, lifts the base by about a quarter of all
  asked errors (+0.23 to +0.28), so prediction 3 holds by a margin that means nothing about labels, and 4 and 5 fail. The base alone
  flags few asked errors here (0.20), and a recognizer fitted to British voices alone already flags twice as many (0.42); paper 3
  found that the output layer alone does most of this, by moving where the threshold falls. This set does not separate partners
  by their labels; it neither supports nor contradicts paper 1's learner result on that point.
- **For paper 1**: a paragraph stating both results with the caveat is in `paper/generated/synth-paragraph.tex` (values `sy.*`
  from `make_tables.py`); no claim on learners changes. Under paper 1's score the base flags 0.199, against 0.19 under the bench's
  own (unmerged) score in paper 3.
- **Rerun 2026-12-14 after the gpu_score.Merger fix** (see the MaxLogit section): the first reading summed one real output into
  every short merged group of the recognizers whose vocabulary lists fewer symbols than they write (the public TIMIT recognizer and
  the four TIMIT-audio runs). Rerun once, same command and prefix: the written shares did not move (greedy outputs do not use the
  merge); among the flagged shares only the TIMIT recognizer alone (0.435 → 0.438) and seed 1 of the TIMIT-audio runs moved (base +
  dictionary 0.432 → 0.433, base + hand 0.439 → 0.438; hand − dictionary pair +0.008 [−0.026, +0.040] → +0.004 [−0.030, +0.037]).
  Every other number within 0.0005; every verdict, prediction outcome and sentence of this section stands. The tables above give
  the rerun's values.

## What flows from far frames: the norm-based reach does not widen either (§4.62, reading only, `mech_attention_norm.py` on CUDA → `saa/mech-attention-norm.json`)

The same 300 L2-ARCTIC utterances, 5 717 scored consonants (983 heard wrong) and 24 speakers as the raw-weight analysis; centre
frames from a CUDA forced alignment of the base's stored outputs (gpu_score.py's recursion), which gives the same positions. Contribution
of frame s to the attention output at t: ||sum_h A^h_ts (x_s W_V^h + b_V^h) W_O^h|| (Kobayashi et al. 2020). Base and dictionary
labels seed 0, no limit. Intervals: 2 000 draws of speakers on the GPU (torch generator, seed 0). A first launch was stopped (its
alignment and bootstrap ran on the CPU); the script was ported to CUDA and run once; its base numbers equal the stopped run's.

Checks: the contributions rebuild the attention output within 2.1e-6 (base) and 1.9e-6 (fine-tuned) of its largest value; the raw
shares reproduce `mech-attention.json` (base, layers 9-16: 0.757, 0.814, 0.766, 0.844, 0.853, 0.755, 0.717, 0.790).

| layers 9-16 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| base, norm share beyond ±3 | 0.706 | 0.799 | 0.784 | 0.814 | 0.853 | 0.726 | 0.656 | 0.731 |
| dictionary labels, norm share | 0.687 | 0.790 | 0.777 | 0.808 | 0.846 | 0.728 | 0.646 | 0.732 |

| Prediction (written before) | Result (mean over layers 9-16) | |
|---|---|---|
| 1. base: norm share below raw share, interval below zero | -0.028 [-0.030, -0.027] (norm 0.759, raw 0.787) | holds |
| 2. dictionary labels - base, norm share: at least +0.01, interval above zero | -0.007 [-0.0075, -0.0064] (raw: -0.010 [-0.011, -0.009]) | fails |
| 3. wrong - right norm share within ±0.01 at each layer 9-16, both recognizers | largest 0.017 (layers 14-15, both recognizers) | fails |

- **The contrast stays**: measured by what flows, fine-tuning makes layers 9-16 reach slightly *less* far, not further, as the raw
  weights said. The window's gain is not the undoing of a learned widening; what fine-tuning changes is what these layers do with
  distant frames, not how much they take from them.
- Far frames send smaller vectors than near ones in the base (prediction 1), so weights overstate the far share by about 0.03.
- Wrong and right productions differ by up to 0.017 in layers 14-15 (wrong ones draw slightly more from far frames), more than
  predicted; small, and not read further.
- For paper 3: §4.4 states that neither reading shows a widening and that the paradox stays open; predictions in its appendix table.

## The pair distilled into one recognizer: the pool fails the gate on the 972 learners, no student is trained (§4.60, `distill_identity.py`, `paper/distill_eval.py --gate` → `paper/results/distill-gate.json`)

**Is the pair one distribution?** No, not exactly (`distill-identity.json`, the first 100 of the 972, before the protocol). The
paper's score aligns each recognizer on its own posteriors and takes the best competitor in each apart. So the mean of two scores is
not the score of the two recognizers' log-linear pool, although the normaliser cancels in each ratio. On 18 100 reliable units the
pool scored as one recognizer differs from the pair by 0.46 on average and by up to 17.3. The scores' standard deviation is 3.30
and the correlation 0.958. Alignment and the maximum each account for about half. The arithmetic mean of the posteriors is farther
(0.70). The two runs' spikes coincide on 84 % of the free run's non-blank frames. Round 9's pair (the base and KoelLabs') coincides
on 58 %.

**Step 1, the pool read as one recognizer** (no training; second_opinion.py's tests and 2 000 draws, every score and AUC on the
GPU). The GPU scores equal the CPU caches to 7e-15 for the base, the app's run and the limited run. The pair's AUCs reproduce
`two-readings.json` (0.8011 and 0.7968).

| AUC, paper's score | L2-ARCTIC (24) | 972 learners | L2-ARCTIC, held-out learners on new sentences (reported) |
|---|---|---|---|
| base | 0.787 | 0.785 | 0.793 |
| `k-synth-cl11-s0` (the app's run) | 0.768 | 0.779 | 0.761 |
| limited run | 0.794 | 0.779 | 0.787 |
| pair (mean of the two scores) | 0.801 | 0.797 | 0.794 |
| **pool (one distribution)** | **0.798** | **0.789** | 0.790 |
| pool − app's run | **+0.030 [+0.022, +0.039]** | **+0.009 [−0.000, +0.019]** | +0.029 [+0.001, +0.056] |
| pool − pair | −0.003 [−0.007, +0.000] | −0.008 [−0.012, −0.005] | −0.004 [−0.021, +0.009] |
| pool − base | +0.011 [−0.001, +0.025] | +0.004 [−0.006, +0.014] | −0.004 [−0.042, +0.036] |
| pair − app's run | +0.033 [+0.026, +0.041] | +0.017 [+0.008, +0.027] | +0.033 [+0.009, +0.057] |

Without blank (reported, not predicted): pool − app's run is +0.031 [+0.022, +0.040] on L2-ARCTIC and +0.013 [+0.004, +0.022] on
the 972; pool − pair is −0.002 and −0.001. Greedy PER on the 724 « asr-val » utterances: app's run 5.9 % [5.1, 6.7], pool 7.9 %
[7.0, 8.8], limited run 12.6 % [11.0, 14.3].

| Prediction (written before) | Result | |
|---|---|---|
| Gate (prediction 1, first part): pool above `k-synth-cl11-s0` on both corpora, intervals excluding zero, by at least +0.017 (L2-ARCTIC) and +0.009 (972) | L2-ARCTIC +0.030 [+0.022, +0.039]; 972 +0.0092 [−0.0002, +0.0190] | **fails** on the 972 (the point estimate reaches +0.009; the interval touches zero) |
| 1, second part: pool − pair at least −0.010 on both corpora | −0.003 and −0.008 | holds |
| 2 to 7 (the student, its PER, its distance to the pool, its 4-bit copy) | not read: no student was trained | not tested |

- **By the rule written before, no student is trained** and the app keeps `k-synth-cl11-s0`. The app rule was not reached.
- **Where the pair's gain survives as one distribution**: on L2-ARCTIC almost all of it (+0.030 of +0.033). On the 972 learners only
  half (+0.009 of +0.017), and not apart from zero. There the pool is level with the base (+0.004).
- **The pair's surplus on the 972 is in reading each recognizer at its own spikes and taking each one's best competitor apart.**
  The fusion is half-way between round 9 (spikes apart, the whole gain lost) and an identity (spikes shared, nothing lost): with 84 %
  of spikes shared, the frame-level fusion keeps nine tenths of the gain on L2-ARCTIC and half on the 972.
- **What a student could have reached is bounded by the pool**: by the gate, distilling it into one network can at best bring the
  app's run to +0.030 on L2-ARCTIC and +0.009 on the 972. That gain on the 972 is not established, at a native PER two points
  higher.
- The option `finetune.py --distill` is in place and checked (`distill_check.py`: without it, every batch and the four random
  generators' states are those of the previous code over all 2 720 steps and the validations; with it, the student sees
  `k-synth-cl11-s0`'s batches). The harness ran finetune's data pipeline on the CPU (about two cores) with stand-in models. That
  was before the owner's GPU-only rule was enforced.
- No other recipe is run after these numbers.

## Paper 2's rules under controlled degradation; strict with diagnosis; MCC over places (§4.64, reading only, `paper_f1/f1_controls.py` on CUDA → `paper_f1/results/f1-controls.json`)

The scorer was ported to CUDA (`paper_f1/f1_gpu.py`: f1_protocol.align with its traceback, and judge's count walk). Before any
new number was read, it found again the stored five F1s, DER and PER of every output in f1-public.json (and of the padding at
p = 1), and the stored paired difference released − base, point and interval, within 2e-6. 47 700 file scorings. The supervised
first run (`GPU_VERIFY=1`) was not stopped by the watchdog. run.sh then exited with 1 after the container had finished: `docker stats`
on a container that was already gone fails under `set -e`. The result file had been written by then.

**(a) The annotators' transcription, degraded** (F1 %, one draw per rate; oracle = the heard phones, with their few ERR tokens):

| Rule | oracle | subst. 0.4 | ins. 0.4 | del. 0.4 | falls (S, I, D) |
|---|---|---|---|---|---|
| usual | 99.7 | 45.1 | 99.4 | 44.6 | S, D (insertions: 99.6, 99.5, 99.6, 99.4, not at every step) |
| intermediate | 99.7 | 44.6 | 42.4 | 44.6 | S, I, D |
| strict | 98.3 | 42.7 | 42.0 | 43.5 | S, I, D |
| places only | 99.5 | 43.3 | 98.0 | 43.8 | S, I, D (insertions: −1.5 points at 0.4) |
| heard phone | 98.0 | 29.4 | 93.8 | 32.5 | S, I, D (insertions: −4.2 points at 0.4) |
| strict with diagnosis | 94.0 | 25.3 | 25.6 | 22.9 | S, I, D |
| MCC over places | 0.994 | 0.391 | 0.976 | 0.403 | S, I, D (insertions: −0.017 at 0.4) |

"Falls" means: lower at each of the four rates (0.05, 0.1, 0.2, 0.4) than at the one before, and the paired 0.4 − oracle
interval below zero.

**(b) Strict with diagnosis and MCC on the paper's outputs.** Released 31.9 (MCC 0.46), base 24.0 (0.30), retrieval 1.3 (0.21),
other learners' errors 27.5 (0.30), all 39 phones 0.0 (−0.002), empty 6.1 (0).

| Paired difference | strict with diagnosis (points) | MCC |
|---|---|---|
| retrieval − released | −30.6 [−40.0, −21.5] | −0.25 [−0.30, −0.19] |
| released − base | +8.0 [+3.5, +11.3] | +0.16 [+0.11, +0.20] |
| released − other learners' errors | +4.4 [−1.9, +10.5] | +0.16 [+0.08, +0.22] |
| 1 / 2 / 4 random phones per phone − base | −22.9 / −23.6 / −23.8, all intervals below zero | −0.020 / −0.034 / −0.073, all below zero |

| Prediction (§4.64, written before) | Outcome |
|---|---|
| 1. Oracle: usual, intermediate, heard 100; strict, strict with diagnosis ≥ 95; places ≥ 97 | **fails**: usual and intermediate 99.7, heard 98.0, strict with diagnosis 94.0 (the usual walk judges deletions through the canonical alignment, which can pair a deleted phone with a neighbour of the same identity) |
| 2. Substitutions and deletions: all six rules fall | holds |
| 3. Insertions: intermediate, strict, strict with diagnosis fall by > 20; usual and heard within 1 point, places within 3 | **fails** on the heard-phone rule (−4.2); the rest holds |
| 4. Substitutions: usual loses less than heard, strict less than strict with diagnosis | holds (point estimates) |
| 5. Strict with diagnosis passes T1 | holds |
| 6. Strict with diagnosis: retrieval < released, released > base, released > other learners' errors | **fails** on the last (+4.4 [−1.9, +10.5]); the first two hold |
| 7. MCC 0 for empty and all-39; padding lowers the base's MCC | holds (all-39: −0.002) |
| 8. MCC falls with substitutions and deletions, not with insertions | **fails**: it falls with insertions too, by 0.017 at 0.4 |

- **Insertions separate the rules.** The usual F1 hardly moves with random insertions. Rules that count added phones lose more
  than 55 points at rate 0.4. The heard-phone and places-only rules fall a little but steadily.
- **Strict with diagnosis passes T1, separates the released hypotheses from the base and fails T2.** MCC over places passes both
  tests on these outputs.
- Paper 2 now has these two measures as columns of its main table, the oracle rows, a short subsection, a sentence in the
  protocol and the expectations in its appendix.

## A random mask of the same size gives most of the local mask's gain beyond the base's (§4.63, reading only, `logits.py @r3-9-16-<draw>`, `mech_random_mask.py` → `saa/random-mask.json`)

Layers 9-16, each row keeping as many keys as the ±3 band, drawn uniformly over the utterance; draw d with dictionary-label
seed d, and the base under each draw. AUC differences, 1000 paired draws (window_eval.py's). The local readings found
windows.json again within 1e-4.

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| L2-ARCTIC: base, random − free | −0.011 [−0.025, +0.005] | −0.009 [−0.023, +0.007] | −0.009 [−0.023, +0.006] |
| L2-ARCTIC: fine-tuned, random − free | +0.017 [+0.004, +0.032] | +0.016 [+0.003, +0.031] | +0.015 [+0.003, +0.027] |
| L2-ARCTIC: G random | +0.028 [+0.015, +0.042] | +0.025 [+0.011, +0.038] | +0.024 [+0.011, +0.036] |
| L2-ARCTIC: G local | +0.039 [+0.028, +0.052] | +0.040 [+0.028, +0.053] | +0.039 [+0.028, +0.051] |
| L2-ARCTIC: G local − G random | +0.011 [+0.002, +0.021] | +0.015 [+0.006, +0.025] | +0.015 [+0.007, +0.024] |
| L2-ARCTIC: fine-tuned, local − random | +0.026 [+0.015, +0.038] | +0.028 [+0.017, +0.039] | +0.028 [+0.019, +0.039] |
| SAA: base, random − free | −0.077 [−0.097, −0.055] | −0.076 [−0.097, −0.054] | −0.078 [−0.098, −0.055] |
| SAA: G random | +0.012 [−0.007, +0.030] | +0.018 [+0.000, +0.036] | +0.018 [+0.001, +0.037] |
| SAA: G local − G random | +0.020 [+0.007, +0.034] | +0.015 [+0.003, +0.027] | +0.014 [+0.002, +0.027] |
| SAA: fine-tuned, local − random | +0.066 [+0.048, +0.082] | +0.060 [+0.042, +0.077] | +0.061 [+0.045, +0.078] |

| Prediction (§4.63, written before) | Outcome |
|---|---|
| 1. The random mask costs the base more than 0.02, interval below zero, both corpora, every draw | **fails** on L2-ARCTIC (about −0.01, intervals hold zero); holds on SAA (about −0.077) |
| 2. G local − G random > 0, interval above zero, L2-ARCTIC, every seed | holds (+0.011, +0.015, +0.015) |
| 3. Locally limited fine-tuned model above the randomly limited one, both corpora, every seed | holds |
| 4. G random > 0 on L2-ARCTIC for at least two seeds | holds (all three, intervals above zero) |

- **Most of the mask's gain beyond the base's is generic.** A random mask of the same size gives 61-71 % of G on L2-ARCTIC. On
  its own it raises the fine-tuned run's AUC there by +0.015 to +0.017. The base hardly moves under it.
- **The local mask is still specific.** It exceeds the random one by +0.011 to +0.015 on L2-ARCTIC and +0.014 to +0.020 on SAA,
  every interval above zero.
- Paper 3 now says this in Section 4.2, the abstract, the contributions, the conclusion and the limitations. The appendix lists
  the four predictions.
- The supervised first run completed; run.sh exited 1 afterwards, the same `docker stats`/`set -e` race as for f1_controls.py.
  The result file had been written.

## The head trained directly on TIMIT's hand labels: below the distilled head (§4.68, `head_ctc.py`, `paper/head_ctc_eval.py` → `paper/results/head-ctc.json`)

One run, seed 0, the distilled head's architecture and budget (9 608 steps of 16 utterances, about 42 passes over the 3 691
utterances of `timithand`), CTC on TIMIT's hand labels, final weights. TIMIT validation PER 13.7 % from step 2 402 to the end
(validation CTC loss rising from 0.41 to 0.92: the head overfits the 3.1 h; the protocol keeps the final weights).
`x-xlsr-timithand-s0`, the whole XLS-R model fine-tuned on the same labels, reached 11.5 %. Mixture weights: spread over layers
7-17 (largest 0.095 at layer 7, 0.093 at layer 15), unlike the distilled head's peak at 17. Weights stay internal. Paper's score;
2 000 paired draws of second_opinion.py.

| | New learners (972) | L2-ARCTIC, 6 held out, new sentences | L2-ARCTIC (24)¹ | French (43) |
|---|---|---|---|---|
| CTC head alone − base | −0.014 [−0.038, +0.005] | +0.004 [−0.021, +0.037] | +0.001 [−0.009, +0.013] | −0.017 [−0.062, +0.024] |
| base + CTC head − base | +0.002 [−0.016, +0.016] | +0.015 [−0.006, +0.044] | +0.011 [+0.002, +0.021] | −0.004 [−0.042, +0.033] |
| base + distilled head − base | +0.019 [+0.005, +0.028] | +0.024 [+0.005, +0.044] | +0.030 [+0.022, +0.039] | +0.022 [−0.006, +0.053] |
| (base + CTC head) − (base + distilled head) | −0.017 [−0.032, −0.003] | −0.009 [−0.025, +0.013] | −0.019 [−0.027, −0.012] | −0.026 [−0.066, +0.008] |
| (base + CTC head) − (base + hand-label XLS-R run) | −0.018 [−0.026, −0.011] | −0.014 [−0.032, +0.010] | −0.019 [−0.026, −0.011] | −0.030 [−0.060, −0.005] |
| ranks averaged: base + CTC head − base | +0.015 [+0.003, +0.022] | +0.020 [+0.005, +0.040] | +0.016 [+0.010, +0.022] | +0.011 [−0.013, +0.035] |
| ranks averaged: (base + CTC head) − (base + distilled head) | −0.004 [−0.012, +0.005] | −0.002 [−0.014, +0.012] | −0.012 [−0.017, −0.006] | −0.010 [−0.042, +0.017] |

¹ 12 of the 24 learners' untranscribed speech was in the distilled head's training audio: the fair L2-ARCTIC comparison is
the held-out column.

Where the new learners err, the share at which each writes the dictionary phone: base 47.7 %, distilled head 38.6 %, CTC head
40.6 % (−7.1 points from the base [−13.3, −0.1]).

| Prediction (§4.68, written before) | Outcome |
|---|---|
| 1. base + CTC head − base positive on the new learners (point) | holds, barely: +0.002, interval [−0.016, +0.016] |
| 2. Below the distilled head as a partner, new learners and held-out new sentences (points) | holds: −0.017 [−0.032, −0.003] and −0.009 [−0.025, +0.013] |
| 3. CTC head writes the dictionary phone less often than the base (point) | holds: −7.1 points [−13.3, −0.1] |

- **Distillation through the second encoder carries something that 3.1 h of hand labels on the frozen base do not.** Under the
  paper's score the CTC head brings no established gain on the new learners and is below the distilled head there (interval
  below zero). It does write the dictionary phone less often than the base, as the hand-label runs do.
- **Part of the gap is scale, not ranking.** With ranks averaged instead of scores, the CTC head's pair gains +0.015 on the new
  learners and its gap to the distilled head's pair is not established (−0.004 [−0.012, +0.005]). The CTC head alone is weaker
  than the base there (−0.014), and its scores, from a head that overfits its 3.1 h, weigh more in a plain average.
- The two heads also differ in audio (20.8 h with learners against 3.1 h of American read speech); this run does not separate
  the second encoder from the amount and kind of audio.
- The CTC head was first scored with gpu_score.Merger before its fix (see the MaxLogit section below); rescored after it, every
  number above moved by at most 0.001 (held-out bounds only), and no outcome changed. The table gives the rescored values.

## Value zeroing reads a small widening of the middle layers' reach (§4.65, reading only, `mech_value_zeroing.py` on CUDA → `saa/mech-value-zeroing.json`)

These are the positions of §4.62 (300 utterances, 5 717 centre frames, 983 wrong) with 2 000 speaker draws. Zeroing the value
of frame s changes the attention output at t by exactly −c_ts, and the rest of the layer is rebuilt in float64 within 8e-7 of
its stored output. The numbers are means over layers 9-16.

| | base | dictionary labels s0 | difference |
|---|---|---|---|
| value-zeroing share beyond ±3 frames | 0.501 [0.493, 0.509] | 0.511 [0.503, 0.519] | +0.0103 [+0.0088, +0.0116] |
| group score (1 − cos, all frames beyond ±3 zeroed) | 0.0220 | 0.0236 | +0.0016 [+0.0014, +0.0018] |
| wrong − right share | +0.031 [+0.013, +0.046] | +0.031 [+0.014, +0.046] | |

| Prediction (§4.65, written before) | Outcome |
|---|---|
| 1. Dictionary labels − base, share beyond ±3: at least +0.01, interval above zero | holds, barely (+0.0103) |
| 2. Group score moves the same way, interval above zero | holds |
| 3. Wrong − right within ±0.01 | **fails** (+0.031 for both: wrong productions draw more from far frames, under both recognizers) |

- **Value zeroing finds a widening the attention measures miss, but it is small.** The share rises by 0.010 on a share of 0.50,
  about 2 %. Raw weights and norm-based contributions showed none (§4.62). The far frames' contribution through the residual
  stream and the feed-forward block is what moves.
- Together with §4.63 (most of the mask's gain beyond the base's is generic), paper 3 no longer says that the mask cannot be
  undoing a widening. It says the widening seen through the whole layer is small and that the specific part of the gain is
  small too.
- The supervised first run completed (exit 0); the script is marked GPU-VERIFIED.

## A trained linear probe agrees with the centroid probe: fine-tuning lowers it at no layer (§4.66, reading only, `latent_probe.py` on CUDA → `saa/latent-probe.json`)

The data and protocol are latent_errors.py's: 143 sounds, 25 590 wrong and 119 555 right productions, five folds of learners,
and speaker and sound draws. Each probe is one logistic regression per layer over all sounds (L2 1e-3, L-BFGS 100 iterations,
balanced classes, standardised on the training folds). The scores are held-out logits, and the AUC is taken within each sound.

| layer | base probe | base centroid oracle | dictionary labels − base | contradictions − base |
|---|---|---|---|---|
| 0 | 0.573 | 0.564 | +0.000 [−0.000, +0.000] | +0.000 |
| 12 | 0.649 | 0.639 | +0.004 [−0.004, +0.010] | +0.003 |
| 18 (base's best) | 0.678 [0.659, 0.697] | 0.663 | +0.007 [+0.000, +0.013] | +0.008 [+0.001, +0.014] |
| 24 | 0.660 | 0.663 | +0.006 [−0.001, +0.014] | +0.010 [+0.004, +0.017] |

Shuffled labels give 0.478 to 0.488.

| Prediction (§4.66, written before) | Outcome |
|---|---|
| 1. Base: probe ≥ centroid oracle at every layer 8-24 | **fails** at layer 24 (0.660 against 0.663); holds at 16 of 17 |
| 2. Shuffled labels within 0.47-0.53 | holds |
| 3. Dictionary labels − base below zero at layer 24, not below at 1-8 | **fails**: +0.006 [−0.001, +0.014] |
| 4. A first layer from which the difference stays below zero, in 9-24 | **fails**: there is none |

- **A trained linear probe does not see the loss either.** No layer is lower after fine-tuning. Several layers are slightly
  higher (6, 11, 17, 18 for dictionary labels, with intervals above zero). The probe agrees with the centroid.
- The separation that detection loses stays linearly decodable from the encoder. The loss is in how the output layer reads it.
  This agrees with the output-drift result. Retraining an output layer on the frozen fine-tuned encoder would test this
  directly; it has not been run.
- The shuffled AUC sits slightly below one half (0.48): with held-out folds a probe fitted to noise anticorrelates a little.
  It is the known answer, not an error.
- The supervised first run completed (exit 0); the script is marked GPU-VERIFIED.

## Paper 1 under MaxLogit: every claim holds, with smaller effects (§4.67, reading only, `paper/maxlogit_eval.py` → `paper/results/maxlogit.json`)

GOP_MaxLogit (Parikh et al. 2025, Eq. 3): minus the largest pre-softmax logit of the canonical phone over its aligned frames, merged
symbols by log-sum-exp of their logits, the paper's alignment. The outputs of `k-neutral-cl11-s0` (Archive, L2-ARCTIC) and
`k-synth-cl11-s0` (Archive), deleted after their scores were cached, were written again by logits.py from the same checkpoints.
Check: the paper's own score recomputed from these outputs and alignments equals the cached one for all 15 runs on the three
corpora (largest difference 5e-15). Pairs: scores averaged (Eq. 2), and ranks averaged. 2 000 paired draws of second_opinion.py.

| Change in AUC, MaxLogit | New learners (972) | L2-ARCTIC (24) | French (43) | Paper's score, new learners |
|---|---|---|---|---|
| Dictionary labels − base (3 seeds) | −0.021 [−0.032, −0.008] | −0.022 [−0.033, −0.012] | −0.011 [−0.048, +0.029] | −0.035 |
| Contradictions − dictionary | +0.020 [+0.011, +0.028] | +0.018 [+0.013, +0.024] | +0.017 [+0.002, +0.031] | +0.029 |
| Base + dictionary − base | −0.000 [−0.006, +0.006] | +0.001 [−0.005, +0.007] | +0.007 [−0.014, +0.031] | −0.005 |
| Base + TIMIT − base | +0.017 [+0.006, +0.026] | +0.030 [+0.021, +0.039] | +0.027 [+0.001, +0.055] | +0.026 |
| Base + TIMIT − (base + dictionary) | +0.018 [+0.003, +0.029] | +0.029 [+0.020, +0.038] | +0.020 [−0.007, +0.048] | +0.031 |
| Base + TIMIT − (base + British control) | +0.015 [−0.002, +0.026] | +0.022 [+0.010, +0.032] | +0.016 [−0.013, +0.041] | +0.031 |
| Base + TIMIT − (base + American control) | +0.015 [+0.002, +0.025] | +0.036 [+0.026, +0.048] | +0.018 [−0.008, +0.043] | +0.031 |
| Base + head − base (L2-ARCTIC: 6 held out, new sentences) | +0.011 [−0.000, +0.021] | +0.029 [+0.004, +0.058] | +0.022 [−0.012, +0.058] | +0.019 |
| TIMIT audio, hand − dictionary pair, seed 0 | +0.015 [+0.001, +0.027] | +0.031 [+0.023, +0.040] | +0.016 [−0.018, +0.046] | +0.025 |
| TIMIT audio, hand − dictionary pair, seed 1 | +0.013 [−0.003, +0.026] | +0.027 [+0.020, +0.036] | +0.014 [−0.021, +0.044] | +0.027 |

With ranks averaged, the pairs on the new learners: base + TIMIT − base +0.021 [+0.010, +0.029]; hand − dictionary pair
+0.025 [+0.013, +0.034] (seed 0) and +0.023 [+0.009, +0.035] (seed 1); base + head − base +0.013 [+0.002, +0.022]. The base alone:
AUC 0.785 under MaxLogit against 0.785 under the paper's score on the new learners (difference −0.000 [−0.009, +0.009]), 0.784
against 0.787 on L2-ARCTIC (−0.003 [−0.009, +0.004]).

| Prediction (§4.67, written before) | Outcome |
|---|---|
| 1. Dictionary labels − base below zero on both test sets, interval below zero on one | holds (both intervals below zero) |
| 2. Base + TIMIT − base positive on both, interval above zero on the new learners | holds |
| 3. TIMIT partner above the dictionary-label, British and American partners on the new learners (points) | holds (+0.018, +0.015, +0.015) |
| 4. Hand-label pair above dictionary-label pair on the new learners, both seeds (points) | holds (+0.015, +0.013; seed 1's interval holds zero) |
| 5. The base ranks less well under MaxLogit than under the paper's score on both test sets | holds on the points only (−0.000 and −0.003), neither established |
| 6. Pairs where averaged scores and averaged ranks disagree in sign | one: base + American control − base on the new learners (+0.002 / −0.001), both near zero |

- **Every claim of the paper keeps its sign under MaxLogit.** The effects are smaller: the loss of fine-tuning is about 0.02
  instead of 0.035 on the new learners, the TIMIT partner's gain +0.017 instead of +0.026; three intervals that excluded zero
  under the paper's score now touch it (British control comparison, head on the new learners, seed 1 of the label-only pair).
- Raw logits of two models do not share a scale; with ranks averaged the pairs' gains come back to the paper's size.
- First run of this readout used gpu_score.Merger before a fix (a short merged group summed a real output column when a
  recognizer's vocabulary lists fewer symbols than it writes). Rerun after the fix: every MaxLogit number moved by at most 0.001;
  the check above (paper's score equal to the cache) holds only after the fix.

## Maximum-entropy CTC on the dictionary-label recipe: detection falls further, the dictionary phone stays (§4.69, `finetune.py --entropy-beta 0.2`, `paper/entropy_eval.py` → `paper/results/entropy.json`)

One run, `k-entropy-cl11-s0`: `k-neutral-cl11-s0`'s recipe and seed with the loss (1 − β)·CTC − β·H, β = 0.2, H the entropy of the
posterior over each utterance's alignments (Liu et al. 2018's recursion, `alignment_entropy` in finetune.py). Before the run,
`check_entropy_ctc.py` (GPU) checked the recursion on random batches against torch's CTC (log p within 2e-6) and against an
enumeration of every alignment (entropy within 1.3e-5), with finite gradients. With the option off, a 6-step run of the new
finetune.py and two of the previous one (same command) agree at epoch 0 exactly and after training within the run-to-run spread of
the previous code with itself (train loss 0.9736 / 0.9736 / 0.9737; the GPU's CTC backward is not deterministic); the option draws
nothing from any random generator. Training: 2 720 steps as the recipe; train alignment entropy per phone rose from 0.44 (step 100)
to 1.28 (step 2 700). Chosen epoch 4: validation PER 6.36 % (dictionary labels seed 0: 6.29 %), validation frame entropy 0.298 (0.0705),
blank share 0.616 (0.769).

| Change in AUC (paper's score) | New learners (972) | L2-ARCTIC (24) | French (43) |
|---|---|---|---|
| entropy run − base | −0.071 [−0.089, −0.052] | −0.066 [−0.085, −0.048] | −0.067 [−0.113, −0.015] |
| entropy run − dictionary labels (3 seeds) | −0.037 [−0.050, −0.022] | −0.027 [−0.041, −0.014] | −0.041 [−0.076, −0.004] |
| dictionary labels − base (for reference) | −0.035 [−0.047, −0.021] | −0.039 [−0.050, −0.029] | −0.026 [−0.060, +0.010] |
| without the blank as competitor: entropy run − base | −0.028 [−0.040, −0.016] | −0.044 [−0.058, −0.032] | −0.011 [−0.049, +0.030] |
| without the blank: entropy run − dictionary labels | −0.006 [−0.013, −0.000] | −0.018 [−0.026, −0.011] | +0.007 [−0.013, +0.026] |

Where the new learners err, the share at which each writes the dictionary phone: base 47.7 %, dictionary labels 63.0 %, entropy
run 63.0 % (− dictionary labels: +0.0 points [−0.8, +0.7]); the phone heard: 32.9 %, 20.0 %, 17.9 %.

| Prediction (§4.69, written before) | Outcome |
|---|---|
| 1. Validation frame entropy at the chosen epoch above `k-neutral-cl11-s0`'s 0.0705 | holds: 0.298 |
| 2. Below the base on the new learners and on L2-ARCTIC (points) | holds: −0.071 and −0.066, intervals below zero |
| 3. Recovers at most half of the loss on the new learners (points) | holds: it recovers none, −0.037 more |
| 4. Writes the dictionary phone at errors more often than the base (point) | holds: +15.3 points, as dictionary labels |

- **Over-confidence does not explain the loss.** The regulariser did flatten the outputs (four times the frame entropy, fewer blank
  frames), and the recognizer writes the dictionary phone at exactly as many learner errors as without it. Detection falls further,
  by about as much again as the loss of fine-tuning, under the paper's score.
- Much of the extra fall is in how the score uses the blank: without the blank as competitor the entropy run is only 0.006 below
  dictionary labels on the new learners (0.018 on L2-ARCTIC). Spreading mass over alignments moves posterior between blank and
  phones inside a phone's frames, which the score of Equation 1 reads as doubt.
- One run, one β (Phan et al.'s 20 %); Phan et al. also scale the output temperature at inference, not tried here (no other setting
  is run after these numbers).

## The test site flags an added /h/: 20 of 26 asked, no false alarm (§4.70, reading only, `onnx_logits.py` on CUDA → `logits/anglish-mix8`, `anglish-site/tools/check-inserted.ts`)

The shipped 4-bit file read on the GPU (2 105 recordings), then the page's own verdict code. Margin 1, fixed before the reading.

| Reading | Result |
|---|---|
| SynthAnglish, asked /h/ before a vowel-initial word, the correct twin as the only reference voice | 20 / 26 flagged at the asked word |
| the same, without reference (Δ > 1 alone) | 20 / 26 |
| other vowel-initial words of those takes, without reference | 0 / 65 |
| SynthAnglish controls and error-free takes, England voices, without reference | 0 / 1 672 vowel-initial words |
| the same, French-accented voices | 0 / 665 |
| block G's asked British variants (glottal stops, weak forms…) | 0 / 59 |
| the site's 56 sentences, each British reference voice against the three others (site's rule) | 0 flags in 224 readings (492 vowel-initial words) |
| the guest's takes against the four voices (site's rule) | 0 flags in 112 takes |
| the guest's colours recomputed, against the stored `scores.json` | 12 044 / 12 044 sound-levels identical |

| Prediction (§4.70, written before) | Outcome |
|---|---|
| 1. ≥ 99.9 % of the guest's sound-levels unchanged | **holds** (100 %) |
| 2. ≥ 15 of the asked /h/ with the twin, ≥ 17 without | **holds** (20, 20) |
| 3. ≤ 2 % false alarms on England voices, ≤ 5 % on the variants | **holds** (0 %, 0 %) |
| 4. ≤ 0.05 flags per sentence, reference voices and guest | **holds** (0, 0) |

- **The count is 26, not 25**: one take of block E asks two /h/ (« always », « a »); §4.70 counted takes.
- **The six misses**: « hour » three times, « honest », and that take of block E (both words). Five of the six are takes where
  the bench's own generation check (`heard_by`) did not hear all the asked changes: the voice probably did not say the /h/.
  « hour » is missed even when the check heard it once (gain −1.15): after « an », the /n/ and the diphthong absorb the onset.
- **Counted only**: on the owner's live takes, 10 flags in 137 takes (« earlier » three times, « Oxford », « is » twice,
  « a » twice, « in », « old »); none on the guest's or the other takes. Not checked by ear.
- **Not done**: the American recognizer keeps its verdict without the flag (not read); the application's verdict has the same gap.

## The added /h/ on real speakers: few false alarms, too few transcribed /h/ to measure the recall (§4.71, reading only, `onnx_logits.py` on CUDA → `logits/anglish-mix8`, `anglish-site/tools/check-inserted-real.ts`)

The shipped 4-bit file on the Speech Accent Archive (14 England natives, 43 French L1 speakers, one paragraph) and L2-ARCTIC (3 099
utterances of 24 learners with all words in the lexicon), against the human transcriptions. Intervals: exact 95 %.

**The truth rule as written fails on inspection** (deviation, found after the first reading): 18 of its 20 « positives » were
« her » and « him », read by the verdict in their weak form without /h/, where the speaker's [h] is the word's own; and an [h]
matched in place of the previous word's last sound was missed (french4, « stɛːlʌhæsk »). The corrected rule (`TRUTH=strict`)
leaves out words whose dictionary form starts with /h/ and opens the window after the last identically transcribed sound. Both
readings, with Δ > 1 alone (the Archive's numbers are the same with every other England speaker as reference):

| Group | Rule | Transcribed added /h/ flagged | Vowel-initial words without [h] flagged | AUC of Δ |
|---|---|---|---|---|
| England natives (Archive) | as written | 0 / 3 | 0 / 179 = 0.0 % [0.0, 2.0] | 0.855 |
| | corrected | 0 / 0 | 0 / 165 = 0.0 % [0.0, 2.2] | – |
| French L1 (Archive) | as written | 0 / 6 | 3 / 551 = 0.5 % [0.1, 1.6] | 0.845 |
| | corrected | 1 / 2 | 2 / 509 = 0.4 % [0.0, 1.4] | 0.997 |
| L2-ARCTIC learners | as written | 0 / 11 | 16 / 7 204 = 0.2 % [0.1, 0.4] | 0.840 |
| | corrected | 0 / 4 | 16 / 7 191 = 0.2 % [0.1, 0.4] | 0.784 |

| Prediction (§4.71, written before) | Outcome |
|---|---|
| 1. England natives ≤ 2 % flagged, ≤ 1 % with references | **holds** (0 / 179; 0 / 165 corrected) |
| 2. French speakers: ≥ half of transcribed /h/ flagged | **not measurable**: 2 positives (1 flagged, french4 « Ask », Δ 5.1); counts only, as §4.71 says under 10 |
| 3. L2-ARCTIC: ≥ 40 % recall, ≤ 2 % false alarms | false alarms **hold** (0.2 %); recall not measurable (4 positives, none flagged) |
| 4. AUC ≥ 0.85 on corpora with ≥ 10 positives | **not measurable** under the corrected rule (no corpus reaches 10) |

- **What this establishes**: on real natives and real learners the flag is rare (0 of 165 native words, 0.2-0.4 % of learners'
  vowel-initial words); §4.71's rule keeps it on the site. **What it does not**: that it finds the /h/ real learners add. The
  Archive's 43 French speakers have 2 transcribed added /h/ in 511 places; Janda & Auger's epenthesis was in spontaneous speech,
  not in reading. The only measured recall is still SynthAnglish's (§4.70, 20 / 26).
- **Flags without a transcribed [h]** (2 French, 16 L2-ARCTIC, mostly « a », « it », « in »): not proven false; L2-ARCTIC's
  ARPAbet-based transcriptions have no symbol for a breathy onset. Not checked by ear.
- **The test site's 8 real takes** (VPS, counted only): the owner's five takes of « How many apples do you eat every day? » get
  « apples » or « eat » flagged in three, « every » in two (Δ 1.2 to 6.2), one take nothing; the other visitor's two takes and
  the owner's p08 take nothing.

## The limited runs against the output layer trained alone, at matched PER (`limit_head_eval.py` → `saa/limit-head.json`; descriptive, chosen after the numbers, no prediction)

Asked by paper 3's third review (the limited runs have a native PER of 12.6-12.9 %, the free ones 6.3-6.5 %, the output layer
trained alone about the limited runs'). Paired differences, L2-ARCTIC then the 972 learners:

| Contrast | L2-ARCTIC | 972 learners |
|---|---|---|
| limited (no splice) − output layer only | +0.010 [−0.003, +0.025] | −0.009 [−0.021, +0.005] |
| contradictions with limit − output layer only | +0.017 [+0.005, +0.033] | −0.001 [−0.013, +0.013] |

The second row reproduces `head-control.json`. Much of what the limit adds over the free recipe is what fine-tuning less gives;
only contradictions with the limit stay above the output layer trained alone, on L2-ARCTIC. Paper 3 rewritten after its third
review (title, random-mask figures, matched PER, selection).

## Paper 2 after its third review: the retrieval lead is not established; MCC over places separates released from chance, not base from no-audio (`paper_f1/f1_key.py` on CUDA, gpuq q0117 → `paper_f1/results/f1-key.json`; descriptive)

10 000 joint resamplings (the first 1 000 reproduce the stored intervals); Bonferroni over m = 54 entries (34 exclude zero at
95 %, 30 at Bonferroni).

| Contrast | Measure | Difference |
|---|---|---|
| retrieval − released | usual F1 | +7.7 [+0.4, +16.0], not at Bonferroni; 5 / 6 speakers positive (sign test p = 0.22): not established |
| retrieval − released | MCC over places | −0.25 [−0.30, −0.19] |
| released − other learners' errors | MCC over places | +0.16 [+0.08, +0.22] (also at Bonferroni) |
| released − phone prior | MCC over places | +0.17 [+0.03, +0.29] (not at Bonferroni) |
| base − no-audio outputs | every measure | not separated |
| released − other learners' errors | NEC_b (equal weights) | −0.03 [−0.13, +0.08] |
| released − other learners' errors | NEC_2 (false correction ×2, Vidal et al.) | −0.20 [−0.28, −0.10] |

Paper 2's test T2 depends on how the two errors are weighted; the paper says so. Its description of Fu et al.'s scorer is
corrected: that scorer credits a wrong diagnosis as a detection (TP includes sub_sub1, ins_ins1, del_del1) and reports DER apart.

## Paper 1 after its third review: the hand-label advantage as a second opinion is not established once λ is chosen on L2-ARCTIC (`paper/referee_eval.py` on CUDA, q0120 → `paper/results/referee.json`; descriptive)

- **Label-only control, two seeds pooled (seed resampled), 972 learners**: hand-label pair − dictionary-label pair +0.026
  [+0.009, +0.041] with equal weights; +0.018 [−0.000, +0.033] without the blank competitor; **+0.014 [−0.001, +0.026] with λ chosen
  on L2-ARCTIC**: not established. The TIMIT partner stays above both controls: +0.019 [+0.002, +0.029] and +0.018 [+0.002, +0.027].
  λ chosen on L2-ARCTIC: TIMIT 0.55, British 0.25, American 0.20, dictionary 0.15, hand 0.45.
- **Per speaker**: the TIMIT partner's gain is positive for 6 / 6 held-out L2-ARCTIC learners (sign test p = 0.031), 5 / 6 on the
  60 new sentences (p = 0.22), 651 / 896 of the 972 learners with enough units (p < 0.001).
- **Subsets**: on consonants the fine-tuning loss is −0.038 and the TIMIT partner +0.035; one reliable unit only has a differing
  en-us reading (ɔː in « store »): nothing changes without it.
- **Six primary contrasts** (declared after the fact), Holm: all six below 0.05, largest adjusted p 0.020.
- **The base's F1 on L2-ARCTIC's standard test speakers** (f1_protocol.py's usual rule): 0.44 (P 0.39, R 0.50).

## Activation patching: the loss builds up from layer 12, and the middle layers' attention carries two thirds of it (§4.75, reading only, `patch_eval.py` on CUDA, q0130 → `saa/patching.json`)

Base into `k-neutral-cl11-s0`, same input, inference only. Known answers: the unpatched row reproduces the fine-tuned forward
(|logit| ≤ 0.001), and the base's and the fine-tuned AUCs equal the cached ones within 6e-6. a(base) = 0.7867, a(ft) = 0.7479 on
L2-ARCTIC. R = [a(patched) − a(ft)] / [a(base) − a(ft)].

| Patch | R, L2-ARCTIC | R, 972 learners |
|---|---|---|
| residual after layer 1, 2, 3 | −0.001, 0.005, 0.016 | |
| residual after layer 8 | 0.256 | |
| residual after layer 12 | 0.501 [0.323, 0.672] | |
| residual after layer 16 | 0.718 [0.537, 0.910] | |
| residual after layers 17-23 | 0.77-0.82 | |
| residual after layer 24 | 0.748 [0.610, 0.876] | 0.844 |
| attention outputs of layers 9-16, all at once | 0.673 [0.507, 0.876] | 0.657 |
| attention output of one layer, 9 … 16 | 0.045, 0.029, 0.042, 0.092, 0.186, 0.215, 0.258, 0.339 | |

| Prediction (§4.75, written before) | Outcome |
|---|---|
| 1. R < 0.5 for every residual patch ℓ ≤ 16 | **fails**: R reaches 0.50 at ℓ = 12 and 0.72 at ℓ = 16 |
| 2. attention outputs of 9-16 together: R < 0.5 | **fails**: 0.673 [0.507, 0.876] |
| 3. residual patch ℓ = 24: R > 0.5 | **holds**: 0.748 |

What it means (§4.75's own reading): the middle layers' attention outputs carry most of the loss, the first causal support for
paper 3's attention account; the loss is built progressively from about layer 8 and mostly in place by layer 16, not upstream
of 12. No single layer's attention carries more than a third of it.

## British natives: the published recognizer has the lowest phone error rate of the public recognizers tested (§4.79, reading only, `saa_eval.py` on CUDA, q0157 → `saa/eval-british-bench.json`)

Speech Accent Archive, 14 England-born natives, greedy output against the phoneticians' transcriptions, the same broad
normalisation for every recognizer. Intervals: the script's speaker bootstrap, 5th to 95th percentiles (a 90 % interval) of
« other − published checkpoint ».

| Recognizer | England PER | PFER | PER − published checkpoint |
|---|---|---|---|
| **published checkpoint** (`k-synth-cl11-s0`, fp32) | **15.3 %** | 0.409 | |
| its published 4-bit file | 15.3 % | 0.411 | −0.00 [−0.22, +0.22] points |
| the same recipe with dictionary labels only (`k-neutral-cl11-s0`, not published) | 15.1 % | 0.381 | −0.29 [−0.61, +0.03] |
| GBPhone (British, SAMPA) | 16.8 % | 0.460 | +1.39 [+0.54, +2.30] |
| ZIPA-large CR-CTC | 20.0 % | 0.553 | +4.63 [+3.44, +5.77] |
| base (facebook/wav2vec2-xlsr-53-espeak-cv-ft) | 20.1 % | 0.500 | +4.75 [+3.95, +5.68] |
| KoelLabs xlsr-english-01 | 21.3 % | 0.508 | +5.91 [+5.00, +6.87] |
| PhoneticXEUS | 22.5 % | 0.548 | +7.12 [+6.03, +8.18] |
| HuPER | 26.0 % | 0.858 | +10.69 [+9.40, +11.89] |
| XLS-R 300M TIMIT (vitouphy) | 26.4 % | 0.807 | +11.01 [+9.50, +12.50] |
| XLS-R 300M TIMIT (jimregan) | 27.5 % | 1.026 | +12.18 [+10.61, +13.71] |
| POWSM-CTC | 42.5 % | 1.476 | +27.15 [+22.92, +31.13] |

| Prediction (§4.79, written before) | Outcome |
|---|---|
| 1. below its base, interval below zero | **holds**: 4.75 points lower [3.95, 5.68] |
| 2. the lowest England PER of the twelve | **fails**: the unpublished dictionary-label run is 0.29 points lower (interval reaches +0.03), the 4-bit file equal |
| 3. below the best external recognizer (GBPhone), interval below zero | **holds**: 1.39 points lower [0.54, 2.30] |
| 4. 4-bit file within 0.5 points | **holds** (0.00) |

- **What may be said**: among the public phone recognizers tested, the published one has the lowest phone error rate on the
  Archive's England natives; it is not distinguishable from its unpublished dictionary-label sibling, which recognises natives as
  well and detects learners' errors less well (paper 1). **Not « state of the art » in general**: 14 speakers, one read
  paragraph, broad notation (PER partly measures notation conventions: the base, KoelLabs and others write American or narrower
  symbols); GBPhone's and POWSM's training data are not verified free of the Archive.
- The interval is a 90 % one (the script's 5-95 percentiles), not 95 %; at 95 % the GBPhone difference would be wider.

## The output layer retrained on the fine-tuned encoder gives nothing back: the loss is in the encoder (§4.74, `finetune.py --head-from-base`, `trained_controls_eval.py reheaded`, q0131 and q0167 → `saa/reheaded.json`)

`k-reheaded-cl11-s0`: the encoder of `k-neutral-cl11-s0` frozen, its output layer and final layer norm put back to the base's
and trained exactly as `k-head-cl11-s0` (816 steps at 1e-4). Native validation PER 6.34 % (k-neutral 6.29 %, k-head 12.65 %).

| Contrast | L2-ARCTIC | 972 learners |
|---|---|---|
| reheaded − k-neutral | +0.002 [+0.000, +0.003] | +0.002 [−0.001, +0.005] |
| reheaded − k-head | −0.027 [−0.037, −0.018] | −0.028 [−0.037, −0.017] |
| reheaded − base | −0.037 [−0.048, −0.026] | −0.032 [−0.044, −0.021] |

| Prediction (§4.74, written before) | Outcome |
|---|---|
| 1. reheaded − k-neutral within ±0.010 on both corpora | **holds** (+0.002, +0.002) |
| 2. reheaded − k-head below zero, interval below zero, L2-ARCTIC | **holds** (−0.027) |

A fresh output layer on the fine-tuned encoder loses exactly what the fine-tuned model loses: the loss is in the encoder, not in
an output layer adapted to it, whatever the probes read (§4.66).

## The window chosen on held-out speakers is all 24 layers; its gain holds out of selection (§4.73, `window_heldout.py`, q0166 → `saa/window-heldout.json`)

Selection on L2-ARCTIC's 18 speakers outside the held-out six, seed 0, among the 8 settings of `saa/windows.json` (G): layers
1-24 k = 3 +0.059 (chosen), 1-8 k = 3 +0.041, 9-16 k = 3 +0.037, the others below +0.021.

| Seed | G on the held-out six | G on the 972 learners |
|---|---|---|
| 0 | +0.064 [+0.037, +0.091] | +0.037 [+0.023, …] |
| 1 | +0.066 [+0.036, +0.092] | +0.038 [+0.023, +0.052] |
| 2 | +0.064 [+0.038, +0.089] | +0.037 [+0.023, +0.051] |

Seed 0, per held-out speaker: ABA +0.072, ASI +0.072, HJK −0.023, BWC +0.067, EBVS +0.051, HQTV +0.060.

| Prediction (§4.73, written before) | Outcome |
|---|---|
| 1. the setting chosen on the 18 is a window over layers 9-16 | **fails**: all 24 layers, k = 3 |
| 2. G > 0 on the six for all seeds, and for ≥ 5 of 6 speakers (seed 0) | **holds** (5 of 6) |
| 3. G > 0 on the 972 learners, interval above zero, seed 0 | **holds** |

A local attention limit at inference gains beyond what it gives the base, out of selection, on both corpora; the layer range the
paper used (9-16) was the test-set choice, and a held-out choice prefers the limit in every layer.

## A random mask that keeps the frame itself does what the local mask does (§4.72, `mech_random_mask.py second`, q0168 → `saa/random-mask-2.json`)

Layers 9-16, inference only, the three dictionary-label seeds against the base. (a) self + random keys, the local mask's count
per row; (b) the band 4 ≤ |t − s| ≤ 7.

| Seed | G local | G a (self + random) | G b (band) | G local − G a, L2-ARCTIC | G local − G a, 972 learners |
|---|---|---|---|---|---|
| 0 | +0.039 | +0.037 | +0.020 | +0.002 [−0.005, +0.011] | +0.011 [−0.001, +0.021] |
| 1 | +0.040 | +0.039 | +0.022 | +0.001 [−0.006, +0.010] | +0.008 [−0.005, +0.019] |
| 2 | +0.039 | +0.040 | +0.022 | −0.001 [−0.009, +0.007] | +0.007 [−0.005, +0.018] |

(G on L2-ARCTIC; on the 972 learners G local +0.032, G a +0.022 to +0.026, G b +0.012 to +0.015.)

| Prediction (§4.72, written before) | Outcome |
|---|---|
| 1. keeping the frame itself costs the base less than §4.63's random mask | **holds** |
| 2. G local − G a > 0, interval above zero, L2-ARCTIC, ≥ 2 of 3 seeds | **fails** (0 of 3) |
| 3. G b < G local, L2-ARCTIC, all seeds | **holds** |

What it means (§4.72's own reading): the part of the local mask's gain that §4.63 found specific is self-attention kept, not
nearness; a mask that keeps the frame itself and as many random keys gives the same gain on L2-ARCTIC (a small, not established
lead for the local mask on the 972 learners). A band that drops the frame and its neighbours gives about half. Paper 3's
« local » account is not supported beyond keeping each frame's own key.

## With a third seed, the hand-label partner beats the dictionary-label one out of sample, narrowly (§4.78, `timit_finetune_eval.py 478`, q0165 → `saa/timit-third-seed.json`)

`x-xlsr-timithand-s2` and `x-xlsr-timitdict-s2` (§4.57's recipe, seed 2; validation PER 12.4 % and 4.5 % in their own
notations). Three seeds per labelling pooled with seed resampling, λ chosen on L2-ARCTIC as in paper 1's re-analysis (hand 0.45,
dictionary 0.15), applied unchanged to the 972 learners.

| Contrast | 972 learners | L2-ARCTIC (where λ was chosen) |
|---|---|---|
| base + dictionary-label partner − base | +0.005 [+0.002, +0.008] | +0.005 [+0.003, +0.008] |
| base + hand-label partner − base | +0.021 [+0.006, +0.034] | |
| hand-label pair − dictionary-label pair | **+0.017 [+0.001, +0.030]** | +0.024 [+0.017, +0.033] |

| Prediction (§4.78, written before) | Outcome |
|---|---|
| 1. hand pair − dictionary pair > 0, interval above zero, 972 learners | **holds**, the lower bound at +0.001 |

Same audio, same recipe, three seeds, λ chosen out of sample: as a second opinion, a recognizer taught TIMIT's hand labels helps
detection on the 972 learners more than one taught dictionary labels of the same speech. The margin is small.

## Same speech, same recipe: fine-tuning on dictionary labels loses detection, on hand labels it does not (§4.77, `timit_finetune_eval.py 477`, q0170 → `saa/timit-finetune.json`)

The base fine-tuned on §4.57's TIMIT sets (3 691 training utterances) with the k recipe (output layer, then all layers 2 720
steps at 5e-6, fp32), once with TIMIT's hand labels (`k-timithand-s0/s1`, validation PER 12.4 %), once with the dictionary
labels of the same utterances (`k-timitdict-s0/s1`, 5.5 %). Two seeds per labelling pooled with seed resampling, paper 1's score.

| Contrast | 972 learners | L2-ARCTIC (24) |
|---|---|---|
| dictionary labels − base | −0.032 [−0.043, −0.020] | −0.049 [−0.063, −0.036] |
| hand labels − base | −0.003 [−0.020, +0.012] | +0.003 [−0.006, +0.014] |
| hand labels − dictionary labels | **+0.030 [+0.011, +0.046]** | **+0.052 [+0.039, +0.066]** |

Without the blank competitor, on the 972 learners: dictionary − base −0.028 [−0.039, −0.017], hand − dictionary +0.026
[+0.009, +0.042]. At the 972 learners' errors the recognizer writes the dictionary phone at 47.7 % (base), 65.3 % (dictionary
labels), 49.6 % (hand labels).

| Prediction (§4.77, written before) | Outcome |
|---|---|
| 1. dictionary − base below zero, interval below zero, both corpora | **holds** |
| 2. hand − dictionary above zero, interval above zero, both corpora | **holds** |
| 3. hand − base ≥ −0.010 at the point, both corpora | **holds** (−0.003, +0.003) |
| 4. hand-label runs write the dictionary phone less often than dictionary-label runs | **holds** (49.6 % against 65.3 %) |

With the labels as the only difference, fine-tuning on dictionary labels lowers detection on both corpora and pushes the
recognizer to write the dictionary phone at learners' errors; fine-tuning on hand labels of the same speech does neither. Paper
1's title is supported by a fine-tuning contrast. Limits: TIMIT is American English read speech, two seeds, one recipe; the
hand-label runs fit their validation set less (12.4 % against 5.5 % PER, in different notations).

## A free run stopped at the limited run's native PER: the limit does more than fitting less on L2-ARCTIC, not on the 972 learners (§4.76, `trained_controls_eval.py stopped`, q0169 → `saa/stopped.json`)

`k-plain-stop-cl11-s0` stopped at step 100 (PER 11.7 %; see the deviation: it is the output-layer-only run plus 100 steps).

| Contrast | L2-ARCTIC | 972 learners |
|---|---|---|
| stopped − limited | −0.013 [−0.028, −0.000] | +0.005 [−0.009, +0.018] |
| stopped − base | −0.013 [−0.020, −0.007] | −0.008 [−0.016, −0.003] |
| stopped − free | +0.029 [+0.019, +0.037] | +0.029 [+0.018, +0.037] |
| limited − base | −0.000 [−0.013, +0.015] | −0.014 [−0.025, −0.002] |

| Prediction (§4.76, written before) | Outcome |
|---|---|
| 1. stopped − limited within ±0.010 on both corpora | **fails** on L2-ARCTIC (−0.013), holds on the 972 learners (+0.005) |
| 2. the stopped run not above the base on L2-ARCTIC | **holds** (below it) |

Fitting less explains the limit's advantage on the 972 learners, not on L2-ARCTIC, where the limited run stays level with the base
and the run stopped at a comparable fit falls below it.

## Fine-tuning normalises « non-English » substitutes and non-word errors more, though the non-English class is mostly notation (§4.80-4.81, reading only, `src/eval/assimilation_eval.py`, q0175 → `saa/assimilation.json`, `saa/lexical.json`)

Substitution errors with a transcribed heard phone, at the merged paper's reliable places (972 learners: 23 569; L2-ARCTIC: 5 072).
Δ = share of errors where the recognizer writes the dictionary phone, minus the base's; dictionary labels = `k-neutral-cl11-s0/1/2`
pooled; 2000 draws of learners (and seeds), on the GPU.

| 972 learners | English heard phone (21 031) | non-English (2 538) | difference |
|---|---|---|---|
| Δ dictionary labels | +0.154 [+0.147, +0.162] | +0.208 [+0.187, +0.230] | **+0.053 [+0.031, +0.078]** |
| Δ base fine-tuned on TIMIT, dictionary labels | +0.168 | +0.332 | |
| Δ base fine-tuned on TIMIT, hand labels | +0.004 [−0.003, +0.011] | +0.243 | |

| 972 learners | word-forming error (6 607) | non-word (16 962) | difference |
|---|---|---|---|
| Δ dictionary labels | +0.119 [+0.107, +0.130] | +0.176 [+0.169, +0.184] | **+0.058 [+0.046, +0.070]** |

L2-ARCTIC: word-forming against non-word +0.031 [−0.000, +0.063] (no prediction); only 10 non-English errors (all [oʊ]),
counts only. SynthAnglish traps (28 usable pairs per kind): dictionary labels write the expected phone in 11 / 28 `context` and
2 / 28 `neutral` changes for each seed; the base 6 / 28 and 1 / 28.

| Prediction (written before) | Outcome |
|---|---|
| §4.80 1. Δ(dictionary) larger for non-English heard phones, 972, interval above zero | **holds** (+0.053) |
| §4.80 2. same ordering on L2-ARCTIC | counts only (10 errors) |
| §4.80 3. Δ(TIMIT hand) < Δ(TIMIT dictionary) in both classes | **holds** |
| §4.81 1. Δ(dictionary) larger for non-word errors, 972, interval above zero | **holds** (+0.058) |
| §4.81 2. context traps above neutral by more than the base's gap | **holds** (+0.32 against +0.18; 28 pairs) |

- **The « non-English » class is not what §4.80 meant.** 1 117 of its 2 538 errors are [o], mostly the transcribers' notation of
  the GOAT vowel the British lexicon writes /əʊ/, then [ɾ] 318 and [ʔ] 126, English allophones (flap, glottal stop). A post-hoc
  reading without them follows; until then §4.80's outcome is not read as support for assimilation of foreign sounds.
- **The lexical effect stands on its own**: a learner's error that leaves a non-word is pulled back to the dictionary form more
  than one that makes another word, and the SynthAnglish traps point the same way on few pairs. Fine-tuning on sentences acts on
  word forms, not only on phones. Not done: contradictions on L2-ARCTIC (seeds 1-2 lack outputs) and on SynthAnglish.

**Post hoc, §4.80 without [o]/[oʊ], [ɾ], [ʔ]** (decided after seeing the class composition; q0176, same bootstrap). The restricted
non-English class has 977 errors (x 183, β 138, ʈ 112, ʁ 68, ʉ 67, ɭ 66, ɸ 45, ʋ 34, ɖ 32, ɣ 29):

| Recognizer | Δ English | Δ restricted non-English | non-English − English |
|---|---|---|---|
| dictionary labels | +0.154 | +0.082 [+0.053, +0.112] | −0.073 [−0.102, −0.041] |
| base fine-tuned on TIMIT, dictionary labels | +0.168 | +0.101 | −0.068 [−0.095, −0.039] |
| base fine-tuned on TIMIT, hand labels | +0.004 | −0.023 [−0.056, +0.009] | −0.027 [−0.060, +0.006] |

The ordering reverses: fine-tuning adds less normalisation on sounds truly foreign to English than on English substitutes. The
base already writes the dictionary phone at 62.3 % of these errors (48.4 % for English ones), so less is left to add. **§4.80's
outcome does not support assimilation of foreign sounds**: its « holds » came from notation and English allophones, and the
analogy with the Perceptual Assimilation Model is not shown at this level. The lexical effect (§4.81) is unaffected.

**Post hoc, §4.81 within phone pairs** (decided after the final review of the merged paper; q0177 → `saa/lexical.json`, key
labelled post hoc). Non-word minus word-forming errors, dictionary labels, 972 learners, within dictionary→heard phone pairs
present in both classes (110 pairs, 14 913 errors), each pair weighted by its number of errors: **+3.5 [+2.1, +5.7] points**
(+5.8 unstratified). The lexical difference is smaller once phone composition is held fixed, and remains. Its limits stand: the
base already starts higher on word-forming errors (55.6 % against 44.4 %), the difference is larger for contradictions (+11.7)
and the TIMIT dictionary-label runs (+11.2), and the TIMIT hand-label runs reverse it on L2-ARCTIC (−3.6 [−6.3, −1.0]); that
dictionary labels add a lexical normalisation of their own is not shown.
