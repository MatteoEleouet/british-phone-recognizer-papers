# Methodology: a British-English phone recognizer for French learners' pronunciation training

Status: protocol, written before the experiments it describes (2026-12-11). Results are added in `RESULTS.md` as they
come; any change to this protocol after a result is seen is dated and explained in « Deviations » at the end.
References are listed at the end; each was checked against its publisher or archive page (2026-12-11).

## 1. Problem

The application « Prononcer » tells a French learner which English sounds they missed, in the browser, against a British target.
Its recognizer, `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (Xu, Baevski & Auli 2022), learned English phones from
espeak transcriptions of Common Voice, i.e. from an American-leaning dictionary target. A bias of self-supervised phone
recognizers toward American English is commonly assumed (it motivates Tits et al. 2024, who do not measure it). The
closest public effort, Koel Labs' phonetic transcription models (Metzger et al. 2026a), trains on 40.8 h of expert
transcriptions of which the only British part is about 0.8 h from two speakers; the same group reports that ASR still
serves some British Isles varieties worse than Southern British English (Metzger et al. 2026b, on OpenSLR 83). One
public British phone recognizer exists: GBPhone (Huckvale 2025), xlsr-53 fine-tuned on an unspecified British English
dataset, SAMPA output; it is a baseline (§6.3).

The app currently compensates in two ways: each sound is compared with four British native voices saying the same
sentence (a comparison-based detector, in the spirit of Lee & Glass 2012), and a small GOPT-style scoring head
(Gong et al. 2022) is trained on British native speech in which the sounds French speakers miss were swapped into the
expected sequence: simulated errors, as Strik et al. (2007) tuned error detectors on native speech with artificially
introduced errors (an idea they credit to Witt's thesis), and as recent work generates mispronunciations
synthetically (Korzekwa et al. 2022; Zhang, Wang & Yang 2022; Zhang et al. 2022). Neither changes what the recognizer hears.

**Question.** Does adapting the recognizer itself to British native speech, with British labels and no learner data,
improve the detection of a French learner's errors at an unchanged false-alarm rate on native British speakers?

## 2. Hypotheses (stated before the experiments)

- **H1 (native fit).** Fine-tuning on British native speech with British labels lowers the phone error rate (PER) on
  held-out British speakers, against the base model scored on the same British labels.
- **H2 (detection, the one that matters).** On the live test set (§6.3), with the app's full verdict (comparison to
  natives + scoring head retrained on the new recognizer), the learner's flagged sounds per sentence at the native's
  false-alarm rate rise, with a speaker- and take-level bootstrap interval above zero.
- **The trade-off this study is about.** For pronunciation training the recognizer must hear what the learner
  articulated, French sounds included (/ʁ/, /y/, /ø/, nasal vowels, a missing /h/, /s/ for /θ/), while the British
  target belongs to the expected readings and the scoring. Fitting the recognizer to native British speech with
  canonical labels may trade the first for the second. H1 and H3 measure the two sides; a strategy that improves both
  breaks the trade-off.
- **H3 (no over-normalisation).** A recognizer fine-tuned on native speech toward canonical British readings may learn to
  « hear » the expected phone whatever was said, hiding real errors. Yang et al. (2022) observed that a wav2vec 2.0
  model already fine-tuned on native English judged learners more « tolerantly » (higher precision, lower recall) and
  suggested, without testing it, a bias toward canonical pronunciations; Vidal, Riera & Ferrer (2023) found a phone
  recognizer trained on native English worse for detection than one trained on non-native data. We found no direct
  measurement. We test it directly (§6.2) and require that the rate at which a substituted sound is recognised as
  the expected one does not rise.
- **H4 (where it changes).** The adaptation concentrates in the upper transformer blocks (layer-wise analyses show that ASR
  fine-tuning of wav2vec 2.0 mainly rewrites the top blocks, Pasad, Chou & Livescu 2021; Pasad, Shi & Livescu 2023), so most lower blocks can stay
  frozen at no cost to H1-H3.

A strategy is retained only if H2 and H3 hold; H1 alone is not enough (a model can fit natives better and detect
errors worse).

## 3. Data

### 3.1 Corpora

| Corpus | Use | Speakers, size | Licence |
|---|---|---|---|
| OpenSLR 83, Southern English (Demirsahin et al. 2020) | fine-tuning, head, analyses | 62 speakers, 8 496 utterances, ≈14 h | CC BY-SA 4.0 |
| VCTK 0.92, speakers with an English accent (Yamagishi, Veaux & MacDonald 2019) | second round, if round 1 supports H2 | to be counted | CC BY 4.0 (license_text.txt of the DataShare package) |
| Phonon British voices (TTS) | scoring head training only (never the recognizer) | 8 calibration voices, 2 400 sentences | as shipped |
| ANGLISH (Tortel 2008): 23 British natives and 40 French learners, the same EUROM1 passages read and 25 sentences repeated, about 5 h 30 | evaluation, if access is granted: on ORTOLANG (sldr000731 v2, sections GB, FR1, FR2 × passages, repetitions, monologues), access restricted to scholars and embargoed until 2058 for privacy (checked 2026-12-11); an academic account must request it | 63 speakers | SLDR licence v1 |
| ISLE (Menzel et al. 2000): German and Italian learners, British target, phone-level error annotation (broad, about 55 % inter-annotator agreement on errors) | evaluation of detection against human labels | | ELRA-S0083, non-commercial end-user licence (to be ordered by the owner) |
| Speech Accent Archive, CMU ChangeLing Lab edition (`changelinglab/speechaccentarchive-pr`; Weinberger & Kunath 2011): one paragraph read by 1 242 speakers, with human IPA transcriptions of what each said | evaluation only: 22 UK English speakers (about 14 from England) and 43 French L1 speakers (17 from France), same text | 1 242 speakers | CC BY-NC-SA 2.0 |
| L2-ARCTIC perceived phones (`changelinglab/l2arcticperceived-pr`; Zhao et al. 2018) | evaluation only: recognition fidelity on non-native speech against human perceived phones (no French L1) | 24 speakers | CC BY-NC 4.0 |
| EdAcc (`edinburghcstr/edacc`; Sanabria et al. 2023) | evaluation only: spontaneous conversational speech; test split has 181 Southern British English and 77 French L1 utterances | | CC BY-SA 4.0 |
| Live test set | evaluation only, never training | a native British speaker, a French learner, new speakers recorded on the bench site | private, never released |

Southern English is the target accent (closest to the RP-like British references the app compares against). Other
British Isles accents are excluded from fine-tuning in round 1: they would move the target (FOOT-STRUT, BATH-TRAP).

### 3.2 Speaker-disjoint splits

OpenSLR 83 speakers are split by a fixed rule on their sorted ids (`asr_labels.ts`): 60 % train the recognizer
(`asr`), 10 % select its epoch and hyper-parameters (`asr-val`), 30 % are never heard by the recognizer and serve to
retrain and validate the scoring head (`head`). The head must be trained on speech the recognizer has not memorised:
its features come from the recognizer's posteriors, which are over-confident on training utterances and would not
match its behaviour on a learner. No live take is used for training, selection or tuning of anything in round 1
(§9 for the level calibration).

### 3.3 British labels without annotation

Each utterance's label is the app's own British reading of its text: the British lexicon (espeak-ng en-gb), weak forms
and variants chosen by forced alignment against the base model's full-precision posteriors (`bestReading`, the same
choice the app makes on a take), spelled in the recognizer's vocabulary exactly as the app's inventory spells each
sound. The labels therefore match what the app will expect at test time. Utterances containing a word the lexicon
lacks are dropped (no partial labels).

*Known weakness.* Dictionary labels describe the canonical reading, not what each native said (connected-speech
processes, idiolect). Variant selection reduces this; the residual label noise is measured by the base model's PER on
`asr-val` and by an ablation with citation-form labels only (§4, S-cit).

## 4. Fine-tuning strategies (ablation grid)

All runs: same data, bf16 mixed precision (fp32 master weights), AdamW, linear warm-up over 10 % of the steps then
linear decay, gradient clipping 1.0, SpecAugment-style time masking at the model's default rate (Park et al. 2019),
LayerDrop 0.05, the convolutional feature encoder frozen (standard for wav2vec 2.0 fine-tuning, Baevski et al. 2020).
Epoch selection on `asr-val` PER. Quantization is never part of a comparison: every model is compared in full
precision; 4-bit export is measured separately at the end (§7).

| Id | Strategy | Rationale |
|---|---|---|
| S0 | base model, no fine-tuning | the reference |
| S1 | full fine-tuning of the transformer and output layer, lr 3e-5, 5 epochs | the standard recipe |
| S2 | top-down gradual unfreezing: output layer first, then one more block every 150 steps (Howard & Ruder 2018) | limits early damage to lower, general-purpose layers |
| S3 | layer-wise learning-rate decay 0.85 per block from the top (discriminative fine-tuning, Howard & Ruder 2018) | the same idea, continuous |
| S4 | L2-SP toward the pretrained weights (Li, Grandvalet & Davoine 2018) | explicit protection against forgetting what the base model hears in non-native speech |
| S5 | weight-space interpolation between S0 and the best of S1-S4, α ∈ {0.25, 0.5, 0.75} (WiSE-FT, Wortsman et al. 2022) | recovers robustness lost by fine-tuning at no training cost |
| S7 | linear probe then fine-tune: the output layer alone first, then everything (LP-FT, Kumar et al. 2022) | full fine-tuning distorts pretrained features; LP-FT limits it |
| S6 | drift-guided partial fine-tuning: only the blocks that moved most in S1 (§5.1) train | tests H4 |
| S-cit | S1 with citation-form labels (no variant selection) | measures what variant selection buys |
| S10 | CR-CTC (Yao et al. 2025): two time-masked views of each batch, CTC on both plus a symmetric KL between their frame distributions (each against the other held fixed), weight 0.2 | suppresses the overly peaky CTC distributions that make the posteriors over-confident; tests whether augmentation can be kept without the collapse |
| S11 | learned weighted sum of all hidden layers feeding the output layer (as SUPERB's downstream input, Yang et al. 2021) | lets the output read the layers where phonetic information peaks, before the top blocks recontextualise (Pasad et al. 2021, 2023) |
| S8 | L1-preserving replay: British speech mixed with 15-30 % French native speech labelled in IPA by espeak-ng fr, in the shared inventory | keeps explicit attractors for the French sounds a learner produces (/ʁ, y, ø, œ/, nasal vowels), so the model cannot fold them into a British phone (H3) |

Each finalist is re-run with 3 seeds; differences smaller than the seed spread are not interpreted.

### 4.1 Round 2: large teachers, distillation, new modules

The browser constrains only the shipped model (about 300 M parameters, 4-bit). Research models are not constrained.
Round 2 starts once round 1 has measured H2 and H3 for the small model.

- **More British data.** VCTK 0.92 speakers with an English accent (downloaded 2026-12-11, CC BY 4.0) and Common Voice English clips whose
  speakers declare an England accent (needs the owner's acceptance of Common Voice's terms). Same labelling and
  speaker-disjoint splits as §3.
- **Large teachers.** Phone recognizers far larger than the browser model, each fine-tuned on British data with the
  winning round-1 strategy: wav2vec2-lv-60-espeak-cv-ft (English-pretrained), ZIPA-large (Zipformer, CR-CTC), the
  PhoneticXEUS recipe (Bharadwaj et al. 2026), and XLS-R 1B/2B with a phone CTC head. Each teacher is evaluated
  like any candidate (§6), in full precision on the GPU.
- **Distillation into the browser model.** Naive frame-level distillation of CTC posteriors (Hinton, Vinyals & Dean
  2015 applied frame by frame) fails between CTC models: CTC posteriors are peaky (Zeyer, Schlüter & Ney 2021) and two
  models place their spikes at different frames, so a frame-wise KL penalises the right phone emitted a frame early;
  unguided frame-wise distillation made a student worse than training it alone (Kurata & Audhkhasi 2019). Three
  options, by teacher: (a) guided CTC, which first aligns the student's spike timings to the teacher's, then
  frame-level KL (Kurata & Audhkhasi 2019); (b) sequence-level distillation from the teacher's N-best or lattices,
  which works whatever the frame rates (Takashima, Li & Kawai 2019; needed for ZIPA's 40 ms frames against xlsr's
  20 ms); (c) hidden-layer distillation plus CTC when teacher and student share the frame rate (DistilHuBERT, Chang,
  Yang & Lee 2022; DPHuBERT, Peng et al. 2023). Unlabelled British audio can be added since the teacher provides the
  targets. Teacher and student share the app's phone inventory (a mapping is written for teachers with another
  vocabulary, as the app bench does for ZIPA and GBPhone).
- **New modules.** (a) Bottleneck adapters (Houlsby et al. 2019) or LoRA (Hu et al. 2022) in the upper blocks, with the
  backbone frozen: the base model is kept intact by construction, which bears on H3. (b) An end-to-end detection head
  trained on the simulated errors of §6.2. Feeding it the expected text can pull predictions toward the canonical phone
  (Geng et al. 2026 report the effect for a language model prompted with canonical phones, preprint); the expected
  text is therefore used only as privileged information during training (an auxiliary teacher discarded at inference,
  as Geng et al.), and H3 is measured for it. (c) An auxiliary multi-label CTC branch over articulatory features
  (Shahin, Epps & Ahmed 2025), to capture graded distortions (a French /ɪ/ too tense) that a discrete phone set
  misses; it can be dropped at inference. (d) Intermediate CTC (Lee & Watanabe 2021) against self-conditioned CTC
  (Nozaki & Komatsu 2021, the recipe of PhoneticXEUS): the second feeds intermediate predictions back into the upper
  blocks, adding phonotactic context that may help H1 and hurt H3; comparing them on the H1 × H3 front is new.
- **Scoring.** Segmentation-free GOP (Cao et al. 2026), computed over all CTC paths without forced alignment, as an
  alternative per-sound score at fixed recognizer (H2).

Every round-2 model is compared with the round-1 winner and with the app, under the same protocol and statistics.

### 4.2 Round 2 after round 1: keep the learner's errors visible

Round 1 found a monotone trade-off on real learners (RESULTS.md): the more the backbone fits British natives, the
worse it detects French learners' errors; only the linear probe (backbone untouched) and L1 replay (S8) keep
detection. Round 2 therefore tests levers that fit British phones without moving the backbone, or that keep it
multilingual. Each is evaluated against human ground truth on the Speech Accent Archive (43 French L1 speakers) and
on L2-ARCTIC (24 learners, 6 other L1s), with the same GOP/AUC protocol (§6.2c).

- **Phone mixtures on frozen features** (MixGoP; Choi et al. 2025): no softmax; each phone is a Gaussian mixture of
  sub-clusters (allophones) over frozen self-supervised features of British natives, scored by likelihood as an
  out-of-distribution detector (and, as a variant, normalised over phones); nothing is fine-tuned
  (`mixgop.py`, per transformer layer). Choi et al. report it state of the art on 4 of 5 atypical-speech datasets
  against softmax-classifier GOP variants; an appendix ablation shows more sub-clusters generally help.
- **Multilingual replay** against French-only replay (S8): PRiSM (Bharadwaj et al. 2026) finds the diversity of
  training languages as important as data volume for phone realisation. Replay at 20 % and 40 %, French only
  (`grid_fp32b.sh`), against five or six MLS languages (needs the MLS downloads; owner's go-ahead).
- **External 2025-2026 phone recognizers first.** Before any new architecture, the recent public recognizers
  (KoelLabs xlsr-english-01, ZIPA-large, PhoneticXEUS, POWSM) go through the same human-ground-truth tables (§6.2b,
  §6.2c): a recent model may already fit natives and detect learners' errors without any of our training.
- **Considered and not tested** (related work): a compositional output layer from articulatory attributes (Allophant;
  Glocker, Herygers & Georges 2023) helps unseen phonemes zero-shot, but sharing parameters between /θ/ and /s/,
  which share almost every feature, may shrink the margin of a contrast already seen; a universal phone layer with an
  allophone matrix (Allosaurus; Li et al. 2020; AlloVera, Mortensen et al. 2020, 14 languages) needs many training
  languages in which one language's allophones are another's phonemes, not British and French alone; soft-alignment
  CTC (LCS-CTC; Ye et al. 2025) targets alignments that break on disfluent speech, whereas read OpenSLR 83 aligns
  well and our bias comes from the citation-form labels, not the alignment.
- **Aspiration and duration, blind spots of broad IPA.** French learners often produce English /p t k/ unaspirated and
  shorten long vowels; broad-IPA labels write neither. Measured on the Speech Accent Archive (`saa_aspiration.py`);
  a remedy (a light probe of voice onset time on frozen features, wav2VOT; Tanner et al. 2026, and the duration
  between CTC spikes, given to the scoring head) is left to future work and stated as a limitation.

### 4.3 Round 3: give a frozen backbone more to read

Rounds 1-2 left a linear probe on the frozen backbone as the best detector. Round 3 keeps the backbone frozen and
changes what the output layer reads: a learned softmax-weighted sum of every hidden layer (S11, the SUPERB downstream
recipe; `layer_probe.py`, `finetune.py --layer-weights`), alone and with L2-ARCTIC replay; and, without training,
combinations of a native-fit recognizer with a detector (`saa_ensemble.py`: one's alignment with the other's
posteriors, log-linear mixtures on a fixed grid). The native-fit / detection front is traced by weight interpolation
between the base model and the best native fit (WiSE-FT, `wise.py`).

### 4.4 Round 4: scoring functions at fixed recognizer

`saa_scoring.py`: the log posterior ratio against every other token (reference), against only the substitutions
French learners typically make for that phone (from the L2 phonology literature, fixed before looking at the data),
and the learner's ratio relative to native references at the same position of the paragraph (England natives, or the
eight Phonon renditions the app could use). The metric that matters here is the phone-stratified AUC (§6.2c): a
per-phone recalibration raises a pooled AUC without detecting anything better at a given phone.

### 4.5 Round 5: human-annotated learner speech

The one external recognizer clean of our test sets and better than the base on the Speech Accent Archive (KoelLabs
xlsr-english-01, fine-tuned from the same base on about 41 h including human transcriptions of accented speech)
points to data rather than method. Round 5 trains on British natives (G2P labels, as before) together with the
perceived phones of 18 L2-ARCTIC learners (`l2a_labels.py`; one learner per L1 held out, six in all), as a probe and
with LP-FT, and tests on the six held-out learners and on the Speech Accent Archive's French learners, whose L1 no
training speaker shares.

### 4.6 Round 6: seeds for the controlled comparison

Round 5 and the native-only recipe differ only in the learner data. To separate that difference from training
noise, both recipes (head stage, then LP-FT, fp32, 8 epochs) are trained with two more seeds (`queue_morning.sh`:
`f1-lpft-s1/s2`, `r5-lpft-l2a-s1/s2`), scored with and without broad grouping on the Speech Accent Archive and on
the six held-out L2-ARCTIC learners. A difference counts only if it holds for the mean over the three seeds and its
speaker-bootstrap interval excludes zero; the seed spread is reported next to it.

### 4.7 Round 7: human-annotated errors at the scoring stage

Round 5 puts L2-ARCTIC's human labels into the acoustic model; round 7 puts them into the scoring instead, at fixed
recognizer (`learned_scoring.py`, Hu et al. 2015): for each consonant, a logistic regression on features of the
aligned frames (log posterior ratio, mean log posterior, log duration; then also the ratio against each of the
recognizer's 64 most often emitted tokens), trained on the errors of the 18 training learners, with its penalty
chosen by leave-speakers-out cross-validation among them. Tested on the six held-out learners and on the Speech
Accent Archive's French learners against the plain log posterior ratio of the same recognizer (phone-stratified
AUC, 95 % speaker bootstrap). Vowels, unlabelled in L2-ARCTIC's evaluation, keep the plain ratio, so pooled AUCs
over all reliable positions mix two scales and only the phone-stratified one is read there. Written down before
the first run.

### 4.8 Round 8: late fusion of two detectors

KoelLabs xlsr-english-01 and the base model with broad grouping are the two best detectors on the Speech Accent
Archive and were fine-tuned differently from the same pretrained model (human transcriptions of native and accented
speech; espeak G2P phonemizations of CommonVoice; « G2P-free » in the first version of this paragraph was wrong). Round 8 averages their per-unit log posterior ratios with fixed equal weights (`a+b` in
`saa_common.unit_scores`), each with its own alignment, and reports every pair tried. Written down before the
first run.

### 4.9 Round 9: fusion at the frame level

Round 8's fusion needs two recognizers at inference. Round 9 fuses KoelLabs' and base-broad's posteriors frame by
frame in base-broad's vocabulary (`fuse_posteriors.py`: KoelLabs' tokens mapped by broad symbol, equal-weight
log-linear average, probability floor 1e-6 for unmapped tokens), then scores it like any recognizer (one
alignment). Question: does the frame-level fusion keep round 8's gain? Criterion: its phone-stratified AUC on the
Speech Accent Archive is within the two-way bootstrap interval of round 8's fusion and above base-broad.

### 4.10 Round 10: one model that reproduces the fusion

If round 9 keeps the gain, a single wav2vec2 initialised from the base is trained to reproduce the fused frame
posteriors (knowledge distillation, KL divergence to the teacher's broad posteriors, Hinton et al. 2015) on audio
that needs no labels: the British natives' training set, the 18 L2-ARCTIC training learners and French MLS speech.
Tested like every recognizer; success = significantly above base-broad on the Speech Accent Archive (two-way
bootstrap) with one model's cost. Written down before the first run of either round.

### 4.11 Round 11: human-perceived phones only

Every recognizer we trained saw the British natives with G2P labels (citation forms), which teach it to map what
natives actually say onto dictionary phones: over-normalisation by construction. KoelLabs, the one recognizer that
detects better, was trained on human transcriptions only. Round 11 trains on L2-ARCTIC's perceived phones of the
18 training learners alone, no native data (`finetune.py --no-native`; head stage 10 epochs, then LP-FT 8 epochs,
checkpoints chosen on the L2-ARCTIC validation utterances), and is tested like round 5. Hypothesis: without G2P
labels the recognizer detects French learners' errors better than the base (Speech Accent Archive, two-way
bootstrap). Written down before the first run.

### 4.12 Round 12: more human-perceived phones

Round 11 removed the natives' G2P labels and with them the contrast loss, without beating the base, on 2.6 h of
human transcriptions; KoelLabs had about 41 h. Round 12 adds speechocean762 (Mandarin-L1 children and adults, the
experts' perceived substitutions and deletions from the authors' updated labels, sentences with an unknown sound
left out; `human_labels.py`) to L2-ARCTIC's 18 training learners and repeats round 11's recipe on the union.
Hypothesis: with more human-perceived phones the recognizer detects French learners' errors better than the base
(Speech Accent Archive, two-way bootstrap); also reported against base-broad and round 11. Written down before
the first run.

### 4.13 Test A: is over-normalisation sentence context?

A diagnostic suggested by an external review (Gemini, 2026-12-12): a transformer that sees the whole sentence can
recognise the word and overwrite the acoustic evidence (an implicit language model). The base and f1-lpft are run
with a limited view (`windowed_logits.py`: windows of 0.3, 0.5, 1 and 2 s, each frame taken from the centre of its
window) and scored as usual. Prediction if context is the cause: f1-lpft's over-normalisation on the consonant
contrasts falls towards the base's as the window shrinks, and its detection gap to the base closes. Shorter windows
also hurt both recognizers acoustically (they were trained on whole utterances), so only the difference between
the two recognizers is read. Written down before the first run.

### 4.14 Test B: a frozen self-supervised backbone never trained on phone labels

Every recognizer tested so far had its backbone trained on phone labels (G2P or human). Test B keeps
facebook/w2v-bert-2.0 (600M parameters, 4.5M hours of unlabelled audio, MIT) frozen and trains only a CTC probe on
it (`ssl_probe.py`: learned weighting of its 25 hidden states, uniform start, layer norm, linear layer onto the base
vocabulary) with the British natives' G2P labels, the same data as f1-head; no human annotation. Hypothesis: a
larger backbone whose representation was never pulled towards canonical phones detects French learners' errors
better than the base and f1-head (Speech Accent Archive, two-way bootstrap), with less over-normalisation. Written
down before the first run.

### 4.15 Test C: native fine-tuning with a bounded view

Test A placed native fine-tuning's extra damage in context beyond half a second. Test C repeats f1-lpft exactly
(same data and G2P labels, from f1-head, LP-FT, fp32, 8 epochs) with the encoder limited to blocks of 0.5 s or 1 s
(`bounded_context.py`: independent blocks through every layer, boundaries shifted at random each batch; a per-layer
window would not bound the view over 24 layers), and reads the outputs at the centre of windows of the same length
(`windowed_logits.py`). Prediction if sentence context is what makes native fine-tuning over-normalise: on the
Speech Accent Archive's consonant contrasts the bounded recognizer detects better than f1-lpft (two-way bootstrap
excluding zero) and no worse than the base, while still reading British natives better than the base. Written down
before the first run.

### 4.16 Test D: learner errors made out of real British speech

Tests A-C and rounds 11-12 leave the labels as the cause of over-normalisation: a recognizer trained on G2P
citation forms learns to write the dictionary phone whatever was said. Test D contradicts the dictionary on
purpose, with no annotation and only British voices (an idea of the external review, after SpeechBlender, El Kheir
et al. 2022): in the British training speech, sounds are replaced by another phone of the same speaker (French
learners' typical substitutions, /h/ dropped) and labelled as what was put there, with as many neutral splices of
the same phone so that a splice carries no information (`synth_errors.py`). Before any training, the base model,
which did not align the data, must hear the new phones clearly more often at replaced than at neutral positions.
Then f1-lpft's recipe is run with half of each epoch from this set (d1). Prediction: on the Speech Accent
Archive's consonant contrasts d1 detects better than f1-lpft (two-way bootstrap) and no worse than the base, with
over-normalisation below f1-lpft's, while still reading British natives better than the base. Written down before
the first training.

### 4.17 Test E: retrieval without training and without annotation

PER-MDD (Tu et al. 2025, arXiv:2511.20107) reports an F1 of 69.6 % on L2-ARCTIC with no training, by labelling each
frame from its nearest neighbours in a pool of phone embeddings. Its pool is 500 human-annotated L2-ARCTIC
utterances, read and annotated like its test set. Test E asks whether the idea survives without those annotations
and for French learners (`retrieval.py`): frozen w2v-BERT 2.0 (layer 15, chosen by test B's probe on native speech),
pool = British natives (G2P) and French native speech (MLS), so that a French sound can be matched as such; score =
mean similarity of the 10 nearest neighbours among the other labels minus that among the canonical label. Primary:
that pool and layer, per-utterance mean removed, margin score, on the Speech Accent Archive's French learners,
against the base and base-broad (two-way bootstrap). Secondary, reported in full: the British-only pool, adding
L2-ARCTIC's human labels, the paper's L2-ARCTIC-only pool, other layers, the paper's vote; and the six held-out
L2-ARCTIC learners. Prediction: the primary score detects better than base-broad on the consonant contrasts or on
all reliable positions. Written down before the first run.

### 4.18 Test F: native labels that say what was said

If dictionary labels cause over-normalisation, natives labelled with their own realisations should not. Each
British training utterance is relabelled by the base model (`variant_labels.py`): « rules », its best path through
the sentence's connected-speech variants; « heard », the same plus the British sound it clearly hears where it
rejects the label. f1-head and f1-lpft are then repeated exactly (3 + 8 epochs, fp32) on each set (v1, v2),
validation labels unchanged. Prediction: on the Speech Accent Archive's contrasts both lose less detection than
f1-lpft (two-way bootstrap) and over-normalise less, « heard » the least; success = no worse than the base while
still reading British natives better. Written down before the first training.

*(Stopped before training, 2026-12-12: the natives' labels already chose the variant spoken, §3.3, so the relabelling
changed 0.4 % and 2.2 % of them; RESULTS.md « Test F stopped ».)*

### 4.19 Test G: aspiration from voice onset time

No recognizer separates the stops the Archive's judges heard aspirated (AUC 0.39-0.56, §6.3). `vot.py` measures
the voice onset time of the same stops in the signal, without training. GO: within-group AUC of VOT against the
judges' marks ≥ 0.75; KILL: < 0.65 — in which case either the marks (the judges wrote aspiration on only 56 % of
natives' stressed initial stops, which are nearly all aspirated) or the stop localisation is at fault, told apart
by the physical check: natives' VOT should clearly exceed the French learners'. Written down before the first
run.

### 4.20 Test H: a text-to-speech model as judge

A recognizer trained on text can win by guessing the word; a synthesis model is trained on what a text sounds
like. Liu (2026, arXiv:2611.29985) scores L2 utterances and words without labels by the difference between a frozen
flow-matching TTS's velocity error under the target text and under a counterfactual one. Test H takes the idea to
the single consonant (`tts_counterfactual.py`): Matcha-TTS (VCTK, 109 mostly British voices, phoneme input),
its own alignment, the learner's closest voice, the expected consonant against every other one on the same noised
recording; noise level chosen on British natives only. GO: on the Speech Accent Archive's French contrasts the
score alone reaches the base (0.859 over the mapped positions' own reference), or its equal-weight fusion with
base-broad (both standardised on the England natives) beats base-broad with a two-way interval above zero, on the
contrasts or on all reliable consonants. KILL: below 0.70 alone and no fusion gain. The six held-out L2-ARCTIC
learners are reported beside it. Written down before any learner was scored.

### 4.21 Round S: does more speech help?

The question behind the project: native speech with automatic labels is nearly free, so a recipe is only worth
scaling if detection rises with it. Nested sets of British natives (`native_sets.py`, `native_prepare.py`): nat2
(1.8 h), nat4 (3.6 h), nat7 (7.3 h, the set of every earlier round), nat14 (with VCTK's southern English speakers),
nat25 (with the rest of England, VCTK and OpenSLR 83). VCTK's sentences from the Archive's paragraph are left out.
Two arms at each size, from f1-head, LP-FT, fp32, the same number of steps (test D's), half of the audio spliced:
- **neutral**: every splice puts back the same phone; labels unchanged (G2P only);
- **contradiction**: test D's substitutions, at the same kinds of places.
The neutral arm is also the control test D lacked: d1 took twice f1-lpft's steps, so part of its gain could be
longer training or splicing itself. Measures: phone-stratified AUC (reliable, contrasts), over-normalisation,
errors caught at 5 % of natives flagged, British validation PER, the six held-out L2-ARCTIC learners. Predictions:
(1) at every size contradiction detects better than neutral; (2) detection falls or stays flat with hours in the
neutral arm; (3) it rises in the contradiction arm (slope against log2 hours, learners and words resampled).
Written down before any of these runs.

### 4.22 Round W: errors that know nothing of the learner

Test D's substitutions come from the literature on French learners. If the remedy works because it makes the
dictionary unreliable, not because it rehearses the test's errors, any substitutions should do. The wide set
(`synth_errors.py … wide`) replaces any consonant by any other and any vowel by any other, about as often as
test D; it is trained like round S's arms at nat7, then at nat25. Predictions: on the Archive's French learners wide
is above the neutral arm and no more than 0.01 below the French-typical one; on the held-out L2-ARCTIC learners
(six other L1s) it is above the French-typical one. Also trained: half the spliced audio of nat25 replaced by
L2-ARCTIC's human-transcribed learners (round 5's data), to measure what annotation still adds. Written down before
any of these runs.

### 4.23 Round K: the clean rerun (replaces rounds S and W, and the Archive claims of rounds 1-6 and tests A-D)

The third adversarial review found the Archive's paragraph in OpenSLR 83's training sentences and a scoring convention
that split TRAP's two spellings (Deviations, 2026-12-12). Rounds S and W were stopped before any result. Round K
starts again from the base model:

- **Data** (`clean_sets.py`): no utterance shares four words in a row with the Archive's paragraph, an L2-ARCTIC prompt
  or a sentence of a private diagnostic set (no result reported here comes from it); 164 sentences are reserved for validation (other speakers) and for threshold
  calibration (speakers no recognizer hears). Nested sets of southern English speech with one accent and corpus mix:
  1.5, 2.8, 5.5 and 10.9 h; 19.6 h with the rest of England, reported apart.
- **Arms**, one recipe: a head stage on the arm's own set (816 steps), then LP-FT, fp32, 2720 steps, half of the audio
  spliced: **neutral** (same phone put back, G2P labels), **synth** (test D's French-typical substitutions), **wide**
  (any consonant or vowel by any other, §4.22). Neutral splices now also touch the sounds that replace others.
- **Seeds**: three for every arm at 10.9 h; two for neutral and synth at the smaller sizes.
- **Scoring**: posteriors summed over the tokens that write the same broad phone, for every recognizer
  (`saa_common.merged`), the truth's own convention.
- **Measures**, two co-primary corpora: the Archive's French learners (43; reliable units, and the French contrasts) and
  L2-ARCTIC (all 24 learners, consonants; no arm hears any of it): (a) phone-stratified AUC; (b) on the Archive, with
  per-phone thresholds set on the calibration speakers at 5 % of their phones: errors caught, learners' right units
  flagged, England natives' units flagged; (c) errors caught when 5 % of the learners' right units are flagged.
  Splits reported: units whose phone the substitutions taught, and the others.
- **Intervals**: 95 %, resampling seeds, speakers and words (Archive) or prompts (L2-ARCTIC) together, the same draws
  for every arm.

Primary comparisons and predictions: (P1) neutral − base < 0 on the contrasts and on L2-ARCTIC: native fine-tuning
still loses detection once the leak is gone; (P2) synth − neutral > 0 on both corpora; (P3) wide − neutral > 0 on both,
and wide − synth > 0 on L2-ARCTIC; (P4) slope against log2(hours): not positive for neutral, positive for synth. A
prediction holds only if its interval excludes zero on the corpus named. P1-P3 are tested first at 10.9 h. Anything
else is exploratory. Written down before any run of this round.

### 4.24 Round L: a recipe that can use more speech

Written with round K's seed 0 known (three arms at 10.9 h), its seeds 1-2 and sizes not, and before any run of this
round. Native speech with dictionary labels does not scale: in that first seed 10.9 h of it lower detection on
L2-ARCTIC, and Metzger et al. (2026a, arXiv:2606.16019) find that G2P supervision helps only below 20-30 h of human
annotation, while ASR pretraining is what still helps beyond. Any-sound substitutions repaired about as much as
French-typical ones (seed 0: +0.017 against +0.028 on the Archive, +0.017 against +0.020 on L2-ARCTIC), so
contradictions can be made in any voice, without knowing the learners.

**Choosing without the tests.** Recipes are now chosen on a development set (`dev_eval.py`): speechocean762's official
test half (125 Mandarin-L1 speakers), consonants, the experts' majority label, phone-stratified AUC. No arm hears it.
The Archive and L2-ARCTIC are opened only for the recipe chosen, with three seeds.

- **L1, dose.** In round K about one phone in twenty-five contradicts the dictionary in the spliced half, and the other
  half never does: the word still predicts the sound. `wide25` replaces a sound at 25 % of the positions and puts the
  same sound back at as many. Arms, same recipe, steps and head as round K's seed 0: 7 % in half of the audio (round
  K's wide), 25 % in half, 25 % in nine tenths. Prediction: the development AUC rises with the dose. Expected cost: a
  higher PER on unspliced natives.
- **L2, starting encoder**, at the dose L1 chooses: `wav2vec2-large-robust` (self-supervised only) and the same encoder
  after English ASR training (`wav2vec2-large-robust-ft-libri-960h`), each with a new output layer (head stage at 1e-3,
  then 3e-5, both the same for the two). They differ only by the ASR stage. Prediction: ASR-trained above
  self-supervised.
- **L3, voices**, with the best of L1 and L2: 19.6 h, then a corpus with many more voices (LibriTTS-R, American, about
  2 400 speakers; British voices from Common Voice if the owner accepts its terms).
- **Test I, no training**: verdicts pooled by learner and sound over several words, against word by word.

Claim allowed on the tests: best recipe minus base > 0 on both corpora, three seeds, round K's measures and intervals.
If no recipe beats the base on the development set, none is taken to the tests, and the conclusion is that human
phonetic labels are needed.

### 4.25 Two controls of round K, and the end of the series

Written before either run, with round K's three seeds at 10.9 h trained (two of them read by this session) and no other size read. Both
answer objections a reader can make to P1 (§4.23); both use seed 0, its head (`k-head-cl11-s0`), 2 720 steps, the same
validation sentences and the same evaluation (`core_eval.py`). L2-ARCTIC is primary, the only corpus where P1 held.

- **Plain** (`k-plain-cl11-s0`): the same 10.9 h with no splice at all. The neutral arm is half spliced speech: its loss
  against the base could come from the joins. *Prediction:* plain − base < 0 on L2-ARCTIC, and neutral − plain within
  ±0.01. *What would refute P1's reading:* plain − base not below zero while neutral − base is; the loss would then be the
  splices', and the claim about dictionary labels withdrawn.
- **Plain with a 500 ms view** (`k-plain-b500-cl11-s0`): the encoder sees blocks of 500 ms in training
  (`bounded_context.py`), and every recognizer compared is read in windows of 500 ms (`windowed_logits.py`): the base
  (`base-w500`) and the plain run (`k-plain-cl11-s0-w500`, a reading only, so that the window's effect is not taken for the
  training's). It replaces test C (§4.15), trained on contaminated speech and read on six L2-ARCTIC speakers. *Prediction:*
  plain-b500 − base-w500 < 0 on L2-ARCTIC: without the sentence, dictionary labels still cost detection. *What would
  refute it:* an interval reaching zero; the loss would then need more context than half a second.

One seed each: their intervals carry speakers and prompts, not training. The spread of the three seeds at 10.9 h is given
beside them. No training follows these and the sizes of round K.

### 4.26 How much of the loss is the score's? (no training)

Written before any of these scores, after the article's writer found that leaving the blank out of the competitors halves
the L2-ARCTIC loss of one fine-tuned recognizer (l-asr-s0, -0.046 to -0.021), and after a reader's suggestion. The log
posterior ratio reads the frames of one forced alignment; a recognizer whose posteriors are more peaked can lose there
without hearing less.

- **Score**: segmentation-free goodness of pronunciation, GOP-SF-SD (Cao et al., arXiv:2507.16838, eq. 12): log P(reading) -
  log P(reading with the sound replaced by any sound or by nothing), each summed over every CTC path, broad symbols merged
  as everywhere (`sf_score.py`). One variant, chosen here: no choice among scores after the fact.
- **Recognizers**, seed 0, outputs of the same checkpoints: base; neutral, synth and wide at 10.9 h; plain (§4.25); round L's
  choice; and round K's head stage alone (`k-head-cl11-s0`: output layer and final norm, encoder untouched), never scored
  so far, which separates the labels from the rewriting of the encoder.
- **Measure**: §4.23's AUCs and intervals, L2-ARCTIC primary.
- **Predictions**: (S1) neutral - base stays below zero on L2-ARCTIC with GOP-SF-SD, smaller than with the ratio (-0.040). If its
  interval reaches zero, P1 must be stated as a property of the score, not of what the recognizer hears. (S2) with the
  ratio, neutral - head < 0 on L2-ARCTIC: most of the loss comes from the encoder's training, not from the output layer's
  British labels alone.

### 4.27 One sound, two words (issue #2)

Written before any of these runs; the pairs were built and the option tried for 60 steps on the 1.5 h set (no score
read). Closest work: CR-CTC (Yao et al., arXiv:2410.05101) asks two maskings of one utterance to agree, with the same words
on both sides; Poli et al. (arXiv:2410.00025) make representations less dependent on context by phoneme classification; none
found that changes the word and keeps the sound.

- **Pairs** (`context_pairs.py`): for each utterance of the 10.9 h set, up to four sounds are replaced by sounds its words do
  not expect; the same recorded pieces also go into another utterance of the speaker, where its words expect them, on the
  same 20 ms grid. On the shared frames the two sides are the same samples. Both are labelled with what is heard.
- **Arms** (`finetune.py --pairs-set cl11 --pairs-weight`): 0, 0.3, 1 and 3 times the symmetric KL between the two outputs on
  the shared frames, each side held fixed in turn. Recipe, head, steps and validation of round K, seed 0, pairs for half of
  the audio. Weight 0 sees the same audio and labels: it is the control.
- **Choice** (`arms_eval.py`): AUC on the 18 development learners of L2-ARCTIC. The six held-out learners and the Archive are
  opened for the best weight above 0 and for weight 0, once.
- **Predictions**: best weight - weight 0 > 0 on development, then on both tests; best weight - base > 0 on both tests.
- **Stop**: no weight above 0 better than 0 by its interval on development.

### 4.28 Minutes of transcribed learner speech (issue #4)

Written before any of these runs. Round 11 (2.6 h of L2-ARCTIC's human transcriptions, 18 learners) is the only training that
lost nothing. How little of it is enough?

- **Arms**: 10, 30 and 75 minutes drawn at random from its training utterances, repeated to the same 2.6 h so that the steps
  are equal; round 11's own recipe (head stage 970 steps, then LP-FT 776 steps at 5e-6, no native speech), seed 0. Round 11
  itself is the 2.6 h point. Every arm selects its checkpoint on the same 150 labelled utterances, to be counted with its
  minutes.
- **Measure**: the six held-out learners and the Archive, all opened: a curve, nothing to choose. The development learners are
  in the training set here.
- **Prediction**: detection rises with the minutes; 2.6 h - 10 min > 0 on the held-out learners.
- **Left out of this first pass**: choosing the utterances by disagreement (issue #4's second half).

### 4.29 The listening index (issue #1)

Written before any stimulus was scored. Closest work in the issue (de Heer Kloots & Zuidema, arXiv:2407.03005: the bias exists
in wav2vec2 on synthetic /l/-/r/ continua).

- **Stimuli** (`listening_index.py build`): 500 pairs from the calibration speakers (no recognizer trained here heard them;
  sentences no round K run read). One recorded consonant q goes, at the same loudness, into a word that expects another
  consonant p (side A) and into a word that expects q (side B). Four versions: clean, and speech-shaped noise over the
  sound at 10, 5 and 0 dB, the same noise on both sides.
- **Answer**: log P(reading with q) - log P(reading with p), over every CTC path, broad symbols merged. Negative: p preferred.
- **Index**: share of A where p is preferred minus share of B where p is preferred, averaged over the four versions: how often
  the word alone changes the answer on the same sound. Free of any scale, so recognizers can be compared. 0: never.
- **Recognizers, primary set**: every one that never trained on L2-ARCTIC and whose weights are kept: the base, GBPhone, ZIPA,
  PhoneticXEUS, POWSM, and this repository's rounds 1, 2, test D, K and L.
- **Test**: Spearman correlation of the index with the phone-stratified AUC on L2-ARCTIC (24 learners), then again leaving out
  each family (external; output layer only; native labels; contradictions; ASR encoder). Families, not runs, are the
  independent evidence. KoelLabs and the runs trained on L2-ARCTIC are reported apart, on the Archive or the held-out
  learners.
- **Prediction**: rho <= -0.7. **Stop**: weaker than -0.5, or lost when one family is left out.

### 4.30 Phonological features on a frozen encoder (issue #6)

Written before any learner was scored this way. Feature directions follow SPAM (Bharadwaj et al., arXiv:2607.09020, §III): the
frame at the centre of each sound, PanPhon features split into « has it » and « has its opposite », one direction per
channel, the mean of the sounds that have it minus the mean of the others.

- **Encoders**, never trained here: WavLM-Large (the published choice), w2v-BERT 2.0, XLS-R 300M; also the base recognizer's
  own encoder, read the same way, which tells the reading's effect from the encoder's. Every layer.
- **Natives**: 2 000 utterances of the 10.9 h set, dictionary labels, sounds located by the base recognizer's CTC spikes (as for
  learners). Departures from SPAM: hours of dictionary labels instead of a minute of human ones, hence means trimmed by a
  tenth on each side; each speaker's mean frame removed.
- **Score** (`feature_map.py`): squared distance of the sound's activations to the native mean of the expected sound, minus the
  distance to the nearest other sound of its class (consonant or vowel), with the natives' pooled within-sound covariance
  shrunk by a tenth towards its diagonal.
- **Combination with the base recognizer**: both scores standardised within each sound over all learners, without labels, and
  added with equal weights.
- **Choice**: encoder and layer by AUC on L2-ARCTIC's 18 development learners, once for the score alone and once for the
  combination. The held-out learners and the Archive are opened for these two.
- **Predictions**: alone, below the base (test E's retrieval was); combined, above the base on development and on both tests.
- **Stop**: the combination not above the base by its interval on development.

### 4.31 One verdict per sound over several words

Written before any of these numbers. The app judges each sound of each sentence and, so as never to blame a native, misses
about six errors in seven. A learner's habit shows over several words. Witt & Young (2000) already separated systematic from
isolated errors, inside one utterance's score; no evaluation of speaker-level profiles against human labels found
(2026-12-13, one search).

- **Question**: after M words with a sound, does the recognizer know that this learner misses it? And is a mean of scores better
  than counting red sounds, which is what « Mes sons » does?
- **Data**: L2-ARCTIC, 24 learners, consonants said at least 20 times by the learner; base recognizer. Scores are put on a native
  scale: the share of calibration speakers' same sounds scored worse (`core_eval.py`'s calibration set).
- **Truth**: the learner's error rate on the words not shown to the recognizer, by the human transcriptions; a sound is « missed »
  when that rate is 30 % or more.
- **Verdicts from M = 1, 3, 5, 10, 20 random words** (200 draws): mean of the native-scale scores; count of words beyond a limit
  passed by 0.5 % of native sounds (the app's severity).
- **Measure**: AUC over learner x sound, and the share of missed sounds found when 5 % of the sounds that are not missed are named.
- **Prediction**: with 10 words the mean reaches an AUC of 0.9, and beats the count at every M above 1.

### 4.32 The best recognizer we can build with what we may use

Written before any of these runs. Rounds K and L ask what can be done without annotation. This one asks what serves the app: human
transcriptions of learners are allowed (L2-ARCTIC, for a private, non-commercial use).

- **Learners**: L2-ARCTIC's 18 non-held-out learners split again: 12 to train, one per first language to choose (ZHAA, TXHC, TNI,
  YKWK, NJS, TLV). Tests, opened for the chosen arm only: the six held-out learners and the Archive's French learners.
- **Arms**, round K's recipe (head stage 816 steps, then 2 720 steps at 5e-6, seed 0), by what fills the audio: (a) learners only;
  (b) half natives, half learners; (c) half natives, a quarter learners, a quarter French-typical splices; (d) half learners, half
  splices, no plain natives. Learners' 1.7 h are repeated as needed.
- **Sentences apart** (added before any run, 2026-12-13): every sentence of L2-ARCTIC's evaluation is also read by its training
  learners. A third of the 181 sentences (60, drawn with seed 0, `l2a/unseen.json`) is therefore left out of training, and
  L2-ARCTIC's AUCs are read on those; the sentences heard in training are given beside them, to see what the overlap is worth.
- **Choice**: AUC on the six choosing learners. **Prediction**: (c) best, above the base on the choosing learners and on both tests.
- **If it passes**: its 4-bit export, its own scoring head, and the app's full verdict against the one in production (§ RESULTS,
  « the application's own verdict »), on the Archive and on the live takes. Only that decides whether the app changes.

### 4.33 Aspiration of /p t k/ (issue #7)

Written before any of these numbers. Martin et al. (arXiv:2306.06232) find aspiration in HuBERT's early layers on native speech.

- **Labels from English**: word-initial /p t k/ before the vowel of a stressed first syllable (aspirated) against /p t k/ after a
  word-initial /s/ before such a vowel (not), in the 10.9 h of British natives. Same stops, vowels balanced.
- **The encoder hears no /s/**: it is given only the sound from 10 ms before the release to 150 ms after it (`vot.py` finds the
  release). A logistic regression on the mean of its frames, by layer.
- **Compared with** the measured voice onset time itself, which needs no model.
- **Tests**: AUC on native speakers kept apart; on the Archive's French learners, correlation with the measured voice onset time,
  and the gap between French learners and England natives.
- **Prediction**: 0.9 or more on natives. **Stop**: below 0.8, or no better than the voice onset time, in which case the app can
  use the measure alone.

### 4.34 What the F1 published on L2-ARCTIC measures

Written before any of these numbers, except two facts read in the corpus and in public code (2026-12-13). On the standard split
(12 learners to train, 6 to validate, 6 to test), **896 of the 900 test sentences are also read by the training learners**. And the
usual metric (IF-MDD's `mpd_summary`, MDD-Metric) aligns the system's output with the *human transcription* and never counts an
added phone as a false alarm. The two highest F1 known to us, 69.6 % (PER-MDD, arXiv:2511.20107) and 71.8 % (CROTTC-IF,
arXiv:2604.22133), come with phone error rates of 104 % and 47 %, that is, with many added phones.

- **Data**: `chikingsley/l2-arctic-manual-v5.0-16k` (the corpus' own reference phones, transcriptions and time marks), standard split.
- **Two scores for the same output**: the usual F1; a strict one, where the output is aligned with the reference phones and an
  added phone counts as a false alarm unless the human heard one there too (the older function of the same public code).
- **Systems that do not listen**: (a) text only: at each place of the sentence, what most of the 12 training learners said if
  enough of them missed it (limit chosen leaving one training learner out), the reference otherwise; (b) all 39 phones, for each
  reference phone.
- **PER-MDD reproduced** (HuBERT-large fine-tuned for recognition, 500 training files, middle frames, 10 neighbours, similarity 0.7),
  then with neighbours from the same sentence forbidden.
- **A fixed recognizer** (base): its output; its second choice added after each phone; one to four random phones added.
- **Predictions**: (b) passes 80 % on the usual F1; (a) passes 30 %; PER-MDD's F1 falls by 3 points or more without the same
  sentence and below 50 % on the strict score; added random phones raise the usual F1 of the base.

### 4.35 Second opinions on the untouched base (after the literature review of 2026-12-13)

Written before any of these numbers. The review's cross-reading (notes of 2026-12-13): what gained, here and in print, is a second
opinion beside the frozen base; what lost is any training of the encoder on labels that never contradict the word. Two readings need
no training.

- **An earlier exit.** De Cristofaro et al. (arXiv:2602.10350) decode this very checkpoint after fewer encoder layers and get a lower
  phone error rate on a language it never saw, with phones right at layer 22 and overwritten later. Arms: the base read after layers
  22, 20 and 18 (`logits.py base-x<N>`: the last layers removed, the same output layer), scored as every recognizer.
- **Another recognizer built without learner annotation**: HuPER (arXiv:2602.01634, MIT weights), alone and averaged with the base.
  Its 39 American phones need a spelling of the British units first; second step.
- **Choice**: AUC on the 18 development learners of L2-ARCTIC (nothing is trained on them). The six held-out learners and the Archive
  are opened once, for the best arm, only if it passes the base on development.
- **Prediction**: layer 22 passes the base on development by 0.005 or more; layer 18 is below it. **Stop**: no layer passes the base.
- **More opinions** (added 2026-12-13 after HuPER + base passed, before any of these numbers): recognizers that never heard
  learners' transcriptions, added one at a time to HuPER + base while the development AUC rises by 0.003 or more (ZIPA, XEUS, POWSM,
  GBPhone, the ASR-encoder run, the French-typical splices run; equal weights). The tests were opened for HuPER + base: a larger set
  is read on them as exploratory.

### 4.36 The second opinion inside the application's own verdict (written 2026-12-13, before its numbers)

§4.35 averages bare scores. The application shows something else: each sound's distance to four native voices, averaged with a
scoring head (§6.3). Does a TIMIT-trained second recognizer still help there?

- **Partner.** The small recognizer (`timit-small`, wav2vec2-base, 95 M parameters; its training set is known from its name
  only, no model card) if, averaged with the base on the development learners, it gains at least two thirds of what the first
  large one gains (+0.022 of +0.033); else the first large one (`timit-xlsr`). The second large one's unnamed output is named
  first (`logits.py`): a reading fix, judged on development.
- **Verdicts.** Each recognizer is judged as the app judges, in its own vocabulary: comparison with the native voices, and a
  head trained for it on simulated errors in speech it never heard (the application's `head_pipeline.sh`). Reference: the base at full
  precision with its own head. Fused verdict: the mean of the two recognizers' values, sound by sound, equal weights.
  Secondary, cheaper: the two comparisons averaged, the base's head alone.
- **Measure.** The Archive's 43 French learners against their human transcriptions (`app_verdict.py`: four England natives
  are the voices, ten are judged): AUC on reliable sounds (primary), on the French contrasts, errors caught when 5 % of these
  natives' right sounds are flagged. 95 % over 2 000 draws of speakers and words.
- **Prediction.** Fused − base ≥ +0.015 on the reliable sounds, interval above zero. If the interval holds zero, the gain of
  §4.35 does not survive the app's verdict.
- **Live takes** (one native, one learner, no label; the application's `compare_verdicts.ts`): the learner's sounds flagged per sentence at
  the native's rate, mean over rates 0.01 to 0.44, must not fall (the interval of the difference not wholly below zero). Sounds
  are averaged where both recognizers kept the same reading of the take; elsewhere the base's value stays.
- **If both hold**: the 4-bit export and its size and time in a browser are measured before anything is proposed to the application.
- **Not blind.** The Archive was read for these recognizers' bare scores (§4.35); this reading says whether that gain reaches
  what the user sees.

### 4.37 A second opinion without a second recognizer (written 2026-12-13, before its numbers)

A second recognizer doubles what the app downloads and computes. Where does its gain come from: the hand-labelled convention
it learned, which a small head on the base's own encoder could carry, or its different encoder, which only a second model gives?

- **Method** (`second_head.py`). The base encoder stays frozen, so its own outputs do not move. Small heads on its hidden
  layers learn to give the frame posteriors of the first TIMIT recognizer (distillation: Hinton et al. 2015; ensembles of
  acoustic models: Chebotar & Waters 2016, Gao et al. 2020). No transcription is read, only speech: the 10.9 h of British natives
  and the 12 training learners of §4.32, their 60 left-out sentences excluded (pseudo-labels on unlabelled learner speech:
  Yang et al. 2022). Three heads in one pass, one seed: a linear layer on the last hidden layer; a linear layer on a learned
  sum of all layers; that sum through two narrow transformer layers (3.9 M parameters).
  Frame-wise distillation between two CTC models fails when their spikes fall on different frames (Kurata & Audhkhasi 2019;
  round 9). Here the head has no timing of its own to defend: it copies the teacher's, and is scored at its own alignment.
- **Read on** the six learners recipes are chosen on (§4.32), new sentences only, as the head's score averaged with the base's.
- **Prediction.** The best head, averaged with the base, gains at least half of what the teacher itself gains there. Under a
  quarter, the gain belongs to the second encoder: a second model is the only way.
- **If it holds**: the tests are opened once for the chosen head (held-out learners and the Archive, exploratory as §4.35),
  then the application's own verdict (§4.36) with that head as the partner.
- **Whose speech the head must hear** (added 2026-12-13 after the first heads, before these numbers). The head kept the gain on
  held-out learners, a third of it on French learners, having heard no French speaker of English. Two runs, read on the six choosing
  learners (new sentences): natives alone (`h2n`), to see what 1.2 h of learners' speech was worth; then natives, the 12 learners
  and French natives' English from web video (`h2f`, speech alone, subtitles unused). Prediction: `h2n` loses at least a third of
  the transformer head's gain; if it loses nothing, learners' speech is not the lever and French speech should not be expected
  to help. `h2f` is read on the Archive once (exploratory): above `h2x`'s +0.010 or not.
- **Its control** (added before any of these runs was read). Web speech differs from the corpora by its microphones, rooms and
  spontaneity, not only by its accent. `h2w` is `h2f` with the same hours of British natives from the same kinds of videos
  (talks, courses, cooking, press conferences) in place of the French. Both sets: `web_set.py`, 12 h, the same time for every
  source. The claim « the head must hear French speakers » needs `h2f` above `h2w` on the Archive, not only above `h2x`.
  No speaker label is checked by ear: a French source may hold other voices (questions, hosts).
  Corrected before the runs (external review): one voice, one source (the two playlists of one speaker are merged) and the two
  courses taught with a non-French colleague are left out.
- **Is French speech what the head lacks?** (2026-12-13, `head_fidelity.py`, no human label read.) KL(teacher ‖ head) per frame,
  mean over speakers: 0.169 on the Archive's 43 French learners, 0.153 on its 14 England natives, 0.184 on the held-out
  L2-ARCTIC learners, 0.169 on those heard in training. The head follows its teacher on French learners as well as anywhere, so
  `h2f` is now expected to bring nothing above `h2w`. What the head loses is spread evenly: it has to copy better everywhere.
  `h2n` (natives alone) then read 0.820 with the base on the choosing learners' new sentences, +0.028 [+0.008, +0.054] over it,
  against +0.031 for `h2x`: the prediction (a third of the gain lost) fails, learners' speech is not what teaches the head. By
  the rule above `h2f` and `h2w` are not run, and the web download is stopped (owner's decision, issue #9 keeps the idea).
- **A closer copy** (written before its numbers). `h3`: the same heads, the 19.6 h of natives in place of 10.9 and 8 passes in
  place of 3; speech alone, one seed. Prediction: KL on French learners under 0.14, and base + head at 90 % or more of the teacher's
  gain on the six choosing learners (new sentences). Then read once on the Archive (exploratory).

### 4.38 The application's verdict: what it throws away, and 980 learners nobody had read (written 2026-12-13, before its numbers)

With the same recognizer the bare posterior ratio ranks the Archive's sounds at 0.784 and the application's value at 0.694 (phone-stratified,
so one limit for every sound is *not* the reason: RESULTS said so wrongly on 2026-12-13). Reading the code gives a suspect: the comparison
with the native voices is `-10 max(JS(learner, natives) - spread, 0)`, where the spread is the farthest of the four natives from the three
others. 63 % of the sounds (59 % of the French learners') fall inside it and get exactly 0: among them nothing is ranked.

- **New speakers.** The Archive's CMU edition holds about 980 transcribed readings of the same paragraph by learners whose first
  language is neither English nor French. No script of this project had read them. *Choosing* set: every language but the Romance ones.
  *Confirming* set: the Romance languages (Spanish, Portuguese, Italian, Romanian, Catalan, …), the nearest to French, read once. Then the 43
  French learners, read once more, and the live takes.
- **Values** (recognizer: the base at full precision; head: the shipped `head-uk`; natives to compare with: the same four England
  readers as before). Shipped: the mean of the clipped comparison and the head. Candidates: the comparison without the clip; without
  the spread; the posterior ratio less the four natives' at the same place; and a logistic regression of the human label on five numbers
  (clipped comparison, unclipped, head, posterior ratio, the natives' posterior ratio there), fitted on the choosing set. It is given neither the sound
  nor its place, so that it cannot learn the paragraph. The candidate with the best AUC on the choosing set (speakers left out
  by language for the regression, 5 folds) is the only one read further.
- **Success.** On the French learners, chosen - shipped: AUC on reliable sounds above zero with its interval, contrasts not lower, and more
  errors caught where 5 % of the natives' right sounds are flagged. On the live takes: the learner's flags at the native's rates not
  lower (point estimate). Only then the levels are set again and the application changes.
- **Amendment** (2026-12-13, after the choosing set, the Romance and French learners and the live takes were read for the bare posterior
  ratio). The ratio won on the Archive and failed on the live takes (0.27 flags per learner sentence against 2.24). Reason found on the
  natives, no learner needed: the recognizer does not write some British vowels (/ɒ/, /əʊ/, /eə/), so natives score low there. The
  Archive's « reliable » places leave them out (the natives' ratio is under -2 at 4 % of the reliable places, at 51 % of the
  others), but the app judges every sound. So: (1) natives' false alarms are counted on **every** place from here on; (2) the ratio is
  read against the natives' voices at the same place. Candidates, chosen on the choosing set by the errors caught (reliable places) where
  1 and 2 % of all the natives' sounds are flagged, the app's range: the ratio less the natives' mean; the same only where the natives' mean
  is under a limit of 0 or 2 (a sound the recognizer hears in natives is judged as it is); each alone and averaged with the head or with
  the shipped value. Then the French learners and the live takes are read again; the French learners are no longer fresh for
  this question, and the report says so.
- **Same speakers, other question.** The second opinions of §4.35 and §4.37 (first TIMIT recognizer, head `h3`) are read once on all the
  new learners: their gain over the base on people no choice was made on. Prediction: base + TIMIT at least +0.02, base + `h3` at least +0.015, both
  intervals above zero.

### 4.39 The distilled head inside the application's new verdict (written 2026-12-13, before its numbers)

The application's verdict now adds a fifth of the base's posterior ratio less the four native voices' at the same place (§4.38). The head `h3`
(§4.37) gives a second ratio from the same encoder pass. §4.36 rejected a second opinion on the old verdict, partly on a broken take.

- **Values.** `shipped`: today's. `mean`: the two differences (base, `h3`) averaged in place of the base's. `sum`: the head's difference added
  to the base's, each with a fifth. The four natives are read by the head too. One of the two is chosen on the 813 choosing learners by
  the errors caught where 1 and 2 % of all the natives' sounds are flagged.
- **Read next**: the 159 Romance and 43 French learners (neither is fresh for the verdict); a private diagnostic set of annotated takes, which
  decides (owner's rule of 2026-12-13); the recorded native, who must not get more red sounds at the same limits' native rate.
- **Adopted** if, on the private set, it catches more errors at 1 and at 2 % of the British voices' sounds, with an interval above zero at
  one at least and not below zero at the other, and the French learners' errors caught do not fall (point estimates). Otherwise the application keeps its
  verdict and the question is closed. If adopted: its export, size and time in a browser come before any product change.

### 4.40 Accent groups inside the encoder: distances between their centroids (written 2026-12-13, before its numbers)

The owner's request: make it a standing part of the method to look at where groups of speakers (British natives, French learners,
other first languages) lie in the latent space, and to follow the distance between their centroids through layers and through
training. Every result so far is read at the output (a score, an AUC); none says where in the encoder a learner's sound stops
differing from a native's. The paper's limit « nor do we know in which layers the loss arises » is this question.

- **Closest work** (identifiers checked on arXiv; contents from a literature pass, to be read in full before citing).
  Bartelds et al. 2022 (arXiv:2011.12649) measure each Archive speaker's distance to US natives with word-level DTW on wav2vec 2.0
  layers and find the middle layers closest to human ratings: per-speaker, no group centroid, no sound-by-sound map, no training
  effect. Törö, Suni, Šimko 2026 (arXiv:2612.05214) cluster 91 first-language groups of the Archive by mean-pooled centroids of a
  pretrained and a language-identification model: the map of groups exists; no native-against-learner distance per sound in units
  of the spread, no phone recognizer. Yang et al. 2023 (arXiv:2306.06524) show t-SNE plots where an ASR-fine-tuned model « looks
  accent-invariant » and report that fine-tuning changes the top layers most (as Pasad et al. 2021): no distance, no statistics.
  Wang, Yang, Yuan 2025 (arXiv:2503.04814) call « normalization through fine-tuning » the loss of task-irrelevant information after
  the middle layers, for speaker sex in native Mandarin. Cheng et al. 2026 (arXiv:2608.30853) find first languages still separated
  in deep layers of ASR models. Nobody found compares, for the same sound, the distance between natives and learners before and
  after fine-tuning. The estimator is the cross-validated Mahalanobis distance of Walther et al. 2016 in its closed form.
- **Data** (`latent_frames.py`). The Archive's paragraph, same text for all: 14 natives of England (22 of the United Kingdom as a
  check), 43 French learners, the 972 learners of other languages, of which each first language with at least 20 speakers is a group.
  One point per speaker, sound (219 units) and layer (25): the hidden state at the centre of the sound, placed by the base's outputs
  for every encoder, the speaker's mean frame removed, each layer reduced to 128 principal components.
- **Distance** (`latent_accents.py`). At one sound and one layer, squared distance between two centroids after whitening by the
  within-group covariance pooled over the disjoint groups (shrunk by 0.1), less the part sampling noise alone gives:
  |m_A - m_B|² - v_A/n_A - v_B/n_B. Zero on average for two samples of one population. Averaged over the 181 reliable units, over
  those where at least 20 % of the learners were heard to err, and over those where under 5 % were. Intervals: 500 resamplings of
  speakers and units, the same for every encoder; a difference between encoders is taken within a draw.
- **Encoders**: the base; fine-tuned with dictionary labels (`k-neutral-cl11-s0`) and with contradictions (`k-synth-cl11-s0`); the
  TIMIT recognizer and the control with its encoder and dictionary labels (`x-xlsr-cl3-s0`). One seed each.
- **Predictions.**
  1. *The measure sees accents* (base). England - French is above zero with its interval at some layer, and largest in layers 8 to 20.
     Among the first-language groups, at least two of Spanish, Portuguese and Italian are among the four nearest to French.
  2. *It sees errors.* Across the reliable units, England - French correlates with the share of French learners heard to err
     (Spearman at least +0.3 at the layer where the distance is largest).
  3. *Fine-tuning on dictionary labels pulls learners towards natives at the top.* On the units where French learners err, England -
     French at the last layer is lower after fine-tuning than in the base (difference under zero with its interval), and the same on
     the other learners. In layers 0 to 12 the difference is under a tenth of the base's distance.
  4. *Contradictions keep them apart.* At the last layer, on the units where learners err, contradictions - dictionary labels is
     above zero for the other learners (972 speakers; the French are too few to predict).
  5. *Labels, same encoder.* At the last layer, on the units where the other learners err, the TIMIT recognizer keeps a larger
     distance than the control with dictionary labels, each relative to its own layer of largest distance.
- **Limits known beforehand.** Fourteen natives carry every distance to England. Whitening is by each encoder's own spread, so a
  distance can fall because the groups come closer or because every group spreads out; the units where learners are right serve as
  the reference for that. The centre of a sound comes from the base's alignment, which is worse where a sound is missing. The
  principal components are fitted on the speakers measured.
- **If prediction 3 fails**, the loss of detection does not come from learners' sounds merging with natives' in the encoder, and
  the output layer or the alignment is where to look next.
- **Amendment, the same day, before any number** (the owner: add the Archive's other natives). The 163 natives of English born outside
  the United Kingdom are read too (`saa_natives.py`; 120 from the United States, the only country with at least 20). The United States
  natives are one more disjoint group and a second native reference: every distance to England is also given to them, with 120
  speakers instead of 14. They speak another accent than the one taught, so England stays the reference of the predictions.
  Added prediction 6: in the base, England - United States is above zero and smaller than England - French at the layer where
  England - French is largest. Predictions 3 and 4 are also read against the United States natives; the same sign is expected.
- **The measure is checked first on known answers** (added before any number): two random halves of one group must give zero, and the
  same halves with one moved by one unit of the within-group spread must give one, at every layer, for the French (43), the other
  learners (972) and the United States natives (120). If the French halves are off by more than 0.1 on average, the measure is not
  usable with groups of that size and no prediction is read until it is repaired.
- **After reading the four closest papers in full** (before any number). What they do, to be comparable: the vector at the middle of
  the phone (Törö et al.; Wang et al.), principal components before comparing (Wang et al., 100), groups of at least 5 speakers (Törö
  et al.; ours 20). What none of them does, and therefore rests on the known-answer check above: the within-group spread as the unit,
  the correction for group size, the speaker's mean removed, one position of the text rather than one phoneme pooled. So the
  published measure of Törö et al. (dimensions z-scored, cosine distance between centroids) is reported beside ours at every layer,
  with two halves of the French group as its own zero. **What their results let us expect, as checks of our pipeline**: the accent
  distance peaks in the middle layers and falls towards the top (Törö et al., layers 13 to 28 of 48; Bartelds et al., layer 17 of 24
  pretrained, 10 after ASR fine-tuning); fine-tuning changes about the top third and leaves the lower layers alone (Yang et al.;
  Wang et al.); French lies nearer the Romance and European groups than the South Asian ones (Törö et al.). Bartelds et al. validate
  against human native-likeness ratings of 280 Archive speakers: to be used as an external check if those ratings are public.
- **From here on**: each new recognizer that is kept gets its `latent_frames.py` file and a line in this analysis.

### 4.41 A control matched to the TIMIT recognizer: American speech, many speakers, dictionary labels (written 2026-12-13, before its run)

Two adversarial reviews of the short paper (2026-12-13) agree: the control `x-xlsr-cl3-s0` does not carry the claim that hand-made
labels make the partner useful. It has 14 British speakers against several hundred American ones, its labels are aligned by the base
(so its errors are tied to the base's), and alone it is a far worse detector than the TIMIT recognizer (-0.052 against +0.007 on
the 972 learners). It rules out « any second XLS-R helps », nothing more.

- **Run** `x-xlsr-us3-s0` (`us_labels.py`, then `finetune.py --encoder facebook/wav2vec2-xls-r-300m`, the recipe of the first
  control: learning rate 3e-5, 10 000 steps of 100 s, one seed). Speech: 2.8 hours of LibriSpeech train-clean-100 (Panayotov et al.
  2015; read American English, CC BY 4.0), the same amount as the first control, spread evenly over its 251 speakers; validation 0.5 hour of
  dev-clean, other speakers. Labels: eSpeak NG en-us, the dictionary form of each word, not aligned by any recognizer.
- **Read** like the TIMIT recognizers: its vocabulary is the symbols its labels contain, the British units it cannot write are read
  as their nearest symbol by the same rules (`saa_common.spell`). Alone and averaged with the base, on L2-ARCTIC (24 learners) and
  on the 972 learners, the paper's score.
- **What still differs from the TIMIT recognizer**: the corpus (audiobooks against read sentences), 251 speakers against TIMIT's
  several hundred, and the labels (dictionary against hand). Accent, encoder, recipe and amount of speech no longer differ.
- **Prediction, if hand labels are what matters**: averaged with the base it brings less than half of the TIMIT recognizer's gain on the
  972 learners, and (base + TIMIT) - (base + this control) is above zero there with its interval. Expected: it holds, and the control
  alone is below the base.
- **If it brings a gain like TIMIT's**, the partner's gain comes from American speech of many speakers, not from hand labels: the
  paper then says « a second recognizer of another accent and corpus », and the claim about labels is withdrawn.
- **Either way** the paper reports both controls, and the plain mean and the mean of ranks (the reviews: the control's scores are
  more spread than the base's).

### 4.42 Which weights matter to hear learners, and which ones fine-tuning moved: Fisher information (written 2026-12-13, before its numbers)

The owner's request: use Fisher information (Rao) to measure how sensitive the recognizer is to its weights. §5.3 planned it and
never ran it. The loss of detection comes with the training of the encoder (RESULTS, round K), and a uniform pull towards the
starting weights (L2-SP) did not prevent it.

- **Closest work** (identifiers checked; method sections read by a literature pass unless said). Kirkpatrick et al. 2017
  (arXiv:1612.00796): the diagonal Fisher as the importance of a weight, and the overlap of two Fishers layer by layer. Kunstner et al.
  2019 (arXiv:1905.12558): the Fisher needs labels drawn from the model, not the observed ones. van de Ven 2025 (arXiv:2502.11756): one
  drawn label per input and 500 inputs are enough. Qian et al. 2024 (arXiv:2407.06800): on Whisper, Fisher overlap predicted which
  language is forgotten, and EWC did not protect it. Vander Eeckt and Van hamme 2022 (arXiv:2112.09427): EWC no better than plain
  fine-tuning for accents; distillation best. Li et al. 2018 (arXiv:1802.01483): Fisher weighting adds little to L2-SP. Nothing found
  for mispronunciation detection. The CTC case (Cho et al. 2015, arXiv:1509.03475) is taken frame by frame here, a choice of ours.
- **First, without any Fisher** (`drift_kl.py`, outputs already stored): for every fine-tuned recognizer of round K and after with outputs on
  L2-ARCTIC, the mean frame-level KL divergence from the base's posteriors to its own, on learners' speech and on native speech.
  **Prediction A**: across recognizers, the KL on learners' speech ranks the loss of AUC on L2-ARCTIC (Spearman at least +0.5 between KL
  and base - recognizer). If it fails, « staying close to the base on learners » is not what protects detection, and EWC has no reason
  to help.
- **Fisher** (`fisher.py`). Base weights, evaluation mode. For each utterance, one symbol per frame drawn from the frame posteriors
  (blank included), the gradient of the summed log-probability of the drawn symbols, squared per utterance, averaged over utterances;
  two draws each. Two Fishers: 500 utterances of learners (L2-ARCTIC, audio alone, the 12 training learners) and 500 of British natives
  (the validation speakers).
- **Diagnostics**, per transformer layer: (1) the overlap of the learners' and the natives' Fisher (Kirkpatrick's formula); (2) for a
  fine-tuned recognizer, half the Fisher-weighted squared displacement, under each Fisher, beside the plain squared displacement.
  **Check of the approximation**: summed over the weights, (2) must be within a factor 3 of the measured KL of `drift_kl.py` for the
  recognizers nearest the base; otherwise the diagonal quadratic form is not read.
- **Prediction B**: the overlap is above 0.9 in every layer (learners and natives lean on the same weights), which is the situation
  where EWC cannot protect one without freezing the other (Qian et al.). **Prediction C**: more than half of the learners'
  Fisher-weighted displacement of the dictionary-label recognizer lies in layers 17 to 24.
- **Decision rule for a remedy**: EWC with the learners' Fisher is trained (one run) only if prediction A holds and some layer's
  overlap is under 0.9. Otherwise the remedy tried is the one the literature found better, distillation towards the base on unlabelled
  learners' speech, in a protocol of its own.

### 4.43 Does the fine-tuned recognizer lean on the context? Attention limited to a window (written 2026-12-13, before its numbers)

The owner's request: look at the transformers' attention. The hypothesis of the paper is that dictionary labels let the recognizer
guess the sound from the word. Raw attention weights are not a faithful account of what a model uses (Jain and Wallace 2019,
arXiv:1902.10186; Mohebbi et al. 2023, arXiv:2301.12971), so the test is an intervention.

- **Closest work** (identifiers checked; abstracts read). Meng, Goldwater, Tang 2025 (arXiv:2505.22487) measure the effective context
  of speech encoders by truncating the input. de Heer Kloots and Zuidema 2024 (arXiv:2407.03005): in wav2vec 2.0 a bias from what the
  language allows appears early and ASR fine-tuning amplifies it. Pouw et al. 2024 (arXiv:2406.15265): one neighbouring phone is enough of a
  cue for assimilation, written in by the lower layers. Mohebbi et al. 2023 (arXiv:2310.09925) apply Value Zeroing to XLSR-53 CTC
  models. Nothing found for mispronunciation detection. In this project (§4.25) the whole input cut to 0.5 s kept the loss: the
  question left is one of layers.
- **Intervention** (`logits.py`, a name `<run>@a<k>-<first>-<last>`): at inference, in layers first to last, a frame attends only to frames at most
  k away. k = 12 (about half a second in all) and k = 3 (about one sound); layers 1-8, 9-16, 17-24 and 1-24. Recognizers: the base,
  dictionary labels (`k-neutral-cl11-s0`), contradictions (`k-synth-cl11-s0`). The positional convolution at the encoder's entry still
  sees 2.5 s: it is not touched. Check: with k larger than the utterance, the outputs equal the stored ones.
- **Read**: the paper's score and AUC on L2-ARCTIC (24 learners) and on the 972 learners; native PER of each setting, to see what the
  window costs.
- **Prediction 1**: limiting layers 17-24 to k = 12 costs the base under 0.01 of AUC on both corpora (its upper layers do not need
  far context to detect).
- **Prediction 2, the hypothesis**: the same limit gives back part of what fine-tuning lost: (dictionary labels, limited) -
  (dictionary labels, free) is above (base, limited) - (base, free), interval above zero, on the 972 learners. Expected: it fails,
  since the 0.5 s input did not help; a failure here closes the « far context » reading, and what remains is context within a sound
  or two (k = 3) or no context at all.
- **Limit**: a window the model never saw in training; a loss under it proves little, a gain is informative.
- **Confirmation, written 2026-12-13 after the first seed was read** (RESULTS: the prediction on the upper layers failed; the largest
  effect, not predicted, was in layers 9 to 16 with three frames each side). The same setting, `@a3-9-16`, on the two other seeds of the
  dictionary-label recognizer and on the three seeds of the contradictions. **Predictions**: for each of the four new dictionary-label
  and contradiction runs not yet read, the limit's gain beyond the base's is above zero with its interval on both corpora; on
  L2-ARCTIC the limited dictionary-label recognizers are within 0.01 of the free base. If the two new dictionary-label seeds do not both
  show it, the first seed's result is withdrawn as a chance finding.

### 4.44 Where the error is visible inside the encoder: learners heard wrong against learners heard right (written 2026-12-13, before its numbers)

§4.40's prediction 2 failed: the distance between groups of speakers does not follow where learners err, and fine-tuning shrinks it
at right sounds as at wrong ones. The groups that matter for detection are, at one sound, the learners the phonetician heard say it
otherwise against those heard to say it as the dictionary does. Same frames as §4.40 (`latent_frames.py`); the transcriptions serve
to form the groups, nothing is trained.

- **Sounds**: the reliable units of the Archive's paragraph where at least 20 of the 1 015 learners (43 French, 972 others) were heard
  wrong and at least 20 right.
- **Two measures, per layer** (`latent_errors.py`). (a) The distance of §4.40 between the centroid of the wrong productions and that of
  the right ones, whitened by their pooled within-group covariance at that sound. Errors are of several kinds at one sound, so one
  centroid understates them. Hence (b), read first: each production's squared distance to the centroid of the right productions (its own
  left out), in units of their spread; the AUC of wrong against right within each sound, weighted by pairs like the paper's AUC. It is
  an oracle (the centroid is made with the transcriptions): it says what the layer holds, it is not a detector. The same score to the
  centroid of the natives (England, United Kingdom, United States together) is given beside it: that one needs no learner's label.
- **Encoders**: those of §4.40. Intervals: 500 resamplings of learners and sounds, shared; differences within a draw.
- **Known answer**: with the wrong and right labels shuffled among the learners of each sound, (a) must be zero and (b) one half.
- **Predictions.** 1. Base: (b) is above one half at every layer and largest in layers 13 to 24. 2. Dictionary labels: (b) is lower
  than the base's at the last layer (interval under zero) and not in layers 0 to 8 (difference within 0.005). 3. Contradictions -
  dictionary labels: above zero at the last layer. 4. The last layer's (b) ranks the base, dictionary labels and contradictions as the
  paper's AUC at the output does.
- **If 2 fails** (the top layer still tells wrong from right as well as the base's), the loss is made after the encoder, in the output
  layer or in the alignment that the score rests on.

### 4.45 The other side of the base: a score that moves away from the dictionary-taught recognizer (written 2026-12-13, before its numbers)

From a debate on issues 10 to 14 (2026-12-13): their one idea that fits this recognizer and the rule of no annotated learner is
contrastive decoding (issue 11), without any audio language model. §4.42 found that detection falls in step with the move from the base
towards a recognizer taught by the dictionary, and that the direction counts (contradictions lose half as much). Every recognizer read
so far lies on that side of the base, the average of the base and the fine-tuned one included (-0.005). The other side has not been read.

- **Closest work** (identifiers and abstracts checked on arXiv). DExperts (Liu et al. 2021, arXiv:2105.03023): a base model combined at
  decoding with an expert and an anti-expert, the base's logits plus a weight times their difference. Contrastive decoding (Li et al.
  2023, arXiv:2210.15097) and its visual form (Leng et al. 2024, arXiv:2311.16922): the output with the evidence less the output
  without it. For CTC, the internal language model is estimated by masking the audio (Das et al. 2023, arXiv:2305.03837) and
  subtracted. Here the « prior » is not estimated by masking: it is the recognizer that fine-tuning on dictionary labels produced.
- **Score** (`contrast_eval.py`, cached scores, no training): s = s_base + a (s_base - s_dictionary), on the paper's score (minus the log
  posterior ratio of each sound), the dictionary-taught recognizer being `k-neutral-cl11` (mean of its three seeds' scores). Second
  form, the expert and the anti-expert: s = s_base + a (s_contradictions - s_dictionary), the pair that differs only by the
  contradictions. a among 0.25, 0.5, 1, 2, chosen on the 18 development learners of L2-ARCTIC; then read on the six held out and on the
  972 learners (not fresh: read many times; nothing here is chosen on them).
- **Prediction**: for each form, the chosen a gains at least +0.005 on development; on the six held out and on the 972 the difference from
  the base is above zero with its interval. Expected: the second form holds, the first only on L2-ARCTIC.
- **If both fail**, the dictionary-taught recognizer's error is not the opposite of a useful direction, and the gain of a second opinion
  (§4.35) does not come from « what the dictionary does not say » seen from the base.
- **Not done here**: the same in the space of the outputs before the score, or with the audio of the sound masked (Das et al.): only if
  this cheap form shows something.

### 4.46 Which layers carry the loss: the fine-tuned recognizer with layers put back to the base's (written 2026-12-13, before its numbers)

The paper says « nor do we know in which layers the loss arises ». §4.40 and §4.44 describe the layers (distances shrink at the top;
wrong and right productions stay as far apart) but describe is not cause. The fine-tuned recognizer started from the base and moved
little, so a recognizer made of some layers of one and the rest of the other is a meaningful object.

- **Closest work** (identifiers and abstracts checked on arXiv). Zhang, Bengio, Singer 2019 (arXiv:1902.01996) put single layers of a
  trained network back to their initial values and read the loss: some layers are « critical », others can be rewound at no cost.
  Model stitching (Lenc and Vedaldi 2015, arXiv:1411.5908; Bansal et al. 2021, arXiv:2106.07682) joins the bottom of one network to the
  top of another through a trained layer; here no layer is trained, the two networks share their origin. Lee et al. 2023
  (arXiv:2210.11466): which block should be tuned depends on the kind of shift. Not found for mispronunciation detection.
- **Intervention** (`logits.py`, a name `<run>@b<first>-<last>[h]`): the run's weights with blocks first to last taken from the base
  (block 0: the feature projection and the positional convolution; blocks 1 to 24: the transformer layers; h: also the final
  normalisation and the output layer). Run: `k-neutral-cl11-s0` (dictionary labels). Settings: h alone (`@b25-25h`), 17-24, 9-16,
  1-8, 0-8, 17-24h, 9-24h, 1-16, and the single layers 21, 22, 23, 24. **Known answer**: `@b0-24h` must give the base's outputs
  exactly.
- **Read**: the paper's AUC on L2-ARCTIC (24 learners) and on the 972 learners, each setting minus the base and minus the
  fine-tuned recognizer; `window_eval.py`'s resamplings.
- **Predictions.** 1. Putting back the output layer and the final normalisation alone (h) recovers less than a third of the loss
  (the paper: the output layer trained alone costs a quarter of it). 2. Putting back layers 17 to 24 with h recovers more than half of
  the loss on both corpora; putting back layers 1 to 8 recovers less than a fifth. 3. No setting beats the base (interval above
  zero) on either corpus.
- **If prediction 2 fails**, the loss is spread over the depth or made low in the encoder, and the « top of the encoder moving with the
  output layer » reading of §4.44 is wrong.
- **What it could give beyond the diagnosis**: a recognizer that keeps the natives' gain of fine-tuning in the layers that do not cost
  detection. Its native PER is read for the settings that recover more than half of the loss, and only then.

### 4.47 The loss of fine-tuning on every sound of the paragraph, the excluded ones included (written 2026-12-13, before its numbers)

A reviewer of the short paper: « Fine-Tuning Hurts » is measured only where the base already works. The Archive's AUCs use the 181 units
of 219 that natives of England produce as the dictionary says; the 38 others include the British vowels the base does not write
(/ɒ/, /əʊ/, /eə/), where fine-tuning on British speech should help.

- **Read** (`all_units_eval.py`, cached scores, no training): the paper's AUC on the 972 learners and on the 43 French for three sets of
  units (the 181 reliable ones, all 219, the 38 excluded alone), for the base, dictionary labels and contradictions (three seeds each) and
  the base averaged with the TIMIT recognizer; 1 000 resamplings of speakers and of the paragraph's words (all of them here).
- **Caveat known beforehand**: on the excluded units a learner's « error » is a transcription that differs from a dictionary reading
  which natives themselves do not follow; the labels are noisier there, which is why the paper leaves them out.
- **Predictions.** 1. On all 219 units, dictionary labels - base is still below zero with its interval on the 972 (the reliable units
  are most of them). 2. On the 38 excluded units alone, dictionary labels - base is above zero: the reviewer's point holds there.
  3. On all 219 units, (base + TIMIT) - base is above zero with its interval.
- **What the paper does with it**: one sentence and the numbers in limit 6, whichever way they fall; the title is not changed by it.

### 4.48 Second paper: what the usual F1 on L2-ARCTIC rewards. Public systems re-scored, and what is already known (written 2026-12-13, before these numbers)

§4.34 measured the rule on our own outputs. A scoping pass of the literature (2026-12-13; identifiers matched on arXiv or Crossref,
quotations from the papers or the public repositories) corrects one line of RESULTS: « no earlier report of either effect » is wrong.

- **Already known, to be cited as such.** Insertions are not scored in the public script (Fu et al. 2021, arXiv:2104.08428, the paper is
  silent, the code skips them; the same lines in MDD-Metric and IF-MDD). Authors say so in passing: Tu et al. (arXiv:2511.20107), F1 69.6
  at a phone error rate of 104 %, « these insertion errors do not significantly affect MDD performance »; Geng et al.
  (arXiv:2604.22133), 71.8 at 47 %, and in their repository one output scored 42.3 with insertions counted and 63.2 without. PEDBench
  (arXiv:2610.20830) counts an inserted phone as a false rejection. Das and Gutierrez-Osuna 2024 (doi:10.1109/TASLP.2024.3434497)
  compare seen and unseen test sentences (0.525 and 0.494 on 60 utterances, not significant). X-MDD's reward (arXiv:2610.23079) holds
  the phone error rate, which penalises padding: it is not an example of inflation and is not presented as one.
- **What the paper can claim**: the size of the effect, measured (padded and degenerate outputs, §4.34's table); a baseline that hears
  no audio; public systems re-scored under one strict rule with their ranks; a set of checks a protocol must pass.
- **Strict rule** (`f1_protocol.py`, already in use; PEDBench's convention): the canonical sequence is aligned with the human one without
  the system, the output with the canonical sequence; a canonical position is accepted if the output holds its phone, rejected otherwise;
  a phone the output adds where the human heard none is a false rejection. Reported with « places only », the phone error rate, and the
  usual F1.
- **Step 1, existing files** (`f1_public.py`): the hypotheses released for the 900 standard test files by the authors of CROTTC-IF.
  **Check before anything is read**: the usual and the insertion-counting figures they publish for that file (63.2 and 42.3) must be
  found again within one point; otherwise our scoring differs from theirs and nothing is concluded. Then: usual, strict, places only
  and phone error rate, each with a 95 % interval over the six test speakers and the sentences; and the same file padded (one random phone
  after each phone with probability 0, 0.25, 0.5, 1) to draw F1 against the insertion rate.
- **Step 2, GPU**: public checkpoints trained on L2-ARCTIC's usual split, run by their authors' code on the 900 files and scored the same way.
- **Predictions.** 1. The check holds. 2. Under the strict rule the released output loses at least 15 points of F1. 3. Padding the
  released output raises its usual F1 (at least +3 at one random phone per phone) and lowers its strict F1. 4. Among the systems scored
  (ours included), the order by usual F1 and the order by strict F1 differ for at least one pair whose usual F1s differ by more than 5.
- **If 2 or 4 fail**, the public systems do not owe their place to long outputs: the paper is then a note on padded outputs and a
  text-only baseline, with the re-scoring as a negative result.
- **Not done without the owner**: writing to authors; publishing anything.

**Amendment, 2026-12-13, 21:50, before any number (a referee's and a second reader's objection: one released output only).** Other
public recognizers are scored under the same rules from outputs already stored for the test files, on the CPU: two recognizers trained
on TIMIT's hand labels by two authors, and any other public recognizer whose outputs are stored; one trained on L2-ARCTIC itself is
shown apart and marked as such. Expectations: (a) for each, one random phone added after each phone raises the usual F1 and lowers the
strict one; (b) the order of the recognizers under the usual rule is not their order under the strict rule for at least one pair.
Whatever comes out is reported; no recognizer is dropped after its numbers are seen.

### 4.49 One training run from the mechanism: fine-tuning with the middle layers kept from their neighbours (written 2026-12-13, before its run)

§4.43, confirmed on three seeds: with layers 9 to 16 limited at inference to three frames each side, the dictionary-label recognizer gets
back on L2-ARCTIC all it had lost; on the 972 learners it does not, and the base loses under the same limit, which neither had seen
in training. §4.46: the middle third of the encoder carries as much of the loss as the top. The run that follows from both: fine-tune
with that limit in place, so that the recognizer cannot learn to lean on the neighbouring sounds there and is read as it was trained.

- **Closest work**: limited or chunked attention is standard in streaming recognition; §4.25 of this project cut the whole input to
  0.5 s in training and reading (loss kept, -0.019 against a base read the same way). Here only eight layers are limited, to about one
  sound, and the lower layers keep the long view they need (§4.43: limiting them costs most). No search beyond that was made for this
  run: it is one hour of GPU and the literature pass of §4.43 found nothing for mispronunciation detection.
- **Run** `k-plain-a3m-cl11-s0`: the recipe of the control `k-plain-cl11-s0` (the same output layer `k-head-cl11-s0` to start from,
  10.9 hours of British natives with dictionary labels, 2 720 steps at 5e-6, no splice), with layers 9 to 16 limited to three frames
  each side in training and in every reading (`finetune.py --attend 3-9-16`, `logits.py` `@a3-9-16`). One seed.
- **Compared with**: `k-plain-cl11-s0` read free, the same read with the limit at inference only, and the base.
- **Predictions.** 1. Native PER on the validation set stays under 9 % (the free control: about 6 %; the base: 19.6 %). 2. On the 972
  learners it is above the free control by at least 0.015 of AUC, interval above zero. 3. On L2-ARCTIC it is within 0.01 of the free
  base. 4. It does not beat the base on the 972 (expected: it stays below).
- **If 2 fails, the idea is dropped**: no other width, no other layers, no second seed.
- **One more run, written 2026-12-13 after the first was read** (RESULTS: prediction 2 held, +0.023 on the 972 learners; level with the
  base on L2-ARCTIC; -0.013 from the base on the 972; native PER 12.6 %). The contradictions and the limit each give back a part of
  the loss by another means (contradictions: -0.005 on the 972, -0.019 on L2-ARCTIC, native PER 6.6 %). `k-synth-a3m-cl11-s0`: the
  recipe of `k-synth-cl11-s0` (half the speech with French-typical contradictions) with the same limit. **Predictions**: on both
  corpora its difference from the base has an interval that holds zero or lies above it (no loss left); its native PER is under 13 %.
  **If it is below the base on either corpus with its interval, the line stops here**: no other setting.

### 4.50 Does the recognizer write a sound it cannot hear? Sounds replaced by silence in native speech (written 2026-12-13, before its numbers)

From a second pass of the literature (2026-12-13; identifiers opened, method sections read by the pass for those marked). PRiSM
(Bharadwaj et al. 2026, arXiv:2601.14046, read) replaces phones of TIMIT by silence and finds that some recognizers go on writing
phones there while a wav2vec 2.0 phone recognizer does not. Zhao and Bell 2025 (ICASSP, « Regarding the Existence of the Internal
Language Model in CTC-Based E2E ASR », read) mask words and find a fine-tuned wav2vec 2.0 CTC model no more sensitive to context than
one trained from scratch: what §4.43 found is to be called local context, not a language model. Choi et al. 2026 (arXiv:2603.12642,
abstract) find that a frame encodes its neighbouring phone and almost nothing two phones away, which agrees with the one-sound window.
None of them compares a recognizer before and after fine-tuning on dictionary labels. Shahin, Epps, Ahmed 2025 (arXiv:2311.07037,
read) is the precedent of the paper's claim on labels: trained on LibriSpeech with dictionary labels a model accepts 63 % of L2-ARCTIC's
errors, trained on TIMIT 39 %, in an unmatched comparison; the short paper must cite it and say what the matched controls add.
Not pursued, with the reason: temperature or margin scoring of the stored outputs (Phan et al. 2025, arXiv:2506.01156), because the
paper's score is already a difference of logits and a temperature does not change its ranks.

- **Probe** (`silence_probe.py`, inference only). The Archive's natives (22 of the United Kingdom, 120 of the United States) read the
  paragraph. For each speaker one sound in six is replaced by digital silence, from the middle of the gap before it to the middle of the gap
  after it (the base's alignment of the untouched recording, the same places for every recognizer). A silenced sound is « written » when,
  inside its span, the recognizer gives the expected phone a posterior above one half in some frame. Read beside it: the same share on
  the untouched recording, at the same sounds.
- **Recognizers**: the base; dictionary labels, contradictions and no splice (`k-neutral`, `k-synth`, `k-plain`, seed 0); the TIMIT
  recognizer and the two controls with its encoder; the run of §4.49 when it exists, read with its limit.
- **Predictions.** 1. The dictionary-label recognizers write more silenced sounds than the base (difference above zero with its interval
  over speakers). 2. The contradictions write fewer than dictionary labels. 3. The TIMIT recognizer writes fewer than each of the two
  controls with its encoder.
- **If 1 fails**, « it guesses the sound from the word » is not what fine-tuning did, at least not in a form a silence can show; the
  window of §4.43 then acts on something else than guessing.

### 4.51 Would Koel Labs' recognizer have been the better start? One run (written 2026-12-13, before its run; the owner's question)

**What is already measured.** KoelLabs xlsr-english-01 is the base model fine-tuned on about 41 h that include human transcriptions of
accented speech (none French). It is the only public recognizer that detects the 43 French learners' errors better than the base
within phone types (+0.039 [+0.014, +0.064]); at a threshold set on British natives it catches fewer errors than the base (-16 points
[-23, -9] at 5 % of natives flagged) and fits England no better (PER 21.3 % against 20.1 %). It was trained on L2-ARCTIC, so nothing
derived from it is reported on L2-ARCTIC, and its makers distribute a dataset derived from the Archive, so development use of the
Archive cannot be excluded: a gain there is an upper bound.

**Why it could help.** §4.41 to §4.50 say that hand labels teach a recognizer to write what is said and dictionary labels teach it to
guess, and that limiting the middle layers to their neighbours in training (§4.49) lets a recognizer be fitted to British speech
without losing what its start could hear. Koel Labs' encoder starts with more hand-labelled learner speech than any model of this
project.

**The run, one.** Koel Labs' encoder under a new output layer over the base's vocabulary: 816 steps at 1e-4 on the output layer alone,
then §4.49's recipe unchanged (2 720 steps at 5e-6, British set cl11, no splice, layers 9 to 16 limited to three frames each side),
read with the same limit (`queue_koel.sh`). Koel Labs' own recognizer is read on the 972 learners for the comparison.

**Measures.** The paper's AUC within phone types on the Archive's 972 learners and on the 43 French (differences within shared
resamplings of speakers and words), the British validation PER, the silence probe of §4.50, and the private diagnostic set (which no
public model can have seen). Nothing on L2-ARCTIC.

**Predictions.**
1. Koel Labs' recognizer is above the base on the 972 learners, interval excluding zero.
2. The run is above §4.49's run (same recipe from the base) on the 972 learners, interval excluding zero.
3. The run keeps what its start hears: run - Koel Labs' recognizer above -0.02 on the 972 learners.
4. British validation PER within 1.5 points of §4.49's 12.6 %.
5. In the silence probe Koel Labs' recognizer keeps fewer silenced sounds than the base (hand labels, as the TIMIT recognizer).

**What each outcome means.** 2 holds: a candidate for the application only. It cannot be the papers' model (the first paper's claim is
detection without training on annotated learner speech, and L2-ARCTIC cannot judge it), and its licence is checked before any use.
2 fails: the start is dropped, no other setting is tried.

### 4.52 Teaching the recognizer to write nothing where nothing is said: deletions among the contradictions (written 2026-12-13, before its run)

**What is known.** A recognizer fine-tuned on dictionary labels goes on writing a sound replaced by silence more often than the base
(§4.50: 0.85 of those it writes when heard, against 0.78). Contradictions, which are substitutions only, lower this a little (0.83).
Limiting the middle layers lowers it most (0.51 to 0.57), removes the loss of detection and flags the most asked errors on SynthAnglish,
but gives up half of the fit to natives (PER 12.9 % against 6.6 %), and on the live takes it separates learners from the native no
better than the base where the free recipes do. Time masking, the usual augmentation, hides a sound and keeps its label, which teaches
the opposite of what is wanted; our recipes train without it.

**Idea.** Keep attention free and teach the rule directly: among the replayed utterances with contradictions, every second changed
sound is not replaced by another sound but removed, its span filled with the quietest stretch of the same recording (cross-faded as the
splices are), and its label deleted. Nothing changes at inference.

**Closest work** (one search, abstracts only): synthetic errors for detection are substitutions of phones or of audio segments (Fu et
al. 2021, arXiv:2104.08428; Zhang et al. 2022, L2-GEN; El Kheir et al. 2023, SpeechBlender); none found removes a sound and its label.
To be checked in full before anything is claimed as new.

**Run, one.** `k-mute-cl11-s0`: the recipe of `k-synth-cl11-s0` with the replay set `mute-cl11` (the utterances and positions of
`synth-cl11`; every second changed sound becomes a removal). One seed.

**Compared with** `k-synth-cl11-s0` (same positions, substitutions only), the base, and §4.49's second run.

**Measures.** The paper's AUC on L2-ARCTIC and on the 972 learners, British validation PER, SynthAnglish, the live takes. The silence
probe is reported but is no longer independent for this run (it was trained on a close condition).

**Predictions.** 1. British validation PER under 8 %. 2. On L2-ARCTIC it is above `k-synth-cl11-s0`, interval excluding zero.
3. On the 972 learners it is not below `k-synth-cl11-s0` (interval holding zero or above). 4. On SynthAnglish it flags more asked
errors than `k-synth-cl11-s0` (0.46), with separate intervals.

**If 2 and 4 both fail, the idea is dropped**: no other share of removals, no other filler, no second seed.

### 4.53 One recognizer for both benches? Two readings and their fusion (written 2026-12-13, before its numbers; inference only)

**What is known.** Two recognizers are each first on one private bench and neither on both: contradictions with the limit on SynthAnglish
(0.67 of asked errors flagged against 0.46), contradictions read free on the live takes (separation 0.643 against 0.612, +0.031
[+0.010, +0.051]). On the public corpora the limited one loses nothing and the free one loses 0.019 on L2-ARCTIC. §4.52 failed to get
both from one training recipe. A fusion is the mean of two recognizers' scores (round 8).

**Readings, no training.** (a) the limited run read free (`k-synth-a3m-cl11-s0` without the limit: the same weights, the lower eight
layers shared); (b) the fusion of its two readings; (c) the fusion of the limited run with the free run `k-synth-cl11-s0` (two sets of
weights). Compared with each of the two alone and with the base.

**Measures.** AUC on L2-ARCTIC and on the 972 learners, SynthAnglish, the live takes as they were before the takes of 2026-12-13
evening (the new takes are read once, afterwards, with the choice already made).

**Predictions.** 1. Read free, the limited run is worse than read limited on L2-ARCTIC (it never learned to weigh far frames in its
middle layers). 2. Fusion (c) is not below the limited run on L2-ARCTIC and on the 972 (intervals holding zero or above). 3. Fusion
(c) flags more asked errors on SynthAnglish than the free run alone (0.46) and separates the live takes better than the limited run
alone (0.612), both with intervals excluding zero.

**Control added on 2026-12-14 after the fusions were read, before its own number**: is the gain of fusion (c) that of any two
fine-tuned recognizers? The fusion of two free runs that differ by their seed (`k-synth-cl11-s0`, `-s1`), same measure on the two
public corpora. Expectation: it gains less over one free run than fusion (c) does, and stays below (c) on both corpora, intervals
excluding zero.

**Confirmation, written 2026-12-14 after the fusions and the control were read, before its run.** The pair is above the base with
intervals whose lower ends are at +0.002, and its limited half is one run. One confirmation, as for §4.43: a second limited run with
another seed (`k-synth-a3m-cl11-s1`, the recipe of `-s0` from the output layer of seed 1), paired with the free run of the same seed
(`k-synth-cl11-s1`). Predictions: the pair of seed 1 is above the base on both corpora in its point estimate, and above its own two
halves with intervals excluding zero. If it is below the base on either corpus, the claim « above the base » is withdrawn and the
pair is reported as level with it. No third seed.

**A second control, written 2026-12-14 before its numbers (a weakness found while the third paper was drafted).** The limited runs fit
British natives no better than the run whose output layer alone was trained (`k-head-cl11-s0`: validation PER 12.7 %, against 12.6 %
and 12.9 %), and that run also loses little detection (§4.46). So: is a limited run anything more than a recognizer whose encoder was
left alone? `k-head-cl11-s0` is read on the same four measures, alone and averaged with the free run. If it is level with the limited
run on SynthAnglish and its pair with the free run is level with the pair of §4.53 on both public corpora (intervals holding zero),
then the limit adds nothing to leaving the encoder alone, and the papers say so: the result becomes « a recognizer whose encoder is
not fine-tuned, paired with one whose encoder is », and the attention limit is reported as one way among others to get the first.
If the limited run is above it on SynthAnglish or its pair above on a public corpus, with intervals excluding zero, the limit is kept
as what matters. No other control of this kind.

**What each outcome means.** 2 and 3 hold: the pair is the candidate for the application, at the cost of two recognizers; if (b) does
as well, at the cost of one and two thirds. 3 fails: no fusion is kept, and the choice between the two recognizers is left to the new
takes and to the owner's judgements on them. No other weighting than the mean is tried.

### 4.54 Does the limit work from another encoder? One run (written 2026-12-14, before its run)

**Why.** Every result on the attention limit rests on one starting recognizer, and its setting (layers 9 to 16, three frames each
side) was chosen after sixteen settings were looked at on it (§4.43). Round L fine-tuned another encoder, an English one trained for
speech recognition (wav2vec 2.0 large « robust », fine-tuned on LibriSpeech, under a new output layer over the base's vocabulary), and
it lost detection as the others did (`l-asr-s0`: -0.046 on L2-ARCTIC against the base, three seeds between -0.046 and -0.021).

**The run, one.** `l-asr-a3m-s0`: the recipe of `l-asr-s0` (from `l-asr-head-s0`, 2 720 steps at 3e-5, replay `wide25-cl11`) with
the same limit, unchanged, in training and reading. No setting is looked for on this encoder.

**Compared with** `l-asr-s0` read free (same seed), the output-layer-only run `l-asr-head-s0` of this encoder, and the pair
(limited + free), on L2-ARCTIC and the 972 learners, differences within shared resamplings.

**Predictions.** 1. The limited run is above the free run on L2-ARCTIC, interval excluding zero. 2. It is not below the free run on
the 972 learners. 3. The pair is above each of its halves on both corpora, intervals excluding zero. 4. Its British validation PER is
higher than the free run's.

**What each outcome means.** 1 holds: the limit is not a property of one recognizer, with a setting it was not tuned for. 1 fails: the
papers say the effect is established for one starting recognizer only. Either way no other layer, width or seed is tried here.

### 4.55 How much does the app's 4-bit copy lose, and can a smarter quantization keep more? (written 2026-12-14, before its runs)

**Why.** The application runs `k-synth-cl11-s0` in the browser as `app/model_q4.onnx` (`export_app.py`: MatMulNBits, 4 bits,
symmetric, blocks of 32, round to nearest; 241 MB against 1.26 GB). Its cost was read once, on the CPU, on the Archive's French
learners and L2-ARCTIC (Round K: -0.002 [-0.016, +0.012] and +0.004 [+0.001, +0.007]), never on the 972 learners, SynthAnglish or
native PER, and never as distance between posteriors. The bench's thresholds and the papers' numbers are computed in full precision:
the closer the app's posteriors are to fp32, the more those numbers describe the app. §7 announced mixed precision; this is it.

**Constraint on the variants.** Each file must run in onnxruntime-web on WebGPU (the app loads `onnxruntime-web/webgpu` 1.31.1 and
falls back to WebAssembly if the session fails). Read in its WebGPU kernel (`contrib_ops/webgpu/quantization/matmul_nbits.cc`,
tag v1.31.1): MatMulNBits with 4 or 8 bits, zero points of type uint8 only. HQQ as ONNX Runtime 1.22 implements it
(`HQQWeightOnlyQuantConfig`) writes zero points in float: rejected by that kernel, so not tried. MatMulInteger and
DynamicQuantizeLinear are not used. GPTQ in ONNX Runtime needs Intel Neural Compressor and calibration: not tried.

**The three files** (under `asr/runs/k-synth-cl11-s0/app/`, made by `quant_variants.py` from the run's fp32 `model.onnx`):
- (0) `model_q4.onnx`, the current file, unchanged.
- (1) `model_q4_mse.onnx`: 4 bits, blocks of 32, asymmetric with uint8 zero points; each block's range chosen by the data-free
  search of GPTQ's reference quantizer (`find_params` with `mse=True`: the range [min(w, 0), max(w, 0)] shrunk by p = 1, 0.99, ...,
  0.21, kept where the sum of |w - ŵ|^2.4 is least; Frantar et al. 2023). It is the closest a WebGPU-legal file comes to HQQ's aim
  (a per-block scale and zero fitted to the weights' error, without data) under integer zero points.
- (2) `model_q4_mix8.onnx`: file (0) with its most sensitive matrices in 8 bits (MatMulNBits bits=8, symmetric, blocks of 32).
  Sensitivity, measured before any test is read: for each of the 146 quantized matrices, the relative error of its output,
  ‖X(W − Ŵ)ᵀ‖ / ‖XWᵀ + b‖, with Ŵ the weights of file (0) and X the matrix's full-precision inputs on eight utterances of
  OpenSLR 83's « head » split (British natives, the first utterance of the first eight speakers in sorted order; never in
  fine-tuning nor in any test). Matrices are taken in decreasing order of error until 8 bits add 24 MB (a tenth of the file).
  The list is written to `app/sensitivity.json`. No other budget is tried.

**Reading.** Each file through `onnx_logits.py` on the GPU (CUDA provider, one process): L2-ARCTIC, the Archive (French learners
and the 972 others), OpenSLR 83 (for PER) and SynthAnglish. The current file is read again on the GPU under a new name, so that
the three share a provider; its earlier CPU outputs (`app-synth`) serve as a check of the provider. Full precision is the PyTorch
reading of `k-synth-cl11-s0` already used everywhere; the fp32 ONNX file differs from it by at most 0.010 in logits on one
Archive recording (afrikaans1, 1 038 frames; the 4-bit file: 5.1), so PyTorch stands for fp32.

**Measures, each against fp32.** (a) AUC on L2-ARCTIC and on the 972 learners, the paper's score, differences within the shared
resamplings of `other_encoder_eval.py` (speakers and prompts; speakers and words; 1 000 draws). (b) Agreement on the 972 learners'
recordings: mean per-frame KL(fp32 ‖ variant) of the posteriors and share of frames whose most probable token is the same; 95 %
over 1 000 resamplings of speakers. (c) British validation PER (greedy, the 724 « asr-val » utterances, speaker-level bootstrap).
(d) SynthAnglish: asked errors flagged at 5 % of the British voices' error-free phones. (e) File size and SHA-256.

**Predictions.** 1. The current file is level with fp32 on both corpora: differences within ±0.010, intervals within ±0.015.
2. Each smarter file is closer to fp32 than the current one: mean KL at most three quarters of the current file's, the upper end
of the interval of the ratio below 1, and more frames agreeing. 3. Neither smarter file differs from the current one by more than
0.005 in AUC on either corpus, intervals holding zero: the current loss is already below what these corpora resolve. 4. The three
files flag SynthAnglish's asked errors within 0.03 of fp32. 5. The current file's PER is within 0.5 points of fp32's, the smarter
ones no farther.

**What each outcome means, and the choice for the app (fixed now).** Candidates are the files at most 270 MB whose AUC difference to
fp32 holds zero or lies above it on both corpora. Among them the app takes the one with the least KL, provided its KL is at most three
quarters of the current file's; otherwise the current file stays. 1 fails: the shipped file loses detection, the app should move
to the best candidate even if 2 fails, and if none is a candidate the cost is written in the papers as a limit of the application.
2 holds and 3 holds: the smarter file is a closer copy at no measurable gain in ranking; it is shipped by the rule above for its
posteriors, which the thresholds read. No other bit width, block size, budget or method is tried after these numbers.

### 4.56 Is the limit's advantage on the synthetic bench a clean-audio effect? Reading only (written 2026-12-14, before its runs)

**Why.** The two benches disagree. On SynthAnglish (synthetic voices, clean audio), the attention-limited run
`k-synth-a3m-cl11-s0`, read with the limit, flags far more asked errors than the free run `k-synth-cl11-s0` (0.67 against 0.46 at
5 % of the British voices' error-free sounds); on real microphone recordings of learners it does worse. The limited run listens to
±3 frames in layers 9 to 16 and has twice the free run's native PER: a recognizer that relies on a short window may gain most where
the audio is clean and lose that gain once the signal is degraded as a microphone degrades it.

**What is read.** No training. Three recognizers: the untouched base (`base`), the free run `k-synth-cl11-s0`, and the limited run
read with the limit as in training (`k-synth-a3m-cl11-s0@a3-9-16`). Three degraded copies of every SynthAnglish take, made once when
the bench was built and not changed here: phone band (300–3 400 Hz, μ-law at 8 kHz, back to 16 kHz), room (a few short reflections),
babble (six other error-free takes by other voices, 10 dB below the voice). Same takes, same annotations, same measure as on the
clean bench: asked errors flagged at the threshold that flags 5 % of the sounds of the British voices' error-free takes, the
threshold set again within each condition. Limited − free with a 95 % interval from a paired bootstrap (voices, then changes within a
voice; the same draws for both recognizers; 2 000 draws).

**Predictions.** 1. On the clean bench, limited − free is +0.21 (known). 2. Under each degradation the limited run's advantage over the
free run shrinks to at most half (≤ +0.10) in at least two of the three conditions. 3. The base stays below both runs in every
condition.

**What each outcome means.** 2 holds: the papers say the limit's advantage on synthetic audio is a clean-audio effect and need not
carry to microphone recordings. 2 fails: the disagreement with live takes has another cause (for instance the live takes' native PER).
No other degradation, level or recognizer is read after these numbers.

### 4.57 Same audio, other labels: TIMIT with dictionary labels against TIMIT with its hand labels (written 2026-12-14, before its runs)

**Why.** Paper 1 claims that the TIMIT recognizer is a useful partner because of its hand labels. Its two controls (§4.41 and the
British one) change the labels but also the corpus and the speakers; the weight curve (« labels matter beyond strength ») narrows
the gap but does not close it. The one control that changes the labels alone was blocked for want of TIMIT's audio. TIMIT (LDC93S1;
6 300 utterances, 630 speakers, the hand labels `.PHN` included) is available since 2026-12-14. It stays under `data/` and is never
redistributed.

**Runs.** Two, one per recipe, everything equal but the labels:
- `x-xlsr-timitdict-s0`: TIMIT TRAIN without the two SA sentences (3 696 utterances, 462 speakers, about 3.1 hours), labels from
  eSpeak NG en-us's reading of each prompt, spelled in the base's vocabulary, aligned by no recognizer (as `us_labels.py`).
- `x-xlsr-timithand-s0`: the same utterances, labels from TIMIT's `.PHN` files: the 61 TIMIT symbols written in the base's IPA
  vocabulary by a fixed table written before any run (closures merged with their release, pauses and silences dropped; flap,
  glottal stop and reduced vowels kept wherever the vocabulary has them).
- Both: `finetune.py --encoder facebook/wav2vec2-xls-r-300m`, the recipe of the two earlier controls (learning rate 3e-5, 10 000
  steps of 100 s, fp32, seed 0); validation on 0.5 hour of TIMIT TEST outside its core test set (other speakers). Read like the
  other TIMIT recognizers (vocabulary = symbols heard at least 20 times in its labels; `saa_common.spell`), on L2-ARCTIC (24
  learners) and the 972 learners, alone and averaged with the base, under the paper's score, the score without the blank and the mean
  of ranks.

**Predictions** (the public TIMIT recognizer averaged with the base gains +0.026 [+0.011, +0.034] on the 972 learners).
1. The hand-label run reproduces the public recognizer's role: averaged with the base, at least +0.013 on the 972 learners (half the
   public gain), its interval above zero.
2. The dictionary-label run averaged with the base gains less than half the hand-label run's gain on the 972 learners.
3. (base + hand) − (base + dictionary) is above zero on the 972 learners with its interval, and its point estimate is positive on
   L2-ARCTIC.
4. Where the 972 learners err, the dictionary-label run writes the dictionary phone more often than the hand-label run.

**What each outcome means.** 1 to 3 hold: paper 1 states that, same audio, same encoder, same recipe, hand labels make the partner
useful, and dictionary labels do not. 1 holds and 3 fails: the claim about labels is withdrawn; TIMIT's audio or speakers, not its
labels, carry the gain. 1 fails: our recipe does not reproduce the public recognizer, and the pair says nothing about it; reported as
such. No other seed, split, mapping or recipe is run after these numbers.

### 4.58 Hand-labelled speech in the app's recipe: the production run with TIMIT replayed (written 2026-12-14, before its run and before §4.57's numbers)

**Why.** If hand labels are what makes a recognizer write what was said (§4.57), the app's recognizer should gain from hearing some
hand-labelled speech during its own fine-tuning, as Metzger et al. 2026a found for transcription. The GPU is free while §4.57 is
read; this run is written before §4.57's result so that its prediction does not lean on it.

**Run.** One: `k-synthtimit-cl11-s0`, the recipe of the app's `k-synth-cl11-s0` unchanged (it starts from the same output-layer
stage `k-head-cl11-s0`, then the whole network 2 720 steps at 5e-6, fp32, 100 s per batch, no augmentation, seed 0, the same
contradictory-splice replay `synth-cl11` at 0.5), plus TIMIT TRAIN with its hand labels (§4.57's set `timithand`) drawn for a quarter
of each epoch's audio, on top of the British and contradictory audio, whose proportions stay as they were. A second replay set needs a
small option in `finetune.py`; the run without it must give the same batches as before (checked by the code's author). The checkpoint
is still chosen on the British natives' validation PER.

**Read.** Alone, against `k-synth-cl11-s0` and the base: L2-ARCTIC (24 learners), the 972 learners (paper score, paired bootstrap),
SynthAnglish (asked errors flagged at 5 % of the British voices' error-free sounds), the British natives' validation PER, and the
share of learners' errors where it writes the dictionary phone.

**Predictions.** 1. On the 972 learners it beats `k-synth-cl11-s0` by at least +0.01, interval above zero; on L2-ARCTIC the point
estimate is positive. 2. It writes the dictionary phone on fewer learners' errors than `k-synth-cl11-s0`. 3. The British natives'
validation PER is at most 1 point (absolute) worse. 4. On SynthAnglish it flags at least as many asked errors as `k-synth-cl11-s0`,
within 0.02.

**What each outcome means.** 1 and 3 hold: a candidate for the app, to be heard on the bench site by the owner before any change in
the application. 1 fails: hand-labelled American speech does not carry into a British recognizer at this share; no other share is run.

### 4.59 A second seed for the label-only control (written 2026-12-14, after §4.57's numbers; a deviation from its last line)

**Why.** §4.57 said no other seed would be run. An adversarial review of paper 1 then pointed out that its intervals resample
learners and words, not training runs, so one run per labelling cannot show that the difference is not a lucky seed. This is the one
deviation: the same two recipes with seed 1 (`x-xlsr-timitdict-s1`, `x-xlsr-timithand-s1`), nothing else changed, read exactly as
§4.57 (same script, now on the GPU). Both outcomes are reported in the paper whatever they are.

**Predictions.** 1. With seed 1, (base + hand) − (base + dictionary) is again above zero on the 972 learners with its interval, and
positive on L2-ARCTIC. 2. The dictionary-label run again writes the dictionary phone more often than the hand-label run where the 972
err. **If 1 fails**, the paper says the difference was not reproduced with a second seed and withdraws the sentence that the labels
decide whether the partner helps.

### 4.60 One recognizer from the pair: the pair distilled (written 2026-12-14, before its run and before any of its numbers)

**Why.** The pair of §4.53 (the limited run `k-synth-a3m-cl11-s0`, read with its limit, averaged score by score with the free run
`k-synth-cl11-s0`, the app's recognizer; confirmed with seed 1) is above `k-synth-cl11-s0` alone by +0.033 [+0.026, +0.042] on
L2-ARCTIC and +0.017 [+0.008, +0.027] on the 972 learners (`two-readings.json`), and above the base by +0.014 [+0.002, +0.030] and +0.012 [+0.002, +0.022]. The app can
ship one recognizer (4-bit ONNX, about 241 MB, in the browser); two would double what it downloads and computes. Can one
recognizer, trained to copy the pair, carry its gain into the app?

**Is the pair one distribution? Checked before this protocol** (`distill_identity.py` → `saa/distill-identity.json`, GPU, the
first 100 of the 972 learners in sorted order, 18 100 reliable units; no AUC computed). If a score were a log ratio of posteriors
read on frames both recognizers share, the mean of two scores would be the score of their log-linear pool (the normalised
geometric mean of the two posteriors), the normaliser cancelling in a ratio. The two runs share the vocabulary (392 outputs, 264
once merged by broad phone) and the frame count of every recording. But the paper's score (and the score without blank) aligns
each recognizer on its own posteriors and takes the best competitor in each apart, and the mean of two maxima is not the maximum of
the mean. Measured (the pair's scores have a standard deviation of 3.30):
- the pool scored as one recognizer differs from the pair by 0.46 on average, by more than 0.1 at 45 % of the units, by up to
  17.3 at one; correlation 0.958 (without blank: 0.21 on average, r = 0.986);
- both causes count: the two recognizers scored on the pool's alignment and averaged differ from the pair by 0.42 on average
  (r = 0.953);
- pooling before or after merging by broad phone changes nothing that matters (0.459 against 0.457);
- the arithmetic mean of the posteriors, the fusion Kurata & Audhkhasi (2019) distil from, is farther (0.70, r = 0.931);
- the two runs' spikes coincide: 84 % of the free run's non-blank frames are non-blank in the limited run (75 % the same symbol),
  near what Kurata & Audhkhasi report for CTC models guided to one timing (87-89 %) and far above their unguided pairs (67 %);
  both runs were fine-tuned from the same output-layer stage `k-head-cl11-s0`;
- the score computed on the GPU (`gpu_score.py`) equals the CPU's to 4e-15 for both runs.

**So the identity does not hold exactly.** The pair is not one distribution; the geometric pool is the nearest one measured, and it
is the target a single recognizer can be trained to match. Whether it keeps the pair's gain is read before any training.

**This has been tried once and failed: round 9** (§4.9, `fuse_posteriors.py`; paper 1's « averaging two recognizers frame by frame
beats the base: not held », Archive −0.006 [−0.040, +0.037] in its long version's table). There the pair was KoelLabs' recognizer
and the base read by broad phone; KoelLabs' outputs were mapped onto the base's vocabulary (its tokens summed per broad symbol, a floor of 1e-6 for symbols it lacks), the two
log posteriors averaged frame by frame with equal weights (the same log-linear pool as here, pre-registered), then scored with one
alignment: 0.778 on the Archive's French learners against 0.787 for the base and 0.816 for the mean of the two scores; an
arithmetic mean added afterwards did worse (0.759). Round 10, its distillation, was conditional and not run. The reading then: the
two recognizers' spikes fall on different frames, so any frame-wise average blurs both. **What differs here:** (i) the two runs
share one vocabulary and one output layer's lineage, so nothing is mapped and no floor is needed; (ii) both were fine-tuned from
the same stage `k-head-cl11-s0`, on the same audio and labels, with the same recipe, which is what Kurata & Audhkhasi (2019) show
aligns CTC spikes; (iii) measured on the same 100 learners' recordings, 84 % of the free run's spikes are spikes of the limited run
(80 % the other way), against 58 % of the base's spikes that are spikes of KoelLabs' (64 % the other way) for round 9's pair
(`distill-identity.json`). Round 9's failure is what the gate below reads: if the pool, scored with one alignment, does not keep a
gain over the app's run, no student is trained, for the reason round 10 was not.

**Step 1, no training: the pool read as one recognizer.** The pool of the two runs' outputs (log_softmax of the mean of their log
posteriors over the full vocabulary, then merged by broad phone and scored as any recognizer, `gpu_score.py`) on L2-ARCTIC and the
972 learners, against the pair, `k-synth-cl11-s0` and the base (`paper/distill_eval.py --gate`). The app's run's outputs on
L2-ARCTIC were deleted after scoring in round K; `logits.py` writes them again first, and the limited run's outputs on the 724
« asr-val » utterances, for the pool's PER. The script also checks its anchors before anything else is read: the GPU scores of the
base, the app's run and the limited run against the CPU's caches, and the pair's AUC against `two-readings.json` (0.801, 0.797).
**Gate:** the student is trained only if the pool is above `k-synth-cl11-s0` on both corpora, intervals excluding zero, by at least
the gain prediction 2 asks of the student (+0.017 on L2-ARCTIC, +0.009 on the 972, point estimates): a target below that would
make prediction 2 ask the student to beat its own teacher. If not, no student is trained: the pair's gain lives in reading each
recognizer at its own spikes, as in round 9, and the app keeps its recognizer. Read at the same time, for prediction 5: the
greedy PER of the pool (its most probable symbol at each frame), of the app's run and of the limited run on the 724 utterances.

**Step 2, one run:** `k-distill-cl11-s0` (`finetune.py --distill k-synth-a3m-cl11-s0@a3-9-16,k-synth-cl11-s0`).
- **Start:** `k-head-cl11-s0`, the stage both teachers started from (the base's encoder under an output layer fitted to the British
  natives). From there the student differs from the app's run by its targets alone: same start, audio, batches, steps, learning rate
  and seed. Started from `k-synth-cl11-s0` it would begin on one of its two teachers; started from the bare base it would need an
  output-layer stage, which the house recipe already is.
- **Audio (gradients come from these alone):** the app's recipe's, the British natives `cl11` (10.87 h: OpenSLR 83's southern
  English and VCTK training speakers, free of every test text, `clean_sets.py`) and the contradictory splices `synth-cl11` made from
  the same utterances (10.86 h per epoch, the replay at 0.5). Licence-clean and learner-free; no test corpus (L2-ARCTIC, the Speech
  Accent Archive, SynthAnglish, OpenSLR 83's validation and head speakers) and no TIMIT. The validation natives (`cl11` val:
  other speakers, sentences no training set holds) choose the checkpoint, as in every run, and the student's KL to the pool on
  them is logged at every validation; on the training batches, KL(pool ‖ each teacher) is logged too, which says how far the
  target lies from the app's own run on this audio (near zero: the student is close to a rerun of the app's recipe).
- **Targets:** at every frame the pool of the two teachers' posteriors, computed on the GPU on the same batch (the limited teacher
  with its limit, both in evaluation mode, fp32 weights with TF32 matrix products as in training, under the batch's padding
  mask), temperature 1. **Loss:** KL(pool ‖ student) over
  the 392 outputs, mean over the batch's real frames. No CTC term: the labels are the dictionary's, whose pull is what costs
  detection here, and both teachers already fit them. Hinton et al. (2015) found a lower-weighted hard-target term and a
  temperature of 2 best for their acoustic model's frame accuracy; here the score reads ratios of the posteriors at temperature 1,
  which is what the student must reproduce, and Kurata & Audhkhasi (2019) distil CTC models by frame-wise KL to fused posteriors
  alone. As in Hinton et al., the transfer set is the teachers' own training audio; the teachers are more confident there than on
  learners' speech (a threat, read through prediction 6).
- **Settings, the house recipe:** fp32, 100 s per batch, no augmentation, 2 720 steps at 5e-6 (10 % warm-up, linear decay), seed
  0, the checkpoint chosen at the end of each epoch on the British natives' validation PER, as for every run compared here (PER
  favours the free teacher; the validation KL to the pool of every epoch is reported beside, and RESULTS says so if the chosen
  epoch is not the one closest to the pool).
- **The option is checked before the run** (`distill_check.py`, every step of the command, models replaced by stand-ins): without
  `--distill`, finetune.py gives the same batches and random states as before the change; with it, the student sees the batches and
  random states of `k-synth-cl11-s0`'s command.

**Step 3, read** (`paper/distill_eval.py`, GPU): second_opinion.py's tests and 2 000 draws (speakers and words or prompts, the same
draws for every recognizer), the paper's score, every AUC on the GPU; the score without blank reported beside, not predicted. The
4-bit copy made by `export_app.py` (the app's format) and read on CUDA by `onnx_logits.py`, against the app's own 4-bit file
`model_q4.onnx` read the same way (§4.55's `app-synth-q4`). SynthAnglish with its bench's definitions (asked errors flagged at 5 % of
the British voices' error-free sounds; paired differences over voices, then changes), computed on the GPU by
`paper/distill_synth.py`, which first reproduces the bench's earlier reports for the recognizers they share. British PER: best_val_per (the 291 validation
natives, §4.58's measure, reported) and greedy PER on the 724 « asr-val » utterances (§4.55's measure: prediction 5 and the
4-bit cost). L2-ARCTIC's held-out learners on new sentences (second_opinion.py's « held out, new sentences ») are reported beside,
not predicted.

**What these corpora have already seen.** L2-ARCTIC and the 972 learners chose the limit's setting (§4.43, sixteen settings) and
the pair (§4.53), and the first 100 of the 972 (their scores, not their labels) were read for the identity check above; the gate is
read on them again. A gain of the student measured there carries that selection: the papers say so. The one set no choice saw, the
owner's takes of 2026-12-13 evening, are his own recordings; they are read by him on the bench site (the rule below), not here.

**Predictions** (known: pair − `k-synth-cl11-s0` +0.033 on L2-ARCTIC, +0.017 on the 972; pair − base +0.014 and +0.012).
1. The pool passes the gate, and is within 0.010 of the pair (pool − pair at least −0.010 in point estimate) on both corpora.
2. The student is above `k-synth-cl11-s0` on both corpora, intervals excluding zero, by at least about half of the pair's gain over
   it on each: at least +0.017 on L2-ARCTIC and +0.009 on the 972 (point estimates). With 3 below, student − base is then about
   zero or above, which is not predicted separately.
3. Student − pair is at least −0.010 on both corpora (point estimates).
4. On SynthAnglish the student flags at least 0.05 more asked errors than `k-synth-cl11-s0` (0.45 in §4.55 and §4.58), the
   paired interval above zero.
5. The student's greedy PER on the 724 « asr-val » utterances is at most 1 point above the pool's (read at the gate) and below the
   limited run's.
6. On the 972 learners' recordings the student is closer to the pool than either teacher: KL(pool ‖ student) per frame minus the
   smaller of KL(pool ‖ teacher), interval below zero.
7. Its 4-bit copy is within ±0.010 of it on both corpora (intervals within ±0.015), within 0.5 point of its PER on the 724
   utterances and within 0.03 of it on SynthAnglish. Expected from §4.55: a check that the student survives the app's quantization
   as the app's run did, not a finding.

**The app's rule, fixed now.** Like with like: the student's 4-bit file made by `export_app.py` against the app's file made the same
way, `model_q4.onnx`, which is what the app holds today (§4.55 chose the mixed-precision file, pending a browser check not yet
made). `k-distill-cl11-s0` replaces `k-synth-cl11-s0` if its file, against the app's: (a) is above it on both corpora, intervals
excluding zero; (b) flags on SynthAnglish at least as many asked errors less 0.02 (point estimate of the paired difference); (c)
flags SynthAnglish's normal British variants (elisions, glottal stops, weak forms) at most 0.10 more often (the app's run 0.39, the
limited run 0.57: what a learner who speaks well would be wrongly told); (d) has a greedy PER on the 724 « asr-val » utterances at
most 2.5 points above its; (e) weighs at most 270 MB (a check: same architecture, same quantizer). Then, as for any change of the
app's recognizer, its thresholds are set the way the app's were, the owner hears it on the bench site, his own takes included, and
the file is opened in the browser on WebGPU and WebAssembly before anything changes in the application; the owner's judgement there can
still keep the app as it is. If any of (a)-(e) fails, the app keeps `k-synth-cl11-s0`. Which 4-bit file of a shipped student
(round to nearest, or §4.55's mixed precision) follows §4.55's rule and is not read here.

**What each outcome means.** The gate fails: the pair's gain needs each recognizer read at its own spikes, one network cannot copy
it frame by frame, and the papers say so. 2 holds: one recognizer carries the pair's gain over the app's run at one recognizer's
cost; with 3, nearly all of it. 2 fails and 6 fails: the student did not learn its target on learners' speech, having heard natives
and splices only; 2 fails and 6 holds: what the student still misses of the pool carries the gain. 5 fails: the copy pays in native
PER beyond its target, as the limited run did. No second seed, start, temperature, weight, transfer set or teacher is tried.
Corrected before any of its numbers, after an adversarial reading of this text and its code: the gate asks the pool for the gain
prediction 2 asks of the student (it asked only for an interval above zero); prediction 2's thresholds are fixed constants in the
code as in the text; the anchors (the limited run's scores, the pair's AUC) are checked; a prediction implied by two others
(student − base) is dropped; the PER prediction is tied to the pool's PER, read at the gate, instead of a bare 9 %; the app's rule
gains the normal British variants flagged, names the file it compares with, and says what the corpora have already chosen; the
KL from the pool to each teacher on the training batches is logged.
No other recipe is run after these numbers.

### 4.61 Paper 1's two claims on SynthAnglish: secondary, diagnostic evidence (written 2026-12-14, before its numbers; reading only)

**Why.** Paper 1 makes two claims on learners: fine-tuning on dictionary labels makes the recognizer write the dictionary phone
where a learner errs (its figure on written phones), and a partner trained on hand labels, averaged with the untouched base, detects
errors better than the base alone. Paper 1 does not use SynthAnglish; paper 3 does, as secondary evidence. On SynthAnglish each
sentence is read by the same voice with and without an error we asked for, so voice, sentence and context are fixed and only the
sound changes. The errors were asked of the voices and no human checked that each was realised: the set is diagnostic, and no
conclusion about learners rests on it. No training.

**Recognizers read** (from paper 1's own tables, kept small):
- written phones: the base; the dictionary-label fine-tuning of Table 2 (`k-neutral-cl11-s0`, `-s1`, `-s2`, one arm of three
  seeds); the label-only control (`x-xlsr-timitdict-s0`, `-s1` against `x-xlsr-timithand-s0`, `-s1`); the public TIMIT recognizer
  (`timit-xlsr`) reported beside, without prediction.
- second opinion: the base alone against base + `timit-xlsr`, base + `k-neutral-cl11` (the arm of three seeds), base +
  `x-xlsr-timithand-s0/s1` and base + `x-xlsr-timitdict-s0/s1`. Not read: the head (its outputs on this set were never written),
  the two earlier controls, the contradiction runs, the other public recognizers.
- Outputs on the set: those on disk are reused; the four TIMIT-audio runs have none and are read once on the GPU by the bench's
  reader (fp32, one take at a time, as `logits.py`).

**Measures** (`paper/synth_eval.py`, GPU through the bench runner, which takes the GPU lock; the bench's local file prefix is an
argument):
- Places: every asked change of one sound into another or into nothing in the takes with an error that have their error-free twin
  (the bench's rows), kept where every recognizer read gives the changed unit a score in both takes. The set writes the DRESS
  vowel « e » in some readings; it is read as « ɛ », paper 1's symbol and the only one the American vocabularies have.
- Written dictionary phone (as paper 1's figure): the recognizer's greedy output (most likely symbol per frame, repeats and blanks
  removed), in broad segments, aligned with the take's expected reading by Levenshtein (`gpu_bootstrap.align_many`, the same tables
  as `saa_common.align`); the change counts as written as in the dictionary if every segment of its expected unit is aligned to the
  same segment. The share written as asked (each segment of the asked phone aligned to the same segment, or for a dropped sound
  nothing aligned) is reported beside, not predicted; so is the share on consonant changes alone.
- Flagged: paper 1's score (Equation 1: summed by broad phone, blank among the competitors; `gpu_score.py`); a pair is the mean of
  the two unit scores, each recognizer on its own alignment. The threshold is the 95th percentile of the unit scores of the British
  voices' error-free takes, set for each recognizer or pair; a change is flagged when its score in the take with the error is
  above it (the bench's measure, under paper 1's score).
- Intervals: 95 %, 2 000 paired bootstrap draws on the GPU, voices then changes within a voice (as `synth_degraded.py`), the same
  draws for every recognizer; for the arm of three seeds each draw also picks three seeds with replacement (as paper 1).

**Known before writing.** Paper 3 reports on this set, under the bench's own score (not summed by broad phone), that the base flags
0.19 of the asked errors and `k-neutral-cl11-s0` 0.40, mostly because an output layer fitted to British voices moves where the
threshold falls. Earlier bench files hold base + `timit-xlsr` under that score; they were not opened before this protocol. Paper 1's
learner values: dictionary phone written at the 972 learners' errors, base 47.7 %, dictionary labels 63.0 % (+15.3 points), TIMIT
pair 66.8 % against 42.7 % (seed 0, +24.1) and 66.9 % against 48.0 % (seed 1, +18.9); errors caught at 5 % of correct sounds
flagged, base 34.0 %, base + TIMIT 37.6 % (+3.6 points), base + TIMIT − base + dictionary labels +3.3 points; base + hand − base +
dictionary above zero in AUC with both seeds.

**Predictions** (thresholds at half the learners' effect where a size is predicted).
1. The dictionary-label arm writes the dictionary phone at asked errors more often than the base: at least +7.6 points, interval
   above zero.
2. With each seed, the dictionary-label TIMIT-audio run writes it more often than the hand-label run: at least +9.5 points, interval
   above zero.
3. Base + `timit-xlsr` flags more asked errors than the base: at least +0.018, interval above zero.
4. With each seed, base + hand-label run flags more asked errors than base + dictionary-label run, interval above zero.
5. Base + `timit-xlsr` flags more asked errors than base + the dictionary-label arm, interval above zero.

**What each outcome means for paper 1's text.** The paragraph states each result, successes and failures alike, with the caveat
above; none changes a claim made on learners. 1 and 2 hold: where an error was asked, the dictionary-label recognizers write the
dictionary phone more often, as on learners. 1 or 2 fails: the set does not show the over-normalisation measured on learners (one
reading: asked errors that the voice did not realise dilute it). 3 and 4 hold: the set agrees that a hand-labelled partner helps the
base. 3 or 4 fails: it does not, and the paragraph says so. 5 fails while 3 holds: on this set a partner fitted to British voices
also helps, as paper 3's output-layer finding would lead one to expect. No other recognizer, threshold, score or subset is read
after these numbers.

### 4.62 What flows from far frames, not only the weights: norm-based attention reach (written 2026-12-14, before its numbers; reading only)

**Why.** Paper 3 reads the raw attention weights of layers 9-16 at learners' consonants (`mech_attention.py`, RESULTS.md, "Does
fine-tuning make attention reach further?"): fine-tuning on dictionary labels does not widen them (dictionary labels seed 0 minus
base, share beyond ±3 frames: -0.028 to +0.006), yet masking |t-s| > 3 in these layers gives back detection. Raw weights can
mislead: a frame with a large weight may send a small vector (Kobayashi, Kuribayashi, Yokoi and Inui, EMNLP 2020, "Attention is
Not Only a Weight"). What reaches frame t from frame s is c_ts = sum_h A^h_ts (x_s W_V^h + b_V^h) W_O^h, with x the layer norm's
output the attention reads; sum_s c_ts + b_O is the attention output. Hypothesis H: fine-tuning increases what flows from frames
beyond ±3, even though the weights do not move; the limit would then cut a learned widening. No training.

**Measure** (`mech_attention_norm.py`, GPU through `run.sh`). The same 300 L2-ARCTIC utterances, the same centre frames of scored
consonants (5 717, the base's alignment), the same 24 speakers and resampling (2 000 draws of speakers, seed 0) as
`mech_attention.py`. At each centre frame t and layer: share of sum_s ||c_ts|| from frames with |t-s| > 3 (norm share), beside the
share of the head-mean weights (raw share). Readout: the mean over layers 9-16 of each position's share, then averaged over
positions. Recognizers: base and dictionary labels seed 0 (`k-neutral-cl11-s0`), both without any limit. One readout; no window
width, layer range, recognizer or other norm is read.

**Checks** (before any number is used). On every utterance, sum_s c_ts + b_O rebuilds the attention module's output at the read
frames (largest absolute difference below 1e-3 of the output's largest value); the raw shares reproduce `mech-attention.json`
(base and fine-tuned, layers 9-16, within 0.005).

**Predictions.**
1. In the base, the norm share beyond ±3 frames is below the raw share, mean over layers 9-16, interval below zero (far frames
   are many and send smaller vectors than the frames near t).
2. (H, the readout) Dictionary labels minus base, norm share beyond ±3 frames, mean over layers 9-16: at least +0.01, interval
   above zero.
3. Wrong and right productions alike: wrong minus right norm share within ±0.01 at each of layers 9-16, for both recognizers.

**What each outcome means for paper 3's text.** 2 holds: the paper says plainly that what flows from far frames grows in the
fine-tuned layers 9-16 although the weights do not, which resolves the contrast between the raw weights and the limit's gain. 2
fails (interval holds zero or lies below): neither the weights nor the norm-based contributions show fine-tuning widening the
reach; the limit's gain is not the undoing of a learned widening, and the contrast stays open. Either way the paper reports the
number; 1 and 3 are reported in its appendix.

### 4.63 Is the local mask's gain a generic perturbation? A random mask of the same size (written 2026-12-14, before its runs; reading only)

**Why.** Paper 3's mask (layers 9-16, |t-s| > 3 masked at inference, §4.43) was chosen on the test corpora, and its gain beyond
the base's, G = [a(ft^mask) - a(ft)] - [a(base^mask) - a(base)], could partly be a generic effect: any perturbation of the middle
layers may hurt an over-confident fine-tuned model less than the base. The referee asks for a mask of the same size placed at
random. No training, no other width or layer range.

**Random mask** (`layer_probe.random_attention`, logits.py suffix `@r<k>-<first>-<last>-<draw>`). In each of layers 9-16 and for
each query frame t, the local mask keeps n_t = #{s : |t-s| <= 3} keys (7, fewer at the edges). The random mask keeps the same n_t
keys per row, drawn uniformly without replacement among all T frames of the utterance (the frame itself is not forced), and
masks the rest; drawn independently for each layer, on the GPU, from a CUDA generator seeded with 1000 x draw + layer (so the
pattern depends only on the draw, the layer and T). One draw per seed of the paper's dictionary-label runs: draw 0 with
`k-neutral-cl11-s0`, draw 1 with `-s1`, draw 2 with `-s2`, and the base under each of the three draws (six readings, CORPORA
saa, l2a, saa-others).

**Readout** (`mech_random_mask.py`, window_eval.py's scores, AUCs and 1000 paired draws of speakers and prompts / learners and
words, on the GPU). For each seed d and corpus (L2-ARCTIC, the Archive's 972 learners): G_random(d) as G above with the random
mask; G_local(d) - G_random(d) = [a(ft^local) - a(ft^random)] - [a(base^local) - a(base^random)]; a(ft^local) - a(ft^random);
the random mask's cost for the base, a(base^random) - a(base), and for the fine-tuned run.

**Predictions.**
1. The random mask costs the base more than the local mask does: a(base^random) - a(base) below -0.02 with its interval below
   zero, on both corpora and every draw.
2. (the readout) The local mask's gain beyond the base exceeds the random mask's: G_local - G_random > 0 with its interval above
   zero on L2-ARCTIC, for each of the three seeds.
3. The locally limited fine-tuned run is above the randomly limited one: a(ft^local) - a(ft^random) > 0, interval above zero, on
   both corpora and every seed.
4. Part of G is generic: G_random > 0 at the point estimate on L2-ARCTIC for at least two of the three seeds (smaller than
   G_local, by 2).

**What each outcome means for paper 3's text.** 2 holds: the paper says the gain is specific to a local mask, not the effect of
masking as many entries anywhere; the selection on the test corpora remains a limitation. 2 fails on some seed: the paper says a
random mask of equal size gives a gain beyond the base's that the local mask does not clearly exceed, and the localisation claim
is weakened accordingly. 4 holds or fails: the paper states the size of the generic share either way.

### 4.64 Paper 2's scoring rules under controlled degradation, and a rule that asks for the correct diagnosis (written 2026-12-14, before its numbers; reading only)

**Why.** The referee asks (a) for curves of each rule's F1 as an output is degraded from the annotation by known amounts, to
show which rule falls monotonically as the output gets worse, and (b) for a rule combining the strict alignment with the correct
diagnosis. Neither needs a model; both read the scorer of `f1_protocol.judge`.

**Scorer on the GPU** (`paper_f1/f1_gpu.py`). f1_protocol.align (Needleman-Wunsch, match +1, mismatch and gap -1, ties by
pairing) with its traceback, and judge's count walk, ported to CUDA for batches of files. Check before any new number is read:
for every output of `f1-public.json` (outputs, and padding at p = 1 for the base and the released hypotheses) the five F1s, the
DER and the PER found again within 1e-6, and the stored paired interval released - base found again from the same 1000 joint
resamplings of speakers and sentences (f1_public.py's, seed 0).

**New rule, "strict with diagnosis".** The strict rule's alignment and counts, with a true rejection kept only when the output
gives what the annotators heard: at a substituted place, the output phone aligned with the canonical phone is the heard phone;
at a deleted place, no output phone is aligned with it; between two places, an added output phone matches an inserted heard phone
of the same identity (multiset intersection per gap). A strict true rejection with a wrong diagnosis becomes a false acceptance,
as the heard-phone rule does from the usual one: F1 = 2 CD / (2 CD + FR + FA + TR - CD) with the strict TR, FR, FA. Its F1 is
never above the strict F1 (by construction; checked). Also added, in plain Python on top of `f1_protocol.align`, to the released
scorer `paper_f1/mdd_score.py` (version 1.1) for outside users; that CPU copy is never run for the paper's numbers (amended
before any number: `f1_protocol.py` and `f1_public.py` are being ported to the GPU by another agent and are left untouched).

**(a) Degradation.** The oracle output is the annotators' heard sequence of each of the 900 test recordings (with its few ERR
tokens, unknown substitutes). Three kinds, four rates r in {0.05, 0.1, 0.2, 0.4}, one draw each (Python random.Random(1000 x kind
+ level), kind 0 substitutions, 1 insertions, 2 deletions): substitution, each heard phone replaced with probability r by one of
the 39 phones other than itself, uniformly; insertion, after each heard phone, with probability r, one of the 39 phones; deletion,
each heard phone dropped with probability r. Every output scored under the six rules, with intervals and paired differences
(level - oracle) on the same resamplings. "Falls monotonically": point F1 strictly lower at each level than at the one before
(oracle, 0.05, 0.1, 0.2, 0.4), and 0.4 - oracle with its interval below zero.

**(b) The new rule** on every output of Tables 4 and 5 (and the other public recognizers), with intervals, and paired differences
retrieval - released, released - base, released - other learners' errors, n random phones - base (n = 1, 2, 4).

**Predictions.**
1. Oracle: usual, intermediate and heard-phone F1 = 100; strict and strict with diagnosis at least 95; places only at least 97.
2. Substitutions and deletions: every one of the six rules falls monotonically.
3. Insertions: intermediate, strict and strict with diagnosis fall monotonically, by more than 20 points at r = 0.4; the usual
   and heard-phone F1 stay within 1 point of the oracle's at every rate, places only within 3 points (so these three are not
   monotone in insertions).
4. Substitutions: at every rate the usual rule loses less than the heard-phone rule, and the strict less than strict with
   diagnosis (wrong diagnoses still count as detections in the first of each pair).
5. New rule, sanity test T1: 1, 2 and 4 random phones per phone of the base each score below the base (paired intervals below
   zero); all 39 phones at each place score 0.
6. New rule: retrieval - released below zero, interval below zero; released - base above zero, interval above zero (the strict
   rule does not separate them; the new rule credits the released model's better diagnoses); released - other learners' errors
   above zero, interval above zero (T2 passes, where the strict rule fails it).

**Amendment (2026-12-14, the referee's second list, before any number of this section was read): MCC over places.** Matthews'
correlation over the canonical places, from the places-only counts (positive class: an error; true acceptances = correct places
- false rejections), 0 when a margin is empty; computed by the same run for every output and degradation.
7. MCC is 0 for the empty output and for all 39 phones at each place; 1, 2 and 4 random phones per phone each lower the base's
   MCC (paired intervals below zero).
8. MCC falls monotonically under substitutions and deletions, and not under insertions (it reads places only).

**What each outcome means for paper 2's text.** The curves go in the paper as one figure (or table) whatever they show; the rules
that fail 2 or 3 are named as not monotone in that degradation. The new rule goes into the results tables beside the strict rule;
if 5 and 6 hold, the protocol recommends it beside the strict rule as the diagnosis-aware F1; if 6 fails, the paper says the new
rule does not separate these systems either.

### 4.65 Context mixing through the whole layer: value zeroing at the same positions (written 2026-12-14, before its numbers; reading only)

**Why.** Raw weights (`mech_attention.py`) and norm-based contributions (§4.62) of layers 9-16 show no widening of reach after
fine-tuning. Both stop at the attention output; the referee asks for value zeroing (Mohebbi, Zuidema, Chrupała and Alishahi, EACL
2023), which reads the context mixing of the whole layer: the residual connection, the second layer norm and the feed-forward
block included. No training.

**Measure** (`mech_value_zeroing.py`, GPU). The same 300 L2-ARCTIC utterances, centre frames of scored consonants, recognizers
(base, dictionary labels seed 0, both without limit) and 2 000 speaker draws (seed 0) as §4.62. In a layer with input h and
attention output y = sum_s c_ts + b_O (c_ts as in §4.62), zeroing the value vector of frame s changes the attention output at t by
exactly -c_ts, so the layer output at t without s is g(h_t + y_t - c_ts), with g(u) = u + FFN(LN(u)) the rest of the layer.
Value-zeroing score of s for t: 1 - cos(layer output at t, the same with s zeroed), for every s; normalised over s to sum to one
(Mohebbi et al.'s row normalisation). Readout: the share of the normalised scores from frames with |t-s| > 3, mean over layers
9-16, per position, then averaged as in §4.62. Also the group score: 1 - cos(output at t, output with all frames beyond ±3 zeroed
at once).

**Check** (before any number). g(h_t + y_t) reproduces the layer's output at the read frames (largest absolute difference below
1e-3 of the output's largest value), for every layer and utterance.

**Predictions.**
1. (H, the readout) Dictionary labels minus base, value-zeroing share beyond ±3 frames, mean over layers 9-16: at least +0.01,
   interval above zero (fine-tuning widens the reach once the whole layer is read).
2. The group score beyond ±3 frames moves the same way as 1 (ft - base, mean over layers 9-16, interval above zero).
3. Wrong minus right share within ±0.01, mean over layers 9-16, for both recognizers.

**What each outcome means for paper 3's text.** 1 holds: the widening is in what the layer does with the attention output, not in
the attention; the paper says so and the contrast with the mask's gain is resolved. 1 fails: a third reading of the layer finds
no widening; the paper says the mask's gain is not the undoing of wider context mixing by any of three measures.

### 4.66 A trained linear probe of each layer, under the centroid probe's protocol (written 2026-12-14, before its numbers; reading only)

**Why.** Paper 3's centroid probe (latent_errors.py, §4.44) is an oracle that finds the wrong/right separation of layer 24 better
after fine-tuning, and the paper calls it weak. The referee asks for a trained linear probe per layer, to locate the layer where
the separation degrades. No recognizer is trained.

**Measure** (`latent_probe.py`, GPU). latent_errors.py's data and protocol: latent_frames.py's frames of the Archive's paragraph
(speaker mean subtracted), the same learners, sounds (at least 20 wrong and 20 right learners), five folds of learners (seed 6),
speaker and sound resamplings (seed 0) and shuffled labels. Per layer and encoder, one logistic regression over all sounds
(weights shared, one bias per sound), trained on four folds and scored on the fifth: features standardised on the training folds,
classes weighted to balance, L2 penalty 1e-3 on the mean loss, L-BFGS for 100 iterations, full batch, float32 on the GPU (one
setting, no search). Score: the logit; AUC of wrong against right within each sound, weighted by pairs, as the oracle's. Encoders:
base and dictionary labels seed 0 (`k-neutral-cl11-s0`) and contradictions seed 0, every layer 0-24.

**Predictions.**
1. In the base the probe's AUC is at least the centroid oracle's at every layer from 8 to 24 (point estimates).
2. Shuffled labels give AUC within 0.47-0.53 at every layer.
3. (the readout) Dictionary labels minus base at layer 24: below zero, interval below zero (the trained probe sees the loss the
   centroid does not), and not below zero (interval holds zero or lies above) at every layer from 1 to 8.
4. The first layer from which dictionary labels minus base stays below zero (interval) up to layer 24 is in 9-24.

**What each outcome means for paper 3's text.** 3 holds: the paper reports the layer where the loss appears to a trained probe
(4). 3 fails at layer 24: a trained linear probe, like the centroid, still separates wrong from right productions after
fine-tuning as well as or better than before; the loss is in how the output layer reads the encoder, and the paper says so.

### 4.67 Paper 1 under a logit-based score: MaxLogit (written 2026-12-14, before its numbers; reading only)

**Why.** An outside reviewer of paper 1 asks whether its claims survive a score read before the softmax. Parikh, Tejedor-Garcia,
Cucchiarini and Strik (Interspeech 2025, arXiv:2506.12067, read in full) define GOP_MaxLogit(p) = max over the frames t1..t2 aligned
to p of the raw logit of p (their Eq. 3), the frames coming from a CTC segmentation of the canonical phones, with the same base model
as ours (facebook/wav2vec2-xlsr-53-espeak-cv-ft). On speechocean762 it gave the highest AUC of their scores (0.754 against 0.715 for
GOP_DNN). They do not state the sign; a larger logit means a more confident canonical phone, so our error score is its negative.

**Score** (`paper/maxlogit_eval.py`, GPU). For each recording: the raw logits (logits.py's files); the paper's CTC Viterbi alignment on
the merged log posteriors (gpu_score.frame_tokens, the alignment of the paper's score); per token, the maximum over its aligned
non-blank frames of its merged logit, where the logit of a merged symbol is the log-sum-exp of its members' logits (so that its
softmax is the sum of their posteriors, as in the paper's merge); per unit, the mean over its tokens with frames; error score = minus
that. Units without frames: NaN, as in the paper. Pairs: the mean of the two recognizers' scores (the paper's Eq. 2, fixed before the
numbers), and, as in the paper's checks, the mean of their ranks. Draws: second_opinion.py's 2 000 paired draws of seeds, speakers
and words or sentences. Rows: every row of the appendix's three-score table, on its test sets. Missing outputs of the fine-tuned
seed 0 (deleted after its scores were cached) are written again by logits.py, the same checkpoint.

**Predictions.**
1. The paper's loss holds: dictionary labels − base is below zero on L2-ARCTIC and on the new learners (point estimates), with the
   interval below zero on at least one of the two.
2. The TIMIT partner helps: base + TIMIT − base is positive on both test sets, interval above zero on the new learners.
3. The TIMIT partner beats the dictionary-label partners: base + TIMIT − (base + dictionary), − (base + British control) and
   − (base + American control) are positive on the new learners (point estimates).
4. The label-only pair: base + hand − (base + dictionary) on TIMIT's audio is positive on the new learners for both seeds (points).
5. MaxLogit alone ranks less well than the paper's score: the base's AUC under MaxLogit is lower than under Eq. 1 on both test sets.
6. Equal-weight averaging of raw logits from two models with different logit scales may let one model dominate; where the averaged
   and the rank-averaged pairs disagree in sign, the paper reports the rank-averaged one as the fairer reading and says so.

**What each outcome means.** 1-4 hold: the appendix states that the claims hold under a fourth, logit-based score. 1 fails: the loss
is specific to posterior-based scores, which the paper then says. 2-4 fail: the partner's gain is specific to posterior-based scores
and the paper says so in the main text. Reported whatever the outcome; no other logit score is tried after these numbers.

### 4.68 The head trained directly on TIMIT's hand labels: does distillation through a second encoder matter? (written 2026-12-14, before its run)

**Why.** The paper's 4 M-parameter head (`h3-tf`, `second_head.py`, §4.37) is distilled from the public TIMIT recognizer on 19.6 h
of untranscribed natives and 1.2 h of learners. The reviewer asks for the control that removes the second encoder: the same head,
on the same frozen base, trained directly with CTC on TIMIT's hand labels (the label-only control's `timithand` set, 3 691 utterances,
3.1 h, its 671-utterance validation set).

**Run** (`head_ctc.py`, one run, seed 0). The `tf` head of `second_head.py` unchanged (learned softmax mixture of the base's 25
hidden states, read as there in bf16; projection to 384; two pre-norm transformer layers, 6 heads, feed-forward 1 536, dropout 0.1),
its output layer over the base's vocabulary (the `timithand` labels are ids of that vocabulary); CTC loss (blank 0) divided by the
number of labels, as finetune.py. The distilled head's budget: 9 608 steps of 16 utterances of near lengths (its 8 passes over 19 204
utterances), AdamW, learning rate 1e-3 (1e-2 for the mixture weights), weight decay 0, one-cycle schedule (5 % warm-up, linear
decay), the final weights kept (as the distilled head; no checkpoint choice). That is about 42 passes over TIMIT. Validation CTC loss
and greedy PER on the TIMIT validation set are logged 8 times, for the record only. Outputs written for the Archive (French and
England), L2-ARCTIC and the new learners, vocabulary as `x-xlsr-timithand-s0`'s. Weights stay internal (trained on TIMIT).

**Read** (`paper/head_ctc_eval.py`, GPU, second_opinion.py's draws and scores). Alone and averaged with the base, against the
distilled head, on the new learners, the French learners, L2-ARCTIC (24) and the six held-out learners on their 60 new sentences.

**Predictions** (distilled head with the base: +0.019 [+0.005, +0.028] on the new learners).
1. The CTC head with the base gains over the base on the new learners (point estimate positive).
2. It gains less than the distilled head: (base + CTC head) − (base + distilled head) is negative on the new learners and on the
   held-out L2-ARCTIC learners' new sentences (point estimates).
3. Alone, the CTC head writes the dictionary phone at the new learners' errors less often than the base (point estimate).

**What each outcome means.** 2 fails (the CTC head is level with or above the distilled head): the second encoder is not needed;
3.1 h of hand labels on the frozen base suffice, and the paper says that distillation is one route, not a requirement. 2 holds:
distillation carries something the hand labels alone, in this amount, on this encoder, do not; the paper notes that the two heads
also differ in audio (20.8 h, learners included, against 3.1 h of American read speech).

### 4.69 Is over-confidence the loss? Fine-tuning on dictionary labels with maximum-entropy CTC (written 2026-12-14, before its run)

**Why.** Phan et al. (Interspeech 2025, arXiv:2506.01156, read in full) fine-tune XLS-R on native speech only, for mispronunciation
detection, with « maximum entropy regularization [Liu et al. 2018] with hyperparameter β% » and report that 20 % raises recall and
precision at a fixed temperature (their Table 1); they give no equation. Liu, Jin and Zhang (NeurIPS 2018) define EnCTC: the CTC loss
minus β times the entropy of the posterior over the feasible alignments, H(p(π | l, x)), computed by a forward recursion; their code
(github.com/liuhu-bigeye/enctc.crnn) trains on (1 − β)·CTC − β·H with `h_rate` β, 0.2 in its scripts, which matches « 20 % ». If the
dictionary-label recipe hurts detection by making the recognizer over-confident, this regulariser should give back part of the loss.

**Run.** One: `k-entropy-cl11-s0`, the dictionary-label recipe `k-neutral-cl11-s0` unchanged (from `k-head-cl11-s0`, 2 720 steps at
5e-6, fp32, 100 s batches, no augmentation, the neutral-splice copy at 0.5, seed 0), with the loss (1 − β)·CTC − β·H, β = 0.2
(their value; no other value is run). H is computed per utterance in log space on the GPU (Liu et al.'s recursion: alongside the
CTC forward variable α, a variable for Σ p(π) log p(π) over prefixes; H = log p(l|x) − that sum / p(l|x)), and divided by the number
of labels like the CTC term, so that β weighs the two terms as in Liu et al.'s code. The option (`--entropy-beta`, default 0) must
leave every batch, the random stream and the loss unchanged when 0 (checked by its author before the run). The checkpoint is still
chosen on the British validation PER.

**Read.** As the dictionary-label seeds: second_opinion.py's score, L2-ARCTIC (24) and the new learners, against the base and against
the three dictionary-label seeds (paired draws); the share of the new learners' errors where it writes the dictionary phone; the
validation frame entropy logged by finetune.py (the check that the regulariser did what it says).

**Predictions.**
1. The regulariser does its job: the validation frame entropy at the chosen checkpoint is above `k-neutral-cl11-s0`'s (0.0705).
2. Over-confidence does not explain the loss: the entropy run stays below the base on the new learners and on L2-ARCTIC (point
   estimates).
3. It recovers at most half of the loss: entropy run − dictionary labels (three seeds) is below half of (base − dictionary labels)
   on the new learners (point estimates).
4. It writes the dictionary phone at the new learners' errors more often than the base (point estimate).

**What each outcome means.** 2-3 hold: flattening the output distribution does not undo the bias towards the dictionary phone; the
paper says so in its analysis. 2 fails (the run reaches the base): over-confidence explains a large part of the loss, and the paper
changes its account (the label shortcut is then not needed to explain the loss). One run, one β: reported as such.

### 4.70 The test site: an added /h/ before a vowel-initial word (written 2026-12-14, before its numbers; reading only)

**Why.** The site's verdict (`score.ts analyse`) judges only the expected sounds: it compares the expected reading with readings
where a sound is missing or replaced (`omitted`), never with one where a sound is added. « heat » for « eat », « happle » for
« apple », the French speaker's hypercorrection, gives the /h/'s frames to the vowel's alignment and is never named. The usual
answer is an extended recognition network (Harrison et al. 2009): add the expected error to the readings tried and see which one
the take supports.

**Rule** (`anglish-site/src/inserted.ts`, fixed before any number). For each word whose first expected sound is a vowel, the
gain Δ = log P(reading with /h/ just before that word | take) − log P(expected reading | take), both by `readingLogLik` (the CTC
likelihood the verdict already uses), on the whole sentence. The word gets « /h/ ajouté » when Δ > 1 (the margin of the
`omitted` test) and Δ > max over the sentence's reference voices of their own Δ at that word + 1 (a native's glottal onset is
not an /h/). The same flag at every level. It is a separate list in the verdict: no existing sound, colour or count changes.
The British recognizer only; the American one keeps its verdict until it is read the same way.

**Read** (the shipped 4-bit file on the GPU, `onnx_logits.py`, then the page's code; `tools/check-inserted.ts`):
- SynthAnglish's 25 takes with an asked /h/ before a vowel-initial word (blocks A, D, E, F, G, H) and their correct twins (same
  voice and seed). Detection with the twin as the only reference voice (the site's case: a native said the sentence right), and
  without any reference (Δ > 1 alone). A hit is a flag on the asked word.
- False alarms without any reference (Δ > 1 alone, an upper bound since the references can only remove flags): every vowel-initial
  word of SynthAnglish's error-free and control takes from England voices, apart; those from French-accented voices, apart (they
  may add /h/ unasked); the asked variants (glottal stops…) of block G.
- False alarms with the site's rule: the site's 56 sentences read by each British reference voice against the three others, and the
  guest's 115 takes against the four.
- The existing verdict: the guest's colours recomputed from the new outputs against the stored `scores.json`.
- Counted only: flags on the owner's live takes.

**Predictions.**
1. Nothing existing moves: ≥ 99.9 % of the guest's sound-levels keep their stored colour (the difference only from reading the
   recognizer again), and the verdict's sounds are unchanged by construction.
2. Detection with the twin as reference: at least 15 of the 25 asked /h/ flagged at the asked word; without reference at least 17.
3. False alarms without reference on England voices: at most 2 % of vowel-initial words; on the asked variants at most 5 %.
4. With the site's rule: at most 0.05 flags per sentence for the reference voices and for the guest (the red rate a native gets at
   Intermédiaire).

**What each outcome means.** 2-4 hold: the flag ships. 3 or 4 fails: the flag does not ship as is; the failure is reported with
the words it fires on, and no other margin is tried on these data. 2 fails alone: it ships only if 3-4 hold, reported as a
partial detector. One rule, one margin, one reading.

### 4.71 The added /h/ on real speakers, against human transcriptions (written 2026-12-14, after §4.70's numbers, before these; reading only)

**Why.** §4.70 rests on synthetic voices asked to add an /h/; whether the flag finds the /h/ real learners add, and stays silent
on real natives, is not known. French speakers' /h/ epenthesis before vowel-initial words is documented in production (Janda &
Auger 1992, Language & Communication 12, as described by Mah, Goad & Steinhauer 2016, Frontiers in Psychology 7:1469, read for
this; « [h]as » for « as ») and attributed to a missing phonological representation of /h/ rather than to hearing (Mah et al.).
No annotation is made here: the ground truth is what phoneticians already wrote.

**Data, all real speech, the shipped 4-bit file read on the GPU (`onnx_logits.py`, CUDA), then `tools/check-inserted.ts`:**
- Speech Accent Archive (its human narrow transcriptions): the French L1 speakers (groups `france`, `french`) and the English L1
  speakers born in England, reading the same paragraph (8 vowel-initial words: Ask, and ×2, a ×3, also, into, at… as the
  lexicon reads them).
- L2-ARCTIC's perceived transcriptions (24 learners, six L1s, none French): utterances whose words are all in the lexicon.
- Counted only, no truth: the 8 takes recorded on the test site's VPS by its visitors (6 of the owner's).

**Truth.** The expected sounds of the reading the verdict chooses for the take (`bestReading`) are aligned with the transcription
(Levenshtein over broad symbols: combining marks, length and modifiers dropped, saa_common.py's equivalences). A vowel-initial
word is a positive when the transcription holds an [h] or [ɦ] between the transcription's match of the last expected sound before
the word and its match of the word's first matched sound (included: an [h] aligned in place of the vowel counts); a negative
when it holds none; left out when no sound of the word is matched. Natives' positives are kept as they are (a native may say
[h] there; it then counts as a truth, not as noise).

**Rules read.** §4.70's, unchanged: Δ > 1 alone, everywhere; and, on the Archive, the site's rule with every other England speaker
as a reference voice (the max over more voices than the site's four, so stricter). L2-ARCTIC has no native reading of its
prompts here: Δ > 1 alone.

**Reported.** Per corpus and group: positives, negatives, flags; recall and false-alarm rate with exact (Clopper-Pearson) 95 %
intervals; precision; the area under the ROC curve of Δ against the truth; the positives per speaker (they cluster).

**Predictions.**
1. England natives: at most 2 % of vowel-initial words flagged (Δ > 1 alone), at most 1 % with the references.
2. French speakers: at least half of the transcribed added /h/ flagged with Δ > 1 alone.
3. L2-ARCTIC: at least 40 % of the transcribed added /h/ flagged, at most 2 % of negatives flagged.
4. Δ separates the transcribed added /h/ from the other vowel-initial words: AUC ≥ 0.85 on each corpus with at least 10 positives.

**What each outcome means.** 1 and 3's false-alarm part hold: the flag stays on the site, the recall read for what it is (a
transcriber hears an /h/ the recognizer may not, and conversely: a flag on a « negative » is not proven false). A false-alarm
prediction fails: the flag is taken off the site until understood. Fewer than 10 positives in a corpus: its recall is reported
as counts only, no conclusion. One reading.

### 4.72 Paper 3's third review: is the local mask's specificity only self-attention? Two more masks (written 2026-12-14, before their runs; reading only)

**Why.** §4.63's random mask did not keep the frame itself, so it also removed self-attention, a harsher change than locality
alone; its prediction 1 (a large cost to the base) failed on L2-ARCTIC. The referee asks whether G_local − G_random measures
nearness or only self-attention.

**Masks** (layers 9-16, inference only, `layer_probe.random_attention` extended, logits.py suffixes to be named by the code):
(a) *self + random*: each query keeps itself and n_t − 1 other keys drawn uniformly among the other frames (n_t as §4.63; the
same CUDA seeding, draw = seed index); (b) *shifted band*: each query keeps the keys with 4 ≤ |t − s| ≤ 7 (8 keys, the local
mask's width plus one, never itself or its 3 neighbours). One value of each; no other width, shift or layer range. The three
dictionary-label seeds (`k-neutral-cl11-s0/1/2`, draws 0/1/2) and the base under each draw; CORPORA saa-others, l2a.

**Readout** (`mech_random_mask.py`'s quantities, 1000 paired draws on the GPU): G_a, G_b; G_local − G_a, G_local − G_b;
a(ft^local) − a(ft^a); a(base^a) − a(base^random) (what keeping the frame itself saves the base).

**Predictions.**
1. Keeping the frame itself costs the base less: a(base^a) − a(base^random) > 0 at the point estimate on both corpora, every draw.
2. Nearness, not only the frame itself: G_local − G_a > 0 with its interval above zero on L2-ARCTIC for at least two of three seeds.
3. A band of the same width away from the frame does not do what the local mask does: G_b < G_local at the point estimate on
   L2-ARCTIC for all three seeds.

**What each outcome means.** 2 holds: paper 3 says the local mask's specific part is nearness. 2 fails: the specific part §4.63
found is self-attention kept, and the paper says the local mask's specificity is not established. One reading.

### 4.73 Paper 3's window chosen on held-out speakers (written 2026-12-14, before the selection is read; reading only)

**Why.** The window (layers 9-16, k = 3) was chosen on seed 0 of both test corpora (§4.43). The referee asks for a selection that
does not see the speakers it is tested on.

**Selection.** Among the 16 settings of `saa/windows.json` (its layer ranges × widths, the existing outputs, no new reading), the
one with the largest G on L2-ARCTIC's 18 speakers outside paper 1's held-out six (ABA, ASI, HJK, BWC, EBVS, HQTV), seed 0
(`k-neutral-cl11-s0` against the base). **Test**: that setting's G on the held-out six, for seeds 0, 1, 2 (paired draws of those
speakers and prompts, and a per-speaker sign), and on the 972 learners, which no selection saw.

**Predictions.**
1. The setting chosen on the 18 is a window over layers 9-16 (any width).
2. On the held-out six, its G is above zero at the point estimate for all three seeds, and positive for at least 5 of the 6
   speakers with seed 0.
3. On the 972 learners its G is above zero with its interval above zero for seed 0.

**What each outcome means.** 1-3 hold: the paper reports the held-out choice as the main setting's support, the test-set choice as
history. 1 fails: the paper names the setting the 18 chose and reports both. 2 or 3 fails: the window's gain is not shown out of
selection, and the paper says so. One selection, one reading.

### 4.74 Paper 3's third review: the output layer retrained on the frozen fine-tuned encoder (written 2026-12-14, before its run)

**Why.** Whether the loss sits in the encoder or in an output layer adapted to it. The base's encoder with an output layer
trained on the same dictionary labels (`k-head-cl11-s0`) loses little; the fully fine-tuned run (`k-neutral-cl11-s0`) loses
more. If a fresh output layer on the fine-tuned encoder loses like `k-head`, the encoder still holds what detection needs.

**Run.** One: `k-reheaded-cl11-s0`: the encoder of `k-neutral-cl11-s0`, frozen; the output layer and the final layer norm put back
to the base's and trained as `k-head-cl11-s0` was (`--unfreeze head`, its steps, learning rate, batches, labels and seed). The
option that puts the output layer back to the base's must leave every other run unchanged (checked by its author).

**Read.** As paper 3's main table: AUC on L2-ARCTIC and the 972 learners, paired differences against the base, `k-head-cl11-s0`
and `k-neutral-cl11-s0`; native validation PER.

**Predictions.**
1. The loss is in the encoder: a(reheaded) − a(k-neutral) within ±0.010 on both corpora (point estimates).
2. a(reheaded) − a(k-head) below zero with its interval below zero on L2-ARCTIC.

**What each outcome means.** 1-2 hold: paper 3 says retraining the output layer does not give the detection back; the fine-tuned
encoder is where it is lost, whatever the probes read. 1 fails with the reheaded run near `k-head`: the loss is mostly an output
layer adapted to the fine-tuned encoder, and the paper says so (and its title changes again). One run.

### 4.75 Paper 3's third review: activation patching, base into fine-tuned (written 2026-12-14, before its numbers; reading only)

**Why.** Weight swaps (§4.46) change what later layers receive and how they compute at once; patching activations separates the
two. The referee asks for residual-stream patching per layer and attention-output patching in layers 9-16.

**Patches** (on `k-neutral-cl11-s0`, same input, inference only): (a) the residual stream after layer ℓ replaced by the base's,
for each ℓ in 1..24 (the fine-tuned layers above ℓ and its output layer then run on it); (b) the attention outputs of layers
9-16 replaced by the base's, all eight at once, then each alone (the fine-tuned MLPs and residual path kept). Scores, AUCs and
R = [a(patched) − a(ft)] / [a(base) − a(ft)] as paper 3's Eq. 3, 1000 paired draws on the GPU; L2-ARCTIC and the 972 learners.

**Predictions.**
1. Diffuse: R < 0.5 at the point estimate for every residual patch ℓ ≤ 16 on L2-ARCTIC.
2. The middle layers' attention alone does not carry it: R for (b) all eight at once below 0.5 on L2-ARCTIC (point estimate).
3. R for residual patch ℓ = 24 (everything below the output layer is the base's) above 0.5 on L2-ARCTIC (point estimate).

**What each outcome means.** 1-2 hold, 3 holds: the loss is built over the upper layers, not by the middle layers' attention;
the paper says so. 2 fails: the attention outputs of 9-16 carry most of it, and the paper's attention story gains its first causal
support. 3 fails: the output layer itself carries the loss (to be read with §4.74). One reading per patch.

### 4.76 Paper 3's third review: a free run stopped at the limited run's native PER (written 2026-12-14, before its run)

**Why.** The limited run (`k-plain-a3m-cl11-s0`, native PER 12.6-12.9 %) fits natives less than the free one (`k-plain-cl11-s0`,
6.3-6.5 %); the descriptive reading after paper 3's third review (RESULTS « at matched PER ») suggests much of what the limit gives is fitting less.

**Run.** One: `k-plain-stop-cl11-s0`, `k-plain-cl11-s0`'s recipe unchanged, its checkpoint taken at the first validation whose
native PER is at or below the limited run's (seed 0's value), then stopped. The stopping option must leave every other run
unchanged (checked by its author).

**Read.** Paired AUC differences against `k-plain-a3m-cl11-s0` and the base, L2-ARCTIC and the 972 learners.

**Predictions.**
1. Fitting less explains the limit: a(stop) − a(limited) within ±0.010 on both corpora (point estimates).
2. The stopped run is not above the base on L2-ARCTIC (interval includes or is below zero).

**What each outcome means.** 1 holds: paper 3 says the limit as a training constraint is not shown to do more than early
stopping. 1 fails with the limited run above: the limit does something early stopping does not, at equal fit. One run.

### 4.77 Paper 1's missing half: the base fine-tuned on TIMIT, hand labels against dictionary labels (written 2026-12-14, before its runs)

**Why.** Paper 1's title says fine-tuning on dictionary labels hurts, but no run fine-tunes the base on hand labels: the fine-tuning
contrast is dictionary labels against contradictions, and the hand-label evidence is a second opinion (§4.57), whose advantage over
dictionary labels is not established once λ is chosen on L2-ARCTIC (RESULTS, paper 1's third review). §4.58 replayed TIMIT inside
the app recipe; it did not change the labels of the speech fine-tuned on. Here the same audio, the same recipe, only the labels.

**Runs.** Four: the base (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`) fine-tuned on §4.57's TIMIT sets (3 691 training, 671
validation utterances), once with TIMIT's hand labels and once with the dictionary labels of the same utterances, two seeds each
(`k-timithand-s0/s1`, `k-timitdict-s0/s1`). Recipe: the k recipe without splices (output layer and final layer norm for 816 steps
at 1e-4, then all layers for 2 720 steps at 5e-6, fp32, no augmentation, as `k-head` then `k-neutral` were trained), with the
labels in each run's own notation as §4.57 wrote them. Checkpoint chosen on each run's own validation PER.

**Read.** Paper 1's AUCs on L2-ARCTIC (24 learners) and the 972 learners, paired, seeds pooled with seed resampling: dict − base,
hand − base, hand − dict; the share of the 972 learners' errors where each writes the dictionary phone.

**Predictions.**
1. Dictionary labels hurt: dict − base below zero with its interval below zero on both corpora.
2. Hand labels hurt less: hand − dict above zero with its interval above zero on both corpora.
3. Hand labels do not hurt: hand − base ≥ −0.010 at the point estimate on both corpora.
4. Hand-label runs write the dictionary phone at the 972 learners' errors less often than dictionary-label runs (point estimate).

**What each outcome means.** 1-2 hold: paper 1 can say fine-tuning on dictionary labels hurts and on hand labels of the same speech
hurts less, with the labels as the only difference; its title is supported by a fine-tuning contrast. 2 fails: the labels'
content is not shown to matter in fine-tuning, and the title stays as narrowed after the review. Two seeds per labelling, one run
each, no other recipe.

### 4.78 Paper 1's label-only control, a third seed (written 2026-12-14, before its runs)

**Why.** With two seeds and λ chosen on L2-ARCTIC, the hand-label pair's advantage over the dictionary-label pair as a second
opinion is +0.014 [−0.001, +0.026] on the 972 learners. A third seed of each, §4.57's recipe unchanged.

**Runs.** `x-xlsr-timithand-s2`, `x-xlsr-timitdict-s2`, §4.57's recipe and data, seed 2.

**Read.** Paper 1's readout of §4.57 with the three seeds pooled (seed resampled), λ chosen on L2-ARCTIC as in the review's re-analysis.

**Prediction.** 1. Hand-label pair − dictionary-label pair > 0 with its interval above zero on the 972 learners.

**What it means.** Holds: paper 1 reports the label-only advantage as established with three seeds and λ chosen out of sample.
Fails: it stays « not established », and the paper keeps its narrowed wording. One seed more, no other.

### 4.79 Is the published recognizer the best on British natives? Phone recognition against human transcriptions (written 2026-12-15, before its numbers; reading only)

**Why.** The owner asks whether the published recognizer is state of the art on British test data. The only British test here
that has human phonetic transcriptions and unseen speakers is the Speech Accent Archive's 14 England-born natives (one paragraph,
narrow IPA by phoneticians). Round K's runs (`cl11`) were trained on sets cleaned of that paragraph (§4.23), so it is unseen text
for them. Training overlap of the external models, checked before reading: ZIPA's and PhoneticXEUS's papers do not list the
Archive in their training data; PhoneticXEUS evaluates on it (PRiSM's « PR-saa »); POWSM and GBPhone are not verified (GBPhone's
card does not name its data). They are reported with that caveat.

**Reading.** `saa_eval.py` unchanged (greedy output, PanPhon segmentation, the same broad normalisation for all, PER and PFER
against the transcription, speaker bootstrap of the difference with the first recognizer), England group, recognizers in this
order: `k-synth-cl11-s0` (the published checkpoint, fp32), `anglish-mix8` (its published 4-bit file), base, `k-neutral-cl11-s0`,
koel (KoelLabs xlsr-english-01), gbphone, zipa (ZIPA-large CR-CTC), xeus (PhoneticXEUS), powsm (POWSM-CTC), huper, timit-xlsr,
timit-xlsr2. The other groups are reported as the script writes them, not judged. One reading.

**Predictions.**
1. The published checkpoint beats its base: PER difference below zero with its interval below zero.
2. It has the lowest England PER of the twelve at the point estimate.
3. Against the best external recognizer (lowest England PER among koel, gbphone, zipa, xeus, powsm, huper, timit-xlsr*), its
   difference is below zero with its interval below zero.
4. The 4-bit file is within 0.5 PER points of the fp32 checkpoint.

**What each outcome means.** 2-3 hold: the model card and papers may say it has the lowest phone error rate on British natives
among the recognizers tested, on this test (14 speakers, one read paragraph, broad notation); « state of the art » is not claimed
beyond that. 3 fails: it is not distinguishable from (or behind) the best public recognizer on British natives, said as such. The
test's limits (one paragraph, 14 speakers, notation conventions weigh on PER) are stated with any result.

### 4.80 Does fine-tuning assimilate sounds foreign to English most? A test of the native-listener account (written 2026-12-15, before its numbers; reading only)

**Why.** The merged paper's account: fine-tuning on dictionary labels makes the recognizer hear like a native listener who
normalises speech towards the expected categories. In human cross-language perception, the Perceptual Assimilation Model (Best
1995) predicts that a non-native sound is assimilated to a native category, while a sound that is itself a native category is
heard as that category. If the analogy holds, the normalisation fine-tuning adds should be strongest where the learner produced a
sound that is not an English phoneme.

**Reading** (stored outputs, no training). Learners' substitution errors with a transcribed heard phone: the Archive's 972
learners and L2-ARCTIC's 24, separately. Each error is classed by its heard phone: *English* (a unit of the British lexicon's
inventory, broad symbols) or *non-English* (any other). For each recognizer, the share of errors where its aligned output is the
dictionary (canonical) phone, as the merged paper's « what it writes » analysis computes it. Recognizers: base; dictionary labels
(`k-neutral-cl11-s0/1/2`, pooled); contradictions (`k-synth-cl11-s0/1/2`, pooled); base fine-tuned on TIMIT with dictionary labels
(`k-timitdict-s0/1`) and with hand labels (`k-timithand-s0/1`). Quantity: Δ = share(recognizer) − share(base), for each class;
bootstrap over learners (and seeds where pooled), 2000 draws, on the GPU.

**Predictions.**
1. On the 972 learners, Δ(dictionary labels) is larger for non-English heard phones than for English ones: the difference of the
   two Δ above zero with its interval above zero.
2. The same ordering holds on L2-ARCTIC at the point estimate.
3. Δ(TIMIT, hand labels) is smaller than Δ(TIMIT, dictionary labels) in both classes on the 972 learners (point estimates).

**What each outcome means.** 1 holds: the normalisation fine-tuning adds falls hardest on sounds outside the English inventory,
as assimilation to native categories predicts; the paper says the analogy makes a correct prediction. 1 fails (no difference, or
the reverse): fine-tuning normalises native and foreign substitutes alike, and the paper says the analogy with assimilation does
not hold at this level. Too few non-English errors on L2-ARCTIC (under 100): its result is counts only. One reading.

### 4.81 Is the normalisation lexical? Errors that make another word against errors that make a non-word (written 2026-12-15, before its numbers; reading only)

**Why.** Human listeners categorise an ambiguous sound so as to make a word (Ganong 1980). A CTC recognizer has no lexicon, but
fine-tuning on dictionary-labelled sentences may teach it word forms. If so, the normalisation should be stronger when the
learner's error turns the word into a non-word (« apple » → « happle »: the canonical reading is the only word) than when it makes
another English word (« think » → « sink »).

**Reading** (stored outputs, no training). The 972 learners' and L2-ARCTIC's substitution errors with a transcribed heard phone,
classed as *word-forming* when replacing the canonical phone by the heard one in the word's dictionary form gives the dictionary
form of another English word (British lexicon lookup, broad symbols), *non-word* otherwise. Same recognizers, same Δ and bootstrap
as §4.80. Separately, SynthAnglish's traps (counts only, 30 pairs each): the share of error takes where each recognizer writes
the expected phone, `context` (a real word the sentence does not call for) against `neutral` (the same word in a carrier sentence).

**Predictions.**
1. On the 972 learners, Δ(dictionary labels) is larger for non-word errors than for word-forming ones: the difference of the two
   Δ above zero with its interval above zero.
2. On SynthAnglish, the dictionary-label recognizer writes the expected phone more often in `context` traps than in `neutral`
   ones, by more than the base does (counts, point estimates).

**What each outcome means.** 1 holds: the normalisation depends on whether the result is a word, a lexical effect; the paper says
fine-tuning on sentences teaches word forms that pull speech towards them, as in the Ganong effect. 1 fails: the normalisation is
not shown to be lexical; the paper says it acts on phones (or phone sequences) whether or not they make words. Fewer than 100
word-forming errors in a corpus: counts only. One reading.

## 5. Analysis of what changes

### 5.1 Weight drift

For every weight matrix W (base W₀): relative change ‖W − W₀‖_F / ‖W₀‖_F and cosine similarity of the flattened
weights, aggregated by transformer block and by module type (attention q/k/v/out, feed-forward in/out, layer norms,
positional convolution, feature projection, output layer). Tracked across epochs (`--keep-epochs`). Cosine similarity
alone is near 1 for all large matrices after fine-tuning; the relative change is the more informative quantity, and
both are reported.

### 5.2 Representation drift

Linear CKA (Kornblith et al. 2019) between base and fine-tuned hidden states, layer by layer, on (a) held-out British
native speech and (b) the French learner's takes. A layer whose representations move more on learner speech than on
native speech is where the model now reads accented sounds differently; this is where over-normalisation (H3) would
originate.

### 5.3 Importance

Diagonal Fisher information of the CTC loss on held-out British speech (as in elastic weight consolidation,
Kirkpatrick et al. 2017), compared block by block with the drift of §5.1: weights that matter for the task but did
not move, and weights that moved but do not matter. S6 uses this to choose what to train.

## 6. Evaluation

### 6.1 Intrinsic

PER on `asr-val` speakers (British, held out), with a speaker-level bootstrap (Bisani & Ney 2004), and the weighted
phone feature error rate (PFER: substitutions cost the share of articulatory features that differ, PanPhon), the
metric of recent phone recognition work (Metzger et al. 2026a; Bharadwaj et al. 2026).

*Circularity.* Labels on `asr-val` come from the same G2P convention as the training labels, so its PER partly
measures how well a model learned espeak-ng en-gb's conventions, not phonetic fidelity (glottal /t/, l-vocalisation,
connected-speech reductions are absent from the labels). It is reported, never decisive. Human-transcribed British
speech is used where it exists (the British speakers of the Speech Accent Archive: one paragraph, segmental IPA
transcriptions by two to four trained judges, CC BY-NC-SA 4.0; Weinberger & Kunath 2011), and L2-ARCTIC's human annotations of what learners actually said (perceived phones) measure acoustic
fidelity on non-native speech whatever the target accent.

### 6.2 Over-normalisation test (H3)

The risk specific to this project: a recognizer fine-tuned toward canonical readings may stop hearing errors. Three
probes, from cheapest to strongest:

1. **Swapped labels on held-out native speech.** In `head` speakers' audio, replace an expected sound by the sound a
   French speaker would aim at (the native said /s/, we now expect /θ/). Measure how often the recognizer's best
   path still outputs the expected (wrong) sound, i.e. agrees with the label instead of the audio. Must not rise.
2. **Acted errors (labels by construction).** Speakers read a script in which chosen words are deliberately said the
   French way (« sink » for *think*, *ship* for *sheep*, dropped *h*). The error is known without annotation.
   Recorded on the bench site; no labelling needed beyond the script.
3. **Minimal pairs** read by the learner, where the intended word is known.

### 6.2b Over-normalisation on real learners (H3, Speech Accent Archive)

The Speech Accent Archive gives, for each speaker, a human IPA transcription of what was actually said in a fixed
paragraph. For the French L1 speakers, align three sequences: the canonical British reading of the paragraph (the
app's lexicon), the human transcription, and the recognizer's greedy output (each mapped to base phones; PanPhon
features for the weighted distance). (1) Fidelity: PER and PFER of the recognizer against the human transcription.
(2) Over-normalisation rate: among the canonical positions where the human heard something other than the canonical
phone (a real learner deviation), the share where the recognizer outputs the canonical phone anyway. A recognizer
fine-tuned toward canonical British readings must not raise it. The same measures on the UK English speakers give a
non-circular native PER, against human transcriptions instead of G2P labels.

### 6.2c Detection of real learner errors (human ground truth)

Speech Accent Archive (43 French L1 speakers, `saa_posterior.py`) and L2-ARCTIC (24 learners of Arabic, Mandarin,
Hindi, Korean, Spanish and Vietnamese L1, `l2a_posterior.py`; Zhao et al. 2018). The canonical British reading is
force-aligned (CTC Viterbi) to each speaker's full-precision outputs and each canonical phone scored by its goodness
of pronunciation; the AUC measures how well that score separates the phones the judges heard as wrong from the right
ones, pooled over speakers, with a speaker-level bootstrap of differences. Scoring is convention-neutral: on the
Archive, positions where England natives agree with the canonical reading (≥ 70 %) and the French consonant contrasts;
on L2-ARCTIC, whose annotators judged against the American dictionary reading, consonants of that reading (espeak-ng
en-us) that match a consonant of the British reading. A majority vote over the learners as the reference was tried
and dropped: where most learners miss a sound (/ð/ in « the »), the vote loses that sound. Aspiration is measured
separately (`saa_aspiration.py`, §4.2).

### 6.2d Connected speech: an expected reading that accepts what natives say

The canonical reading spells every word in its citation form: the app's lexicon gives « a » /eɪ/, « and » /and/,
« of » /ɒv/. Natives reduce function words and drop or assimilate sounds across words; on the Speech Accent Archive,
England natives depart from the word-by-word reading at 17 % of the paragraph's phones even after convention-neutral
scoring (« a » as /ə/ 14 of 14, « and » without /d/ 12 of 14, « her » without /h/ 10 of 14). A scorer that expects
citation forms flags natives and, for learners, punishes native-like reductions. `saa_variants.py` compares four
expected readings, each a set of acceptable spellings per canonical unit (possibly empty: the unit may be left out),
aligned by CTC Viterbi over the alternatives:

- C0 canonical (citation forms);
- C1 knowledge: weak forms of function words (Wells, Longman Pronunciation Dictionary; Cruttenden, Gimson's
  Pronunciation of English) and connected-speech rules (word-final /t d/ between consonants left out, word-final /t/
  glottalised before a consonant, /n/ assimilated before bilabials and velars, /ð/ of a function word left out after
  /s z t d/ as in « what's the »);
- C2 human natives: C1 plus every realization produced by at least three of the England natives (leave-one-out when
  one of them is scored);
- C3 Phonon: C0 plus the C1 alternatives the recognizer chooses on at least two of the four British Phonon voices
  reading the paragraph (`phonon_paragraph.py`), at normal and at slow speed. This is the reference the app has for
  every sentence, so C3 tests whether a synthetic native voice can stand in for human natives.

Truth: a unit is a real error when the judges' realization is none of C2's spellings (not something natives say).
Measures, per recognizer and expected reading: England natives' units flagged at the threshold that finds half of the
French learners' real errors (false alarms), AUC on the learners' units, and agreement of Phonon's reductions with the
human natives' majority (Cohen's kappa over units with an alternative).

### 6.3 Extrinsic: detection on the live test set (H2)

The app's full verdict (comparison to four British voices + scoring head) is run with each recognizer through the
app's own code (`app-bench`). For each candidate, the scoring head is retrained on that recognizer's outputs (same
simulated errors, `head` speakers + Phonon voices), so a recognizer is never judged with a head trained for another.
Metric: learner sounds flagged per sentence at fixed native false-alarm rates (0.05, 0.1, 0.2 red sounds per
sentence), with a bootstrap over takes and speakers; the curve over false-alarm rates is reported, not one point.
No word-level annotation is needed: the native's takes fix the false-alarm rate, the learner's are counted at it.

On the Speech Accent Archive, the same matched-false-alarm detection is run with the head alone (no reference voices
exist for its paragraph): UK English natives fix the false-alarm rate, French L1 speakers are counted at it; with
about 14 + 17 speakers instead of 1 + 1.

*What this metric cannot show.* Counting the learner's flags at the native's false-alarm rate does not tell a true
from a false flag on the learner: a model that reacts to a male voice, a microphone or a room flags more without
detecting more. With one native and one learner, nothing here generalises. Three remedies, in order of cost: (1) acted
errors by several speakers (§6.2, labels by construction), (2) the live bench's speaker judgements of each verdict
(« Juste / Partiel / Faux »), (3) a small multi-speaker test set double-annotated per §8 (5-8 Southern British natives,
10-15 French learners from A2 to C1, sentences targeting /θ ð/, /h/, /ɪ iː/, /ʊ uː/, /æ/, non-rhotic /ɜː/, /əʊ/, weak
forms), to be released under CC BY 4.0. Detection is then reported as phone-level F1, MCC and DET curves.

For comparability with the literature, the same models are also scored on speechocean762 (Zhang et al. 2021, canonical
scoring with an American target, where a British model is expected to lose) and on L2-ARCTIC's perceived phones
(Zhao et al. 2018), which measure recognition fidelity, not the target.

Baselines in every table: the base model; GBPhone (Huckvale 2025); KoelLabs/xlsr-english-01 (Metzger et al. 2026a);
ZIPA-large; PhoneticXEUS (Bharadwaj et al. 2026); POWSM. Several were already measured with the app's verdict on the
live takes (the application's `research/pronunciation-bench`, 2026-12-11).

### 6.4 Cost

Model size and WebGPU time per sentence in the browser, for the 4-bit export of the retained model.

### 6.5 Statistics

Speaker- and take-level bootstrap (1 000 resamples) for every difference; Holm correction across the strategies of §4
for H2; 3 seeds for finalists. Effect sizes are reported with their intervals, never p-values alone.

## 7. Quantization (after the science)

The retained model is exported to ONNX and quantized to 4 bits (MatMulNBits, block 32, as the app's current model).
The loss from quantization is measured separately, on both the base and the retained model, with the protocol of §6.
Mixed precision is tested as well: the layers most likely to be fragile in low bit-width (the feature projection,
whose gradients dominated the fine-tuning spikes, the first blocks and the output layer) kept in 8 bits or fp16, the
rest in 4 bits; and a short quantization-aware fine-tuning if post-training quantization loses (4-bit QAT for speech:
Ding et al. 2022; learned per-layer mixed precision for wav2vec 2.0 and HuBERT: Xu et al. 2025).

## 8. Annotation protocol (when annotation is used)

Round 1 needs no annotation (§3.3, §6.2-6.3). When phone-level annotation is collected later:

- **Scheme.** For each expected phone: correct, substituted (with the phone heard, British target), deleted, or
  distorted; inserted phones between expected ones (the L2-ARCTIC tag set, Zhao et al. 2018, with a British target).
- **Tool and blinding.** Praat TextGrids pre-filled by forced alignment; annotators never see a model's verdict.
- **Agreement.** 20 % of the takes double-annotated; Cohen's κ per phone class (Cohen 1960; Krippendorff's α for more than two annotators, Krippendorff 2018); disagreements
  adjudicated by a third annotator; κ reported with the data.
- **Selection.** Active selection: annotate first the sounds on which the candidate recognizers disagree, where a
  label changes a conclusion.

## 9. Threats to validity

- **Small test set.** One native and one learner so far; more speakers are being recorded (bench site). Results are
  reported per speaker.
- **Levels calibrated on the test set.** The app's levels were set on the same native takes that measure them. For
  any published claim, levels are re-set on `head` speakers and Phonon voices only, and the live takes are used once.
- **G2P labels.** Dictionary readings are not transcriptions (§3.3).
- **TTS in the head's data.** The Phonon voices are synthetic; an ablation without them is reported.
- **One target accent.** Southern English; nothing is claimed for other British accents.

## 10. Reproducibility and release

- Every step runs in Docker with fixed seeds; each run writes its configuration, log and checkpoints.
- Released when results support it: code, labels for public corpora (CC BY-SA corpus labels under the same licence),
  model weights and ONNX exports on Hugging Face with a model card (data, licences, intended use, limits), this
  methodology and the results; arXiv if the findings are of general interest.
- Never released without explicit written consent: personal recordings (the live takes) and anything derived from
  them that could identify a voice.

## References

- Ardila, R., Branson, M., Davis, K., et al. (2020). Common Voice: A Massively-Multilingual Speech Corpus. LREC 2020, 4218-4222. arXiv:1912.06670.
- Baevski, A., Zhou, Y., Mohamed, A., Auli, M. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. NeurIPS 33. arXiv:2006.11477.
- Bisani, M., Ney, H. (2004). Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation. ICASSP 2004, I-409-412. doi:10.1109/ICASSP.2004.1326009.
- Cao, X., Fan, Z., Svendsen, T., Salvi, G. (2026). Segmentation-free Goodness of Pronunciation. IEEE Transactions on Audio, Speech and Language Processing 34, 796-807. doi:10.1109/TASLPRO.2026.3654852. arXiv:2507.16838. (Earlier version: A Framework for Phoneme-Level Pronunciation Assessment Using CTC, Interspeech 2024, 302-306.)
- Chang, H.-J., Yang, S.-w., Lee, H.-y. (2022). DistilHuBERT: Speech Representation Learning by Layer-wise Distillation of Hidden-unit BERT. ICASSP 2022. arXiv:2110.01900.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological Measurement 20(1), 37-46. doi:10.1177/001316446002000104.
- Conneau, A., Baevski, A., Collobert, R., Mohamed, A., Auli, M. (2021). Unsupervised Cross-lingual Representation Learning for Speech Recognition. Interspeech 2021. doi:10.21437/Interspeech.2021-329.
- Demirsahin, I., Kjartansson, O., Gutkin, A., Rivera, C. (2020). Open-source Multi-speaker Corpora of the English Accents in the British Isles. LREC 2020, 6532-6541.
- Bharadwaj, S., Li, C.-J., Choi, K., et al. (2026). An Empirical Recipe for Universal Phone Recognition. Interspeech 2026 (accepted). arXiv:2603.29042.
- Ding, S., Meadowlark, P., He, Y., et al. (2022). 4-bit Conformer with Native Quantization Aware Training for Speech Recognition. Interspeech 2022. arXiv:2203.15952.
- Glocker, K., Herygers, A., Georges, M. (2023). Allophant: Cross-lingual Phoneme Recognition with Articulatory Attributes. Interspeech 2023, 2258-2262. arXiv:2306.04306.
- Geng, H., Yang, L., Chen, X., et al. (2026). Beyond Acoustic Sparsity and Linguistic Bias: A Prompt-Free Paradigm for Mispronunciation Detection and Diagnosis. arXiv:2604.22133 (preprint).
- Gong, Y., Chen, Z., Chu, I.-H., Chang, P., Glass, J. (2022). Transformer-Based Multi-Aspect Multi-Granularity Non-Native English Speaker Pronunciation Assessment. ICASSP 2022, 7262-7266. doi:10.1109/ICASSP43922.2022.9746743.
- Choi, K., Yeo, E., Chang, K., Watanabe, S., Mortensen, D. R. (2025). Leveraging Allophony in Self-Supervised Speech Models for Atypical Pronunciation Assessment. NAACL 2025. arXiv:2502.07029.
- Huckvale, M. (2025). GBPhone: British English Phone Recognizer. Hugging Face, mhuckvale/GBPhone. doi:10.57967/hf/4818.
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Houlsby, N., Giurgiu, A., Jastrzebski, S., et al. (2019). Parameter-Efficient Transfer Learning for NLP. ICML 2019, PMLR 97, 2790-2799.
- Howard, J., Ruder, S. (2018). Universal Language Model Fine-tuning for Text Classification. ACL 2018, 328-339. doi:10.18653/v1/P18-1031.
- Hu, E. J., Shen, Y., Wallis, P., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685.
- Chebotar, Y., Waters, A. (2016). Distilling Knowledge from Ensembles of Neural Networks for Speech Recognition. Interspeech 2016, 3439-3443. doi:10.21437/Interspeech.2016-1190.
- Gao, Y., Parcollet, T., Lane, N. (2020). Distilling Knowledge from Ensembles of Acoustic Models for Joint CTC-Attention End-to-End Speech Recognition. arXiv:2005.09310.
- Kurata, G., Audhkhasi, K. (2019). Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation. Interspeech 2019. arXiv:1904.08311.
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS 114(13), 3521-3526. doi:10.1073/pnas.1611835114.
- Korzekwa, D., Lorenzo-Trueba, J., Drugman, T., Kostek, B. (2022). Computer-assisted pronunciation training - Speech synthesis is almost all you need. Speech Communication 142, 22-33. doi:10.1016/j.specom.2022.06.003.
- Kornblith, S., Norouzi, M., Lee, H., Hinton, G. (2019). Similarity of Neural Network Representations Revisited. ICML 2019, PMLR 97, 3519-3529.
- Krippendorff, K. (2018). Content Analysis: An Introduction to Its Methodology, 4th ed. SAGE.
- Kumar, A., Raghunathan, A., Jones, R., Ma, T., Liang, P. (2022). Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. ICLR 2022. arXiv:2202.10054.
- Lee, A., Glass, J. (2012). A comparison-based approach to mispronunciation detection. IEEE SLT 2012, 382-387. doi:10.1109/SLT.2012.6424254.
- Lee, J., Watanabe, S. (2021). Intermediate Loss Regularization for CTC-based Speech Recognition. ICASSP 2021. arXiv:2102.03216.
- Li, X., Grandvalet, Y., Davoine, F. (2018). Explicit Inductive Bias for Transfer Learning with Convolutional Networks. ICML 2018, PMLR 80, 2825-2834.
- Menzel, W., Atwell, E., Bonaventura, P., et al. (2000). The ISLE Corpus of Non-Native Spoken English. LREC 2000.
- Metzger, A., Srivastava, A., Mukhamedvaleev, R. (2026a). Scaling Human and G2P Supervision for Robust Phonetic Transcription. Interspeech 2026, 575-580. arXiv:2606.16019.
- Metzger, A., Srivastava, A., Mukhamedvaleev, R., et al. (2026b). Connecting the Dots: Enduring Performance Gaps in ASR Systems Between Standard and Minority English Varieties. IEEE SLT 2026 (accepted). arXiv:2610.17761.
- Nozaki, J., Komatsu, T. (2021). Relaxing the Conditional Independence Assumption of CTC-based ASR by Conditioning on Intermediate Predictions. Interspeech 2021. arXiv:2104.02724.
- Park, D. S., Chan, W., Zhang, Y., et al. (2019). SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. Interspeech 2019, 2613-2617. doi:10.21437/Interspeech.2019-2680.
- Pasad, A., Chou, J.-C., Livescu, K. (2021). Layer-wise Analysis of a Self-supervised Speech Representation Model. ASRU 2021, 914-921. doi:10.1109/ASRU51503.2021.9688093.
- Pasad, A., Shi, B., Livescu, K. (2023). Comparative Layer-wise Analysis of Self-supervised Speech Models. ICASSP 2023. doi:10.1109/ICASSP49357.2023.10096149.
- Peng, Y., Sudo, Y., Muhammad, S., et al. (2023). DPHuBERT: Joint Distillation and Pruning of Self-Supervised Speech Models. Interspeech 2023. arXiv:2305.17651.
- Sanabria, R., Bogoychev, N., Markl, N., et al. (2023). The Edinburgh International Accents of English Corpus: Towards the Democratization of English ASR. ICASSP 2023. arXiv:2303.18110.
- Shahin, M., Epps, J., Ahmed, B. (2025). Phonological-level wav2vec2-based mispronunciation detection and diagnosis. Speech Communication 173, 103249. doi:10.1016/j.specom.2025.103249.
- Strik, H., Truong, K., de Wet, F., Cucchiarini, C. (2007). Comparing classifiers for pronunciation error detection. Interspeech 2007, 1837-1840. doi:10.21437/Interspeech.2007-512.
- Takashima, R., Li, S., Kawai, H. (2019). Investigation of Sequence-level Knowledge Distillation Methods for CTC Acoustic Models. ICASSP 2019, 6156-6160. doi:10.1109/ICASSP.2019.8682671.
- Tortel, A. (2008). ANGLISH. Une base de données comparatives de l'anglais lu, répété et parlé en L1 & L2. TIPA 27, 111-122. doi:10.4000/tipa.321.
- Tits, N., Bhatnagar, P., Dutoit, T. (2024). TIPAA-SSL: Text Independent Phone-to-Audio Alignment based on Self-Supervised Learning and Knowledge Transfer. arXiv:2405.02124.
- Weinberger, S. H., Kunath, S. A. (2011). The Speech Accent Archive: towards a typology of English accents. In Corpus-based Studies in Language Use, Language Learning, and Language Documentation, Brill/Rodopi, 265-281. doi:10.1163/9789401206884_014.
- Vidal, J., Riera, P., Ferrer, L. (2023). Mispronunciation detection using self-supervised speech representations. SLaTE 2023, 71-75. doi:10.21437/SLaTE.2023-15.
- Xu, H., Li, Z., Jin, Z., et al. (2025). Effective and Efficient Mixed Precision Quantization of Speech Foundation Models. ICASSP 2025. arXiv:2501.03643.
- Wortsman, M., Ilharco, G., Kim, J. W., et al. (2022). Robust fine-tuning of zero-shot models. CVPR 2022, 7959-7971. arXiv:2109.01903.
- Xu, Q., Baevski, A., Auli, M. (2022). Simple and Effective Zero-shot Cross-lingual Phoneme Recognition. Interspeech 2022, 2113-2117. doi:10.21437/Interspeech.2022-60.
- Yang, S.-w., Chi, P.-H., Chuang, Y.-S., et al. (2021). SUPERB: Speech processing Universal PERformance Benchmark. Interspeech 2021. arXiv:2105.01051.
- Yao, Z., Kang, W., Yang, X., et al. (2025). CR-CTC: Consistency Regularization on CTC for Improved Speech Recognition. ICLR 2025. arXiv:2410.05101.
- Yamagishi, J., Veaux, C., MacDonald, K. (2019). CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92). University of Edinburgh. doi:10.7488/ds/2645.
- Yang, M., Hirschi, K., Looney, S. D., Kang, O., Hansen, J. H. L. (2022). Improving Mispronunciation Detection with Wav2vec2-based Momentum Pseudo-Labeling for Accentedness and Intelligibility Assessment. Interspeech 2022, 4481-4485. doi:10.21437/Interspeech.2022-11039.
- Zeyer, A., Schlüter, R., Ney, H. (2021). Why does CTC result in peaky behavior? arXiv:2105.14849 (preprint).
- Zhang, D. Y., Ganesan, S., Campbell, S., Korzekwa, D. (2022). L2-GEN: A Neural Phoneme Paraphrasing Approach to L2 Speech Synthesis for Mispronunciation Diagnosis. Interspeech 2022, 4317-4321. doi:10.21437/Interspeech.2022-209.
- Zhang, J., Zhang, Z., Wang, Y., et al. (2021). speechocean762: An Open-Source Non-Native English Speech Corpus for Pronunciation Assessment. Interspeech 2021, 3710-3714. doi:10.21437/Interspeech.2021-1259.
- Zhang, Z., Wang, Y., Yang, J. (2022). End-to-end Mispronunciation Detection with Simulated Error Distance. Interspeech 2022, 4327-4331. doi:10.21437/Interspeech.2022-870.
- Zhu, J., Samir, F., Chodroff, E., et al. (2025). ZIPA: A family of efficient models for multilingual phone recognition. ACL 2025. arXiv:2505.23170.
- Zhao, G., Sonsaat, S., Silpachai, A., et al. (2018). L2-ARCTIC: A Non-native English Speech Corpus. Interspeech 2018, 2783-2787. doi:10.21437/Interspeech.2018-1110.

- Li, X., Dalmia, S., Li, J., Lee, M., et al. (2020). Universal Phone Recognition with a Multilingual Allophone System. ICASSP 2020. arXiv:2002.11800.
- Mortensen, D. R., Li, X., Littell, P., Michaud, A., et al. (2020). AlloVera: A Multilingual Allophone Database. LREC 2020, 5329-5336. arXiv:2004.08031.
- Mortensen, D. R., Littell, P., Bharadwaj, A., Goyal, K., et al. (2016). PanPhon: A Resource for Mapping IPA Segments to Articulatory Feature Vectors. COLING 2016, 3475-3484.
- Bharadwaj, S., Li, C.-J., Kim, Y., Choi, K., et al. (2026). PRiSM: Benchmarking Phone Realization in Speech Models. ACL 2026. arXiv:2601.14046.
- Taguchi, C., Sakai, Y., Haghani, P., Chiang, D. (2023). Universal Automatic Phonetic Transcription into the International Phonetic Alphabet. Interspeech 2023, 2548-2552. doi:10.21437/Interspeech.2023-2584. arXiv:2308.03917.
- Ye, Z., Lian, J., Gupta, A., Zhou, X., …, Anumanchipalli, G. (2025). LCS-CTC: Leveraging Soft Alignments to Enhance Phonetic Transcription Robustness. ASRU 2025. arXiv:2508.03937.
- Tanner, J., Sonderegger, M., Stuart-Smith, J., Kendall, T., Mielke, J. (2026). wav2VOT: Automatic estimation of voice onset time, closure duration, and burst realisation with wav2vec2. Interspeech 2026 (accepted). arXiv:2606.28857.
- Zhao, G., Sonsaat, S., Silpachai, A., Lucic, I., Chukharev-Hudilainen, E., Levis, J., Gutierrez-Osuna, R. (2018). L2-ARCTIC: A Non-native English Speech Corpus. Interspeech 2018, 2783-2787.

## Deviations

- **2026-12-11, S1 recipe.** S1 as written (lr 3e-5, time masking 0.05, LayerDrop 0.05) diverged within its first
  epoch, and again at lr 1e-5 in its second. Diagnostics (`RESULTS.md`): a linear probe (output layer only) trains
  stably on the same labels; full fine-tuning without time masking and LayerDrop at lr 5e-6 is stable (`d2-noaug-5e-6`).
  The reference for every other strategy is therefore full fine-tuning without augmentation at lr 5e-6, 3 epochs;
  S2-S7 are run with the same settings so that only the strategy differs. The diverged runs are kept in the results.
- **2026-12-11, training and validation code fixed after an external review** (`finetune.py`, `analyse.py`):
  validation decoded each utterance over its batch's padding frames as well (now truncated to its own frames, and run
  in fp32); the warm-up overshot its peak by up to 11 %; buckets were identical every epoch (now jittered ±10 %);
  gradient spikes were logged one step in twenty (now every step); the CTC loss was a per-utterance mean, weighting the
  phones of short utterances more (now a token-level mean); L2-SP also pulled the output layer, which carries the
  label convention to be moved (now backbone only, `--l2sp-head` separate); with gradual unfreezing the lower blocks
  opened only as the learning rate decayed to zero (the peak is now held until every block is open); the CKA compared a
  studio corpus with home recordings (now native vs learner live takes of the same sentences, with a channel control).
  Every round-1 run is repeated with the fixed code (`grid_round1.sh`, runs `r1-*`); the earlier runs stay in
  `runs/` as pre-fix records and are not compared with the new ones.
- **2026-12-12, training precision.** A control in fp32 (`r1-full-fp32`) against the same run in bf16 with the same
  batches (`r1-full-bf16-b100`) showed that bf16 autocast training, not the strategy, the learning rate or the
  augmentation, causes the collapse of every full fine-tuning in round 1 (RESULTS.md « Settled »). All training is
  fp32 from now on; the earlier deviation (S1 recipe) is reinterpreted accordingly.
- **2026-12-11, S8 added** (L1-preserving replay), suggested by the same review; the hypothesis it tests is H3.
- **2026-12-11/12 night, after an adversarial review of the evaluation code** (all fixed before the numbers were
  reported again): segments of one unit (diphthongs, affricates) were scored as separate positions sharing one score
  (now unit level); a single pooled AUC could be won by ranking speakers or phone types (now also the mean
  per-speaker and the phone-stratified AUC, the latter the primary detection metric); intervals were two-sided 90 %
  from 1000 resamples (now 95 % from 2000); the connected-speech truth contained the knowledge rules it was meant to
  judge (now human natives only, the human-native reading reported as an oracle); the aspiration AUC pooled two groups
  that differ in aspiration and recording (now within groups); L2-ARCTIC comparisons now use the utterances every
  recognizer scored and drop positions heard as wrong for at least 75 % of learners (a reference mismatch rather than
  an error); a failed alignment scored as perfect (now unscored); MixGoP is seeded and leaves sparse phones unscored.
- **2026-12-12, KoelLabs xlsr-english-01 is excluded from L2-ARCTIC**: its training data include L2-ARCTIC's human
  transcriptions (model card); its L2-ARCTIC AUC (0.94) is contamination. The Speech Accent Archive is not among
  the training corpora its model card lists (TIMIT, Buckeye, L2-ARCTIC, EpaDB, Speechocean762, DoReCo, PSST), but
  the same group distributes an Archive-derived dataset (`KoelLabs/speech-accent-context`), so development use
  cannot be excluded (review, 2026-12-12). Against it: its PER against the Archive's judges is no better than the
  base's (England 21.3 % against 20.1 %), which training on these transcriptions would have lowered.
- **2026-12-12, round 2 cut**: with the stricter metric, adapting the backbone loses within-phone detection and replay
  only reduces the loss; round 2 keeps its question (French against multilingual replay, 20 %) and drops the 40 %
  shares, the LP-FT replay variants, SpecAugment, CR-CTC and the fp16 control, to make room for round 5.
- **2026-12-12, held-out L2-ARCTIC evaluation fixed before any number was read**: `run.sh` did not pass
  `L2A_SPEAKERS` into the container, so a « held-out » run scored all 24 learners and overwrote the full table.
  `run.sh` now passes it (and `OUT_TAG`, which keeps evaluations of different model sets in separate files).
  No result had been reported from such a run.
- **2026-12-12, round 6 added** (§4.6): seed replication of the round-5 comparison.
- **2026-12-12, round 3's layer-weighted probes repeated**: their mixing weights started at softmax ≈ 1 on the last
  layer (logit 12, the others 0), where the other layers get almost no gradient, and Adam at the head's learning
  rate moves a logit by about 1e-4 per step: the trained weights were still one-hot on the last layer, so the
  first runs (`f1-lw-head`, `f1-lw-head-l2a`) are plain probes trained for 5 epochs. Repeated as `f1-lw2-*` with
  SUPERB's uniform initialisation and a mixing learning rate 100 × the head's (`queue_morning.sh`).
- **2026-12-12, rounds 7 and 8 added** (§4.7, §4.8), both written down before their first run.
- **2026-12-12, round 9 failed its criterion, round 10 not run**: the frame-level fusion (log-linear, as written)
  fell below base-broad; an arithmetic variant, added afterwards, did worse. Round 10 was conditional on round 9.
- **2026-12-12, second adversarial review** (after rounds 7-8): `l2a_posterior.py` crashed at its write since the
  OUT_TAG change (operator precedence; no reported number came from such a run; fixed, the night's L2-ARCTIC
  evaluations rerun); the doubtful-position filter of a held-out evaluation now uses the training learners'
  labels only; round 7 reports each held-out learner's gain and a sign test (six speakers under-cover a
  percentile bootstrap); the headline Speech Accent Archive comparisons get a two-way bootstrap over learners
  and words, and round 8's choice of components is checked by choosing on one half of the learners and testing
  on the other (`saa_compare.py`). Round 8 chose its pair on the test set itself; its §4.8 « written down before
  the first run » does not remove that selection.
- **2026-12-12, third adversarial review: the test paragraph was in the training data.** OpenSLR 83's Southern English
  sentences contain near-verbatim pieces of the Speech Accent Archive's paragraph (144 training, 24 validation, 60 head
  utterances); native_prepare.py guarded VCTK only. Every Archive result of a recognizer fine-tuned here on British
  speech is suspended; §4.23 reruns them. Validation sentences were also read in training (633 of 724): the British PERs
  of rounds 1-6 and tests A-D are not text-held-out.
- **2026-12-12, scoring convention.** Posterior scores kept « a » and « æ » apart while the truth merges them; from now
  on posteriors are merged by broad phone for every recognizer (UNMERGED=1 reproduces the older numbers). The operating
  point published at 13:20 was an artefact of it.
- **2026-12-12, rounds S and W stopped before any result**, replaced by round K.
- **2026-12-12, 20:47, one seed per recipe for round K's sizes** (1.5, 2.8, 5.5 and 19.6 h, two planned). Decision of the owner,
  for time: repeating runs costs more than it teaches here. Taken once the three seeds at 10.9 h were trained and two of
  them read, before any other size was read. P4's slopes therefore rest on one run per size (three at 10.9 h), their
  intervals do not carry the variance of training, and P4 is reported as indicative.
- **2026-12-12, two controls added to round K** (§4.25), after two readers' objections to P1.
- **2026-12-14, §4.71's truth rule corrected after its first reading**: 18 of its 20 positives were « her » and « him » read in
  their weak form (the speaker's [h] is the word's own), and an [h] aligned in place of the previous word's last sound was missed.
  The corrected rule (`check-inserted-real.ts`, `TRUTH=strict`) leaves out words whose dictionary form starts with /h/ and opens
  the window after the last identically transcribed sound. Both readings are reported; the detector and its margin are unchanged.
- **2026-12-14, §4.48 Step 2 not done; paper 2 after its third review.** Step 2 (public checkpoints trained on L2-ARCTIC's usual
  split, run with their authors' code) was planned and not done; paper 2 re-scores only the one released hypothesis file and the
  re-implemented retrieval system, and says so in its Limitations. After the third review (no new model, descriptive re-analysis of
  stored outputs): the key paired differences recomputed with 10 000 joint resamplings (`paper_f1/f1_key.py`, gpuq q0117), with
  Bonferroni intervals over m = 54 entries; MCC over canonical places (defined in §4.64 before its numbers) is adopted as the
  paper's primary figure; two normalized expected costs over places (NEC_b, and NEC_2 after Vidal et al.) were computed afterwards
  as a check, are labelled as such, and NEC_b does not separate the released hypotheses from the no-audio outputs.
- **2026-12-14, paper 1 after its third review: descriptive re-analyses after every result was known, no new run** (`paper/referee_eval.py`,
  GPU, q0120 → `paper/results/referee.json`): per-speaker gains with exact sign tests; the partner's λ chosen on the 24 L2-ARCTIC
  learners (best point AUC in steps of 0.05; the mean of the two seeds for a two-seed labelling) and applied unchanged to the 972;
  the label-only control's two seeds pooled, seed resampled; the main comparisons on consonants and without the one unit whose en-us
  reading differs; six contrasts declared primary after the fact (neutral − base and synth − neutral on L2-ARCTIC; base+TIMIT − base,
  base+head − base, and the hand − dictionary pair for seeds 0 and 1 on the 972), with bootstrap p and Holm. The partners table now
  uses the six held-out learners, the oracle thresholds moved to an appendix, and the base's F1 on the standard test speakers was added.
- **2026-12-15, §4.73 and §4.76 as run.** §4.73 says « the 16 settings of saa/windows.json »: the file holds 8 (layer ranges
  1-8, 9-16, 17-24, 1-24 × widths 3 and 12); the selection was made among those 8, as the protocol's rule says otherwise. §4.76's
  stopping rule fired at its first validation (step 100, PER 0.1172 ≤ 0.12646): its starting point, `k-head-cl11-s0`, was already
  at 0.12653, so the « stopped free run » is the output-layer-only run plus 100 steps of full fine-tuning; it is read as written.
