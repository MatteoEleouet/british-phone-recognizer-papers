# Where every number of the merged paper comes from

Written by `make_tables.py`; do not edit. `results/p1/` is a copy of `paper/results/` (the fine-tuning and second-opinion study), `results/mech/` of `paper_mech/results/` (the mechanism study); `results/saa/` holds
copies of the bench's `precomputed/saa/` files of METHODOLOGY.md §4.72-4.79 (build.sh); `results/analyses.json` is written by
`analyses_eval.py` on the GPU queue. Keys `mech.*` are the mechanism study's own; keys `tn.*` belong to §4.72-4.79 and print
PENDING until their file exists. « Seeds »: training runs behind the number.

## Values

| Key | Value | Source | Seeds |
|---|---|---|---|
| `an.cross.d-h` | 2.7 | results/analyses.json, written, cross-table / base -> dictionary labels, seed 0 / D -> H over D -> * | 1 |
| `an.cross.h-d` | 36.7 | results/analyses.json, written, cross-table / base -> dictionary labels, seed 0 / H -> D over H -> * | 1 |
| `an.examples.pool` | 22 061 | results/analyses.json, examples, pool |  |
| `an.nat.natives` | 14 | results/analyses.json, natives / natives |  |
| `an.nat.prods` | 2 408 | results/analyses.json, natives / native productions |  |
| `an.nat5.c.b+timit-base` | -0.1 [-1.4, +1.2] | results/analyses.json, natives / correct productions flagged / base + TIMIT recognizer - base / at 5 % |  |
| `an.nat5.c.base` | 6.1 [5.0, 7.7] | results/analyses.json, natives / correct productions flagged / base / at 5 % |  |
| `an.nat5.c.contra-base` | +6.1 [+4.6, +7.2] | results/analyses.json, natives / correct productions flagged / contradictions - base / at 5 % |  |
| `an.nat5.c.dict-base` | +5.2 [+4.0, +6.0] | results/analyses.json, natives / correct productions flagged / dictionary labels - base / at 5 % |  |
| `an.nat5.e.b+timit-base` | +0.6 [-3.8, +4.0] | results/analyses.json, natives / errors flagged / base + TIMIT recognizer - base / at 5 % |  |
| `an.nat5.e.base` | 43.3 [38.0, 49.4] | results/analyses.json, natives / errors flagged / base / at 5 % |  |
| `an.nat5.e.contra-base` | +15.5 [+11.8, +17.7] | results/analyses.json, natives / errors flagged / contradictions - base / at 5 % |  |
| `an.nat5.e.dict-base` | +5.5 [+1.2, +8.4] | results/analyses.json, natives / errors flagged / dictionary labels - base / at 5 % |  |
| `an.new.all.sub.dict-base` | -0.037 [-0.051, -0.022] | results/analyses.json, classes / new learners / all / substitutions / minus / dictionary labels - base | 3 |
| `an.new.h.dict-base` | -0.112 [-0.154, -0.073] | results/analyses.json, classes / new learners / h / all errors / minus / dictionary labels - base | 3 |
| `an.new.oc.dict-base` | -0.037 [-0.053, -0.022] | results/analyses.json, classes / new learners / other consonants / all errors / minus / dictionary labels - base | 3 |
| `an.new.v.dict-base` | -0.028 [-0.051, -0.007] | results/analyses.json, classes / new learners / vowels / all errors / minus / dictionary labels - base | 3 |
| `an.w.all.base.d` | 47.7 | results/analyses.json, written / all / base / dictionary phone |  |
| `an.w.all.dict.d` | 63.0 | results/analyses.json, written / all / dictionary labels / dictionary phone |  |
| `an.w.all.dict.d-base` | +15.3 [+12.2, +18.6] | results/analyses.json, written / all / dictionary labels / dictionary phone, minus base |  |
| `an.w.all.dict.h-base` | -12.9 [-16.3, -10.1] | results/analyses.json, written / all / dictionary labels / phone heard, minus base |  |
| `an.w.all.td.d` | 66.8 | results/analyses.json, written / all / TIMIT audio, dictionary labels / dictionary phone |  |
| `an.w.all.th.d` | 42.7 | results/analyses.json, written / all / TIMIT audio, hand labels / dictionary phone |  |
| `archive.reliable` | 181 | results/p1/test_counts.json, archive / reliable units |  |
| `archive.units` | 219 | results/p1/test_counts.json, archive / units |  |
| `as.dict.diff` | +5.3 [+3.1, +7.8] | results/saa/assimilation.json, 972 learners / delta / dictionary labels / non-English - English | 3 |
| `as.n.eng` | 21 031 | results/saa/assimilation.json, 972 learners / errors / English |  |
| `as.n.flap` | 318 | results/saa/assimilation.json, heard phones, non-English (counts) / 972 learners / ɾ |  |
| `as.n.glottal` | 126 | results/saa/assimilation.json, heard phones, non-English (counts) / 972 learners / ʔ |  |
| `as.n.non` | 2 538 | results/saa/assimilation.json, 972 learners / errors / non-English |  |
| `as.n.o` | 1 117 | results/saa/assimilation.json, heard phones, non-English (counts) / 972 learners / o |  |
| `as.p1` | holds | results/saa/assimilation.json, predictions / 1 / verdict |  |
| `as.p3` | holds | results/saa/assimilation.json, predictions / 3 / verdict |  |
| `as.ph.base.eng` | 48.4 | results/saa/assimilation.json, post hoc / share / base / English |  |
| `as.ph.base.non` | 62.3 | results/saa/assimilation.json, post hoc / share / base / non-English without o, oʊ, ɾ, ʔ |  |
| `as.ph.dict.diff` | -7.3 [-10.2, -4.1] | results/saa/assimilation.json, post hoc / delta / dictionary labels / non-English without o, oʊ, ɾ, ʔ - English | 3 |
| `as.ph.n` | 977 | results/saa/assimilation.json, post hoc / errors / non-English without o, oʊ, ɾ, ʔ |  |
| `asr-base.l2a` | -0.046 [-0.064, -0.029] | results/p1/core.json, comparisons / ASR encoder, wide 25 % - base / AUC L2-ARCTIC | 3 vs 1 |
| `asr.per` | 4.9 | results/p1/training_logs.json, l-asr-s0, l-asr-s1, l-asr-s2 / best_val_per, mean | 3 |
| `asr.seeds.word` | three | results/p1/core.json, arms / ASR encoder, wide 25 % / runs |  |
| `base.per` | 19.6 | results/p1/training_logs.json, k-head-cl11-s0, epoch 0 (the base model) / val_per | 1 |
| `dec.base.native` | 20.1 | results/p1/extra.json, decoded / base / England PER | 1 |
| `dec.neutral.native` | 15.1 | results/p1/extra.json, decoded / neutral / England PER | 3 |
| `dev.half-wide` | +0.002 [-0.007, +0.011] | results/p1/dev-vs-k-wide-cl11-s0.json, l-wide25-half-s0 / minus k-wide-cl11-s0 | 1 vs 1 |
| `dev.most-wide` | +0.000 [-0.008, +0.008] | results/p1/dev-vs-k-wide-cl11-s0.json, l-wide25-most-s0 / minus k-wide-cl11-s0 | 1 vs 1 |
| `dev.neutral-base` | -0.011 [-0.033, +0.011] | results/p1/dev.json, k-neutral-cl11-s0 / minus base | 1 |
| `dev.synth-base` | -0.013 [-0.035, +0.007] | results/p1/dev.json, k-synth-cl11-s0 / minus base | 1 |
| `dose.wide` | 5.2 | results/p1/corpus_counts.json, wide-cl11 labels changed / share |  |
| `dose.wide25` | 14.5 | results/p1/corpus_counts.json, wide25-cl11 labels changed / share |  |
| `en.entropy` | 0.30 | results/p1/entropy.json, training / chosen epoch / frame_entropy | 1 |
| `en.l2.ent-base` | -0.066 [-0.085, -0.048] | results/p1/entropy.json, minus / L2-ARCTIC (24) / paper's score / entropy - base | 1 |
| `en.neutral.entropy` | 0.07 | results/p1/training_logs.json, k-neutral-cl11-s0, chosen epoch / frame_entropy | 1 |
| `en.new.ent-base` | -0.071 [-0.089, -0.052] | results/p1/entropy.json, minus / new learners / paper's score / entropy - base | 1 |
| `en.new.ent-neutral` | -0.037 [-0.050, -0.022] | results/p1/entropy.json, minus / new learners / paper's score / entropy - dictionary | 1 vs 3 |
| `en.new.expected-base` | +15.3 [+12.1, +18.7] | results/p1/entropy.json, written / entropy / expected / minus base | 1 |
| `en.new.expected-neutral` | +0.0 [-0.8, +0.7] | results/p1/entropy.json, written / entropy / expected / minus dictionary | 1 vs 3 |
| `exit.20` | -0.031 [-0.048, -0.016] | results/p1/RESULTS.md, line 1441: « layer 20, 0.756 (-0.031 [-0.048, -0.016]) » | 1 |
| `exit.22` | -0.006 [-0.011, -0.001] | results/p1/RESULTS.md, line 1440: « layer 22, 0.781 (-0.006 » | 1 |
| `f1.base.f1` | 0.44 | results/p1/f1-protocol.json, base recognizer / usual F1, precision, recall / f1 |  |
| `fig.baseonly.timit` | 11.1 | results/p1/figure_data.json, percentiles / TIMIT / errors in the top fifth of the base, not of the partner | 1 |
| `fig.baseonly.us` | 16.2 | results/p1/figure_data.json, percentiles / American control / errors in the top fifth of the base, not of the partner | 1 |
| `fig.n.dh-d` | 1988 | results/p1/figure_data.json, pairs / ð d / errors |  |
| `fig.n.ih-iy` | 1765 | results/p1/figure_data.json, pairs / ɪ i / errors |  |
| `fig.n.th-t` | 1008 | results/p1/figure_data.json, pairs / θ t / errors |  |
| `fig.n.z-s` | 4986 | results/p1/figure_data.json, pairs / z s / errors |  |
| `fig.only.neutral` | 6.1 | results/p1/figure_data.json, percentiles / fine-tuned / errors in the top fifth of the partner, not of the base | 1 |
| `fig.only.timit` | 11.8 | results/p1/figure_data.json, percentiles / TIMIT / errors in the top fifth of the partner, not of the base | 1 |
| `fig.only.us` | 8.6 | results/p1/figure_data.json, percentiles / American control / errors in the top fifth of the partner, not of the base | 1 |
| `fig.rho.neutral` | 0.82 | results/p1/figure_data.json, percentiles / fine-tuned / rank correlation over errors | 1 |
| `fig.rho.timit` | 0.68 | results/p1/figure_data.json, percentiles / TIMIT / rank correlation over errors | 1 |
| `hc.heldnew.b+hc-b+head` | -0.009 [-0.025, +0.013] | results/p1/head-ctc.json, minus / L2-ARCTIC, held out, new sentences / paper's score / base + CTC head - base + distilled head | 1 |
| `hc.new.b+hc-b+head` | -0.017 [-0.032, -0.003] | results/p1/head-ctc.json, minus / new learners / paper's score / base + CTC head - base + distilled head | 1 |
| `hc.new.b+hc-b+head.rank` | -0.004 [-0.012, +0.005] | results/p1/head-ctc.json, minus / new learners / ranks averaged / base + CTC head - base + distilled head | 1 |
| `hc.new.b+hc-base` | +0.002 [-0.016, +0.016] | results/p1/head-ctc.json, minus / new learners / paper's score / base + CTC head - base | 1 |
| `hc.new.b+hc-base.rank` | +0.015 [+0.003, +0.022] | results/p1/head-ctc.json, minus / new learners / ranks averaged / base + CTC head - base | 1 |
| `hc.new.expected-base` | -7.1 [-13.3, -0.1] | results/p1/head-ctc.json, written / CTC head / expected / minus base | 1 |
| `hours` | 10.9 | results/p1/METHODOLOGY.md, line 409: « 1.5, 2.8, 5.5 and 10.9 h » |  |
| `human.few.rel` | -0.001 [-0.032, +0.025] | results/p1/extra.json, archive / r11-lpft-l2a-only / reliable / minus base | 1 |
| `human.many.rel` | -0.023 [-0.063, +0.009] | results/p1/extra.json, archive / r12-lpft-human / reliable / minus base | 1 |
| `index.rho` | -0.16 | results/p1/RESULTS.md, line 1427: « Rank correlation of the index with the AUC on L2-ARCTIC: **-0.161** » |  |
| `l2arctic.errors` | 8876 | results/p1/test_counts.json, l2arctic / errors |  |
| `l2arctic.speakers` | 24 | results/p1/test_counts.json, l2arctic / speakers |  |
| `l2other.synth-neutral` | +0.008 [+0.004, +0.012] | results/p1/extra.json, taught, L2-ARCTIC / other consonants / synth - neutral | 3 |
| `l2taught.synth-neutral` | +0.045 [+0.027, +0.064] | results/p1/extra.json, taught, L2-ARCTIC / replaced in training / synth - neutral | 3 |
| `lx.base.non` | 44.4 | results/saa/lexical.json, 972 learners / share / base / non-word |  |
| `lx.base.word` | 55.6 | results/saa/lexical.json, 972 learners / share / base / word-forming |  |
| `lx.contra.diff` | +11.7 [+10.5, +12.9] | results/saa/lexical.json, 972 learners / delta (recognizer - base) / contradictions / non-word - word-forming | 3 |
| `lx.dict.diff` | +5.8 [+4.6, +7.0] | results/saa/lexical.json, 972 learners / delta (recognizer - base) / dictionary labels / non-word - word-forming | 3 |
| `lx.dict.non` | +17.6 [+16.9, +18.4] | results/saa/lexical.json, 972 learners / delta (recognizer - base) / dictionary labels / non-word | 3 |
| `lx.dict.word` | +11.9 [+10.7, +13.0] | results/saa/lexical.json, 972 learners / delta (recognizer - base) / dictionary labels / word-forming | 3 |
| `lx.l2a.dict.diff` | +3.1 [-0.0, +6.3] | results/saa/lexical.json, L2-ARCTIC (24) / delta / dictionary labels / non-word - word-forming | 3 |
| `lx.l2a.th.diff` | -3.6 [-6.3, -1.0] | results/saa/lexical.json, L2-ARCTIC (24) / delta / TIMIT, hand labels / non-word - word-forming | 2 |
| `lx.n.non` | 16 962 | results/saa/lexical.json, 972 learners / errors / non-word |  |
| `lx.n.word` | 6 607 | results/saa/lexical.json, 972 learners / errors / word-forming |  |
| `lx.p1` | holds | results/saa/lexical.json, predictions / 1 / verdict |  |
| `lx.p2` | holds | results/saa/lexical.json, predictions / 2 / verdict |  |
| `lx.sy.base.context` | 6 of 28 | results/saa/lexical.json, SynthAnglish traps / base / context / expected phone written |  |
| `lx.sy.base.neutral` | 1 of 28 | results/saa/lexical.json, SynthAnglish traps / base / neutral / expected phone written |  |
| `lx.sy.dict.context` | 11 of 28 | results/saa/lexical.json, SynthAnglish traps / dictionary labels / context / expected phone written |  |
| `lx.sy.dict.neutral` | 2 of 28 | results/saa/lexical.json, SynthAnglish traps / dictionary labels / neutral / expected phone written |  |
| `lx.td.diff` | +11.2 [+9.9, +12.5] | results/saa/lexical.json, 972 learners / delta (recognizer - base) / TIMIT, dictionary labels / non-word - word-forming | 2 |
| `lx.th.diff` | +8.7 [+7.6, +9.9] | results/saa/lexical.json, 972 learners / delta (recognizer - base) / TIMIT, hand labels / non-word - word-forming | 2 |
| `lx.wp.diff` | +3.5 [+2.1, +5.7] | results/saa/lexical.json, post hoc: non-word - word-forming within canonical-heard pairs / 972 learners, dictionary labels / delta, non-word - word-forming | 3 |
| `lx.wp.holds` | remains | results/saa/lexical.json, post hoc: non-word - word-forming within canonical-heard pairs / 972 learners, dictionary labels / delta, non-word - word-forming / interval above zero / holding zero / below zero |  |
| `lx.wp.n` | 14 913 | results/saa/lexical.json, post hoc: non-word - word-forming within canonical-heard pairs / 972 learners, dictionary labels / errors in those pairs, both classes |  |
| `lx.wp.pairs` | 110 | results/saa/lexical.json, post hoc: non-word - word-forming within canonical-heard pairs / 972 learners, dictionary labels / pairs (in both classes) |  |
| `mech.at.cl-base.l2a` | +0.007 [-0.006, +0.024] | results/mech/attend.json, minus / contradictions, trained with the limit - base / L2-ARCTIC |  |
| `mech.at.cl-base.new` | -0.005 [-0.018, +0.006] | results/mech/attend.json, minus / contradictions, trained with the limit - base / new learners |  |
| `mech.at.cl-c.l2a` | +0.026 [+0.016, +0.038] | results/mech/attend.json, minus / contradictions, trained with the limit - contradictions, free / L2-ARCTIC |  |
| `mech.at.cl-c.new` | -0.000 [-0.014, +0.014] | results/mech/attend.json, minus / contradictions, trained with the limit - contradictions, free / new learners |  |
| `mech.at.cl-lim.l2a` | +0.007 [+0.004, +0.011] | results/mech/attend.json, minus / contradictions, trained with the limit - trained with the limit / L2-ARCTIC |  |
| `mech.at.cl-lim.new` | +0.008 [+0.004, +0.012] | results/mech/attend.json, minus / contradictions, trained with the limit - trained with the limit / new learners |  |
| `mech.at.free-base.l2a` | -0.042 [-0.053, -0.030] | results/mech/attend.json, minus / free control - base / L2-ARCTIC |  |
| `mech.at.free-base.new` | -0.037 [-0.049, -0.024] | results/mech/attend.json, minus / free control - base / new learners |  |
| `mech.at.inf-free.l2a` | +0.047 [+0.033, +0.062] | results/mech/attend.json, minus / control, limited at inference - free control / L2-ARCTIC |  |
| `mech.at.inf-free.new` | +0.004 [-0.016, +0.023] | results/mech/attend.json, minus / control, limited at inference - free control / new learners |  |
| `mech.at.lim-base.l2a` | -0.000 [-0.013, +0.015] | results/mech/attend.json, minus / trained with the limit - base / L2-ARCTIC |  |
| `mech.at.lim-base.l2a.v` | -0.000 | results/mech/attend.json, minus / trained with the limit - base / L2-ARCTIC [0] |  |
| `mech.at.lim-base.new` | -0.014 [-0.025, -0.002] | results/mech/attend.json, minus / trained with the limit - base / new learners |  |
| `mech.at.lim-free.l2a` | +0.042 [+0.029, +0.055] | results/mech/attend.json, minus / trained with the limit - free control / L2-ARCTIC |  |
| `mech.at.lim-free.new` | +0.023 [+0.007, +0.040] | results/mech/attend.json, minus / trained with the limit - free control / new learners |  |
| `mech.at.lim-inf.l2a` | -0.005 [-0.015, +0.005] | results/mech/attend.json, minus / trained with the limit - control, limited at inference / L2-ARCTIC |  |
| `mech.at.lim-inf.new` | +0.019 [+0.005, +0.034] | results/mech/attend.json, minus / trained with the limit - control, limited at inference / new learners |  |
| `mech.atn.base.norm-raw` | -0.028 [-0.030, -0.027] | results/mech/mech-attention-norm.json, base / norm - raw share beyond 3 frames / layers 9-16 mean |  |
| `mech.atn.check` | 2\times10^{-6} | results/mech/mech-attention-norm.json, setting / rebuilt, largest relative difference (one digit) |  |
| `mech.atn.d0-base` | -0.007 [-0.008, -0.006] | results/mech/mech-attention-norm.json, k-neutral-cl11-s0 / norm share beyond 3 frames, minus base / layers 9-16 mean |  |
| `mech.atn.gap` | 0.017 | results/mech/mech-attention-norm.json, base and k-neutral-cl11-s0 / wrong - right, norm share beyond 3 frames, layers 9-16, largest absolute value |  |
| `mech.att.pos` | 5 717 | results/mech/mech-attention.json, setting / positions (consonants) |  |
| `mech.att.utts` | 300 | results/mech/mech-attention.json, setting / utterances |  |
| `mech.au.all` | -0.020 [-0.034, -0.009] | results/mech/all-units.json, new learners / all / dictionary - base |  |
| `mech.au.excl` | -0.015 [-0.036, +0.005] | results/mech/all-units.json, new learners / excluded / dictionary - base |  |
| `mech.au.n.all` | 219 | results/mech/all-units.json, units / all |  |
| `mech.au.n.excl` | 38 | results/mech/all-units.json, units / excluded |  |
| `mech.au.timit.all` | +0.024 [+0.003, +0.040] | results/mech/all-units.json, new learners / all / base + timit - base |  |
| `mech.ct.away.dev.v` | -0.012 | results/mech/contrast.json, away from the dictionary / 0.25 / development [0] |  |
| `mech.ct.away.new` | -0.014 [-0.019, -0.010] | results/mech/contrast.json, away from the dictionary / 0.25 / new learners |  |
| `mech.ct.cd.dev.v` | +0.004 | results/mech/contrast.json, contradictions less dictionary / 0.5 / development [0] |  |
| `mech.ct.cd.new` | +0.004 [+0.000, +0.009] | results/mech/contrast.json, contradictions less dictionary / 0.5 / new learners |  |
| `mech.fi.factor` | 110 | results/mech/drift-kl.json / fisher.json: smallest KL / quadratic form, rounded down to tens |  |
| `mech.fi.halves.min` | 0.94 | results/mech/fisher.json, overlap / two halves, min |  |
| `mech.fi.ov.max` | 0.998 | results/mech/fisher.json, overlap / layers 1-24 / learners and natives, max |  |
| `mech.fi.ov.min` | 0.94 | results/mech/fisher.json, overlap / layers 1-24 / learners and natives, min |  |
| `mech.hc.bpair-base.l2a` | +0.005 [-0.000, +0.013] | results/mech/head-control.json, minus / base + free run - base / L2-ARCTIC |  |
| `mech.hc.bpair-base.new` | +0.009 [+0.003, +0.015] | results/mech/head-control.json, minus / base + free run - base / new learners |  |
| `mech.hc.head-base.l2a` | -0.010 [-0.016, -0.004] | results/mech/head-control.json, minus / output layer only - base / L2-ARCTIC |  |
| `mech.hc.head-base.new` | -0.005 [-0.011, -0.000] | results/mech/head-control.json, minus / output layer only - base / new learners |  |
| `mech.hc.hpair-base.l2a` | -0.000 [-0.007, +0.008] | results/mech/head-control.json, minus / output layer only + free run - base / L2-ARCTIC |  |
| `mech.hc.hpair-base.new` | +0.007 [-0.001, +0.013] | results/mech/head-control.json, minus / output layer only + free run - base / new learners |  |
| `mech.hc.pair-bpair.l2a` | +0.009 [+0.001, +0.019] | results/mech/head-control.json, minus / limited run + free run - base + free run / L2-ARCTIC |  |
| `mech.hc.pair-bpair.new` | +0.003 [-0.004, +0.010] | results/mech/head-control.json, minus / limited run + free run - base + free run / new learners |  |
| `mech.hc.pair-hpair.l2a` | +0.014 [+0.007, +0.024] | results/mech/head-control.json, minus / limited run + free run - output layer only + free run / L2-ARCTIC |  |
| `mech.hc.pair-hpair.l2a.v` | +0.014 | results/mech/head-control.json, minus / limited run + free run - output layer only + free run / L2-ARCTIC [0] |  |
| `mech.hc.pair-hpair.new` | +0.006 [-0.002, +0.014] | results/mech/head-control.json, minus / limited run + free run - output layer only + free run / new learners |  |
| `mech.hc.pair-hpair.new.v` | +0.006 | results/mech/head-control.json, minus / limited run + free run - output layer only + free run / new learners [0] |  |
| `mech.hca.bpair.l2a` | 0.792 | results/mech/head-control.json, AUC / base + free run / L2-ARCTIC [0] |  |
| `mech.hca.bpair.new` | 0.794 | results/mech/head-control.json, AUC / base + free run / new learners [0] |  |
| `mech.hca.head.l2a` | 0.777 | results/mech/head-control.json, AUC / output layer only / L2-ARCTIC [0] |  |
| `mech.hca.head.new` | 0.780 | results/mech/head-control.json, AUC / output layer only / new learners [0] |  |
| `mech.hca.hpair.l2a` | 0.787 | results/mech/head-control.json, AUC / output layer only + free run / L2-ARCTIC [0] |  |
| `mech.hca.hpair.new` | 0.791 | results/mech/head-control.json, AUC / output layer only + free run / new learners [0] |  |
| `mech.kl.n` | 35 | results/mech/drift-kl.json, recognizers (count) |  |
| `mech.kl.n.asr` | 3 | results/mech/drift-kl.json: l-asr-* (count) |  |
| `mech.kl.n.earlier` | 21 | results/mech/drift-kl.json: f1-*, r1-*, d1-* (count; earlier rounds) |  |
| `mech.kl.n.earlier.head` | 6 | results/mech/drift-kl.json: of those, output layer trained alone (count) |  |
| `mech.kl.n.wise` | 3 | results/mech/drift-kl.json: wise-* (count) |  |
| `mech.kl.rho` | +0.82 | results/mech/drift-kl.json, spearman with the auc lost / learners |  |
| `mech.kl.rho.all` | +0.82 [+0.59, +0.94] | results/mech/drift-kl.json: Spearman (learners KL, AUC lost), all recognizers, 2000 resamplings of recognizers |  |
| `mech.kl.rho.natives` | +0.81 | results/mech/drift-kl.json, spearman with the auc lost / natives |  |
| `mech.ks.kb.new` | +0.012 [-0.005, +0.027] | results/mech/koel-start.json, minus / Koel Labs - base / 972 new learners |  |
| `mech.ks.kbase.new` | -0.002 [-0.018, +0.012] | results/mech/koel-start.json, minus / limit, from Koel Labs - base / 972 new learners |  |
| `mech.ks.kk.new` | +0.012 [+0.002, +0.020] | results/mech/koel-start.json, minus / limit, from Koel Labs - limit, from the base / 972 new learners |  |
| `mech.ks.ko.new.v` | -0.013 | results/mech/koel-start.json, minus / limit, from Koel Labs - Koel Labs / 972 new learners [0] |  |
| `mech.la.c0-d0.err` | +0.07 [-0.02, +0.17] | results/mech/latent.json, k-synth-cl11-s0 / minus k-neutral-cl11-s0 / english, usa - other learners / where they err [24] |  |
| `mech.la.d0-base.err` | -0.71 [-0.99, -0.45] | results/mech/latent.json, k-neutral-cl11-s0 / minus base / english, usa - other learners / where they err [24] |  |
| `mech.la.d0-base.right.v` | -0.70 | results/mech/latent.json, k-neutral-cl11-s0 / minus base / english, usa - other learners / where they are right [24] [0] |  |
| `mech.la.halves.french` | -0.34 to -0.23 | results/mech/latent.json, base / known answers / french / same group [0], range over layers |  |
| `mech.la.halves.other` | -0.005 to -0.001 | results/mech/latent.json, base / known answers / other learners / same group [0], range over layers |  |
| `mech.la.share.timit` | 0.56 [0.51, 0.60] | results/mech/latent.json, timit-xlsr / last layer, share of the largest / english, usa - other learners / where they err |  |
| `mech.la.share.timit-us` | +0.16 [+0.07, +0.24] | results/mech/latent.json, timit-xlsr / minus x-xlsr-us3-s0 / last layer, share of the largest / english, usa - other learners / where they err |  |
| `mech.la.share.timit2` | 0.60 [0.55, 0.64] | results/mech/latent.json, timit-xlsr2 / last layer, share of the largest / english, usa - other learners / where they err |  |
| `mech.la.share.uk` | 0.40 [0.34, 0.47] | results/mech/latent.json, x-xlsr-cl3-s0 / last layer, share of the largest / english, usa - other learners / where they err |  |
| `mech.la.share.us` | 0.39 [0.32, 0.47] | results/mech/latent.json, x-xlsr-us3-s0 / last layer, share of the largest / english, usa - other learners / where they err |  |
| `mech.la.units.rho` | +0.25 [+0.07, +0.37] | results/mech/latent.json, base / units and errors / english, usa - french [17] (layer of largest distance) |  |
| `mech.le.base.bestlayer` | 19 | results/mech/latent-errors.json, base: layer of largest oracle AUC |  |
| `mech.le.base.last` | 0.663 [0.644, 0.683] | results/mech/latent-errors.json, base / oracle [24] |  |
| `mech.le.c0-d0` | -0.004 [-0.006, -0.002] | results/mech/latent-errors.json, k-synth-cl11-s0 / minus k-neutral-cl11-s0 / oracle [24] |  |
| `mech.le.c0.last` | 0.668 | results/mech/latent-errors.json, k-synth-cl11-s0 / oracle [24] [0] |  |
| `mech.le.d0-base` | +0.009 [+0.004, +0.014] | results/mech/latent-errors.json, k-neutral-cl11-s0 / minus base / oracle [24] |  |
| `mech.le.d0.last` | 0.672 | results/mech/latent-errors.json, k-neutral-cl11-s0 / oracle [24] [0] |  |
| `mech.le.sounds` | 143 | results/mech/latent-errors.json, sounds / units (count) |  |
| `mech.lp.d0-base` | +0.006 [-0.001, +0.014] | results/mech/latent-probe.json, k-neutral-cl11-s0 / minus base [24] |  |
| `mech.lp.d0.belowfrom` | none | results/mech/latent-probe.json, k-neutral-cl11-s0 / minus base: first layer from which every interval is below zero up to 24 |  |
| `mech.lp.ge.n` | 16 | results/mech/latent-probe.json and latent-errors.json, base: layers 8-24 where the probe's AUC is at least the oracle's |  |
| `mech.lp.shuf.max` | 0.488 | results/mech/latent-probe.json, shuffled, max |  |
| `mech.lp.shuf.min` | 0.478 | results/mech/latent-probe.json, shuffled, min |  |
| `mech.m.c0.beyond.l2a` | +0.022 [+0.010, +0.036] | results/mech/windows.json, 3-9-16 / contradictions, seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.m.c0.beyond.l2a.v` | +0.022 | results/mech/windows.json, 3-9-16 / contradictions, seed 0 / L2-ARCTIC / beyond the base's [0] |  |
| `mech.m.c0.beyond.new` | +0.010 [-0.002, +0.022] | results/mech/windows.json, 3-9-16 / contradictions, seed 0 / new learners / beyond the base's |  |
| `mech.m.c0.ft.l2a.v` | +0.026 | results/mech/windows.json, 3-9-16 / contradictions, seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.m.c0.ft.new.v` | -0.021 | results/mech/windows.json, 3-9-16 / contradictions, seed 0 / new learners / limited - free [0] |  |
| `mech.m.c0.vsbase.l2a` | +0.007 [-0.006, +0.024] | results/mech/windows.json, 3-9-16 / contradictions, seed 0 / L2-ARCTIC / limited - base, free |  |
| `mech.m.c0.vsbase.new.v` | -0.027 | results/mech/windows.json, 3-9-16 / contradictions, seed 0 / new learners / limited - base, free [0] |  |
| `mech.m.d1.beyond.l2a` | +0.040 [+0.028, +0.053] | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / L2-ARCTIC / beyond the base's |  |
| `mech.m.d1.beyond.l2a.v` | +0.040 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / L2-ARCTIC / beyond the base's [0] |  |
| `mech.m.d1.beyond.new` | +0.033 [+0.017, +0.048] | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / new learners / beyond the base's |  |
| `mech.m.d1.beyond.new.v` | +0.033 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / new learners / beyond the base's [0] |  |
| `mech.m.d1.ft.l2a.v` | +0.044 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / L2-ARCTIC / limited - free [0] |  |
| `mech.m.d1.ft.new.v` | +0.002 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / new learners / limited - free [0] |  |
| `mech.m.d1.vsbase.l2a` | +0.004 [-0.009, +0.020] | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / L2-ARCTIC / limited - base, free |  |
| `mech.m.d1.vsbase.new.v` | -0.034 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 1 / new learners / limited - base, free [0] |  |
| `mech.m.d2.beyond.l2a` | +0.039 [+0.028, +0.051] | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / L2-ARCTIC / beyond the base's |  |
| `mech.m.d2.beyond.l2a.v` | +0.039 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / L2-ARCTIC / beyond the base's [0] |  |
| `mech.m.d2.beyond.new` | +0.032 [+0.017, +0.047] | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / new learners / beyond the base's |  |
| `mech.m.d2.beyond.new.v` | +0.032 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / new learners / beyond the base's [0] |  |
| `mech.m.d2.ft.l2a.v` | +0.043 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / L2-ARCTIC / limited - free [0] |  |
| `mech.m.d2.ft.new.v` | +0.001 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / new learners / limited - free [0] |  |
| `mech.m.d2.vsbase.l2a` | +0.005 [-0.008, +0.020] | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / L2-ARCTIC / limited - base, free |  |
| `mech.m.d2.vsbase.new.v` | -0.033 | results/mech/windows.json, 3-9-16 / dictionary labels, seed 2 / new learners / limited - base, free [0] |  |
| `mech.mu.mc.l2a` | -0.005 [-0.009, +0.000] | results/mech/mute.json, minus / contradictions with removals - contradictions / L2-ARCTIC |  |
| `mech.mu.mc.new` | -0.010 [-0.015, -0.006] | results/mech/mute.json, minus / contradictions with removals - contradictions / new learners |  |
| `mech.oe.lim-free.l2a` | +0.029 [+0.018, +0.041] | results/mech/other-encoder.json, minus / limited run - free run / L2-ARCTIC |  |
| `mech.oe.lim-free.new` | +0.010 [-0.008, +0.025] | results/mech/other-encoder.json, minus / limited run - free run / new learners |  |
| `mech.oe.pair-base.l2a` | -0.014 [-0.030, +0.003] | results/mech/other-encoder.json, minus / limited run + free run - base / L2-ARCTIC |  |
| `mech.p40a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p40a.near` | Italian, Portuguese, Spanish | results/mech/latent.json, base / map at that layer: the three groups nearest to French |  |
| `mech.p40a.top` | 17 | results/mech/latent.json, base / profile / england - french / reliable: layer of largest distance |  |
| `mech.p40b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p40c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p40c.also` | also where they are right | results/mech/latent.json: is the same fall established where learners are right? |  |
| `mech.p40d` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p40e` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p42a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p42b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p42c` | not read | results/mech/§4.42: the quadratic form is not read when the approximation check fails |  |
| `mech.p42check` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p43a` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p43b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p43cc` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p43cd` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p44a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p44b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p44c` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p44d` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p45` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p46a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p46b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p46c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p47a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p47b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p47c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p49a` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p49b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p49c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p49d` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p49e` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p49f` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p50a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p50b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p50c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p51a` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p51b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p51c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p51d` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p51e` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p52a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p52b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p52c` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p52d` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p53a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p53b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p53c` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p53ctl` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p53head` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p53s1` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p54a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p54b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p54c` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p54c.part` | above the free half on both corpora and the limited half on the new learners, not the limited half on L2-ARCTIC | results/mech/other-encoder.json: which halves the pair is above |  |
| `mech.p54d` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p56a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p56b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p56c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p62a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p62b` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p62c` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p63a` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p63b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p63c` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p63d` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p65a` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p65b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p65c` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p66a` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p66b` | held | results/mech/computed from the values of the predictions table |  |
| `mech.p66c` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.p66d` | failed} | results/mech/computed from the values of the predictions table |  |
| `mech.per.cl` | 12.9 | results/mech/logs/k-synth-a3m-cl11-s0.jsonl, best_val_per |  |
| `mech.per.koel` | 13.0 | results/mech/logs/m-koel-a3m-cl11-s0.jsonl, best_val_per |  |
| `mech.per.lim` | 12.6 | results/mech/logs/k-plain-a3m-cl11-s0.jsonl, best_val_per |  |
| `mech.per.mute` | 6.4 | results/mech/logs/k-mute-cl11-s0.jsonl, best_val_per |  |
| `mech.per.oefree` | 5.0 | results/mech/logs/l-asr-s0.jsonl, best_val_per |  |
| `mech.per.oelim` | 7.2 | results/mech/logs/l-asr-a3m-s0.jsonl, best_val_per |  |
| `mech.pred.failed` | 27 | results/mech/count of failed predictions |  |
| `mech.pred.n` | 68 | results/mech/count of predictions |  |
| `mech.pred.notread` | 1 | results/mech/count of predictions not read by a rule written before |  |
| `mech.rm.bcost.range.l2a` | -0.011 to -0.009 | results/mech/random-mask.json: base, random - free, L2-ARCTIC, the three draws (range) |  |
| `mech.rm.bcost.range.new` | -0.078 to -0.076 | results/mech/random-mask.json: base, random - free, new learners, the three draws (range) |  |
| `mech.rm.d0.glr.l2a` | +0.011 [+0.002, +0.021] | results/mech/random-mask.json, seeds / k-neutral-cl11-s0 / L2-ARCTIC / G local - G random |  |
| `mech.rm.d0.lr.l2a.v` | +0.026 | results/mech/random-mask.json, seeds / k-neutral-cl11-s0 / L2-ARCTIC / fine-tuned: local - random [0] |  |
| `mech.rm.d0.lr.new.v` | +0.066 | results/mech/random-mask.json, seeds / k-neutral-cl11-s0 / new learners / fine-tuned: local - random [0] |  |
| `mech.rm.d1.glr.l2a` | +0.015 [+0.006, +0.025] | results/mech/random-mask.json, seeds / k-neutral-cl11-s1 / L2-ARCTIC / G local - G random |  |
| `mech.rm.d1.lr.l2a.v` | +0.028 | results/mech/random-mask.json, seeds / k-neutral-cl11-s1 / L2-ARCTIC / fine-tuned: local - random [0] |  |
| `mech.rm.d1.lr.new.v` | +0.060 | results/mech/random-mask.json, seeds / k-neutral-cl11-s1 / new learners / fine-tuned: local - random [0] |  |
| `mech.rm.d2.glr.l2a` | +0.015 [+0.007, +0.024] | results/mech/random-mask.json, seeds / k-neutral-cl11-s2 / L2-ARCTIC / G local - G random |  |
| `mech.rm.d2.lr.l2a.v` | +0.028 | results/mech/random-mask.json, seeds / k-neutral-cl11-s2 / L2-ARCTIC / fine-tuned: local - random [0] |  |
| `mech.rm.d2.lr.new.v` | +0.061 | results/mech/random-mask.json, seeds / k-neutral-cl11-s2 / new learners / fine-tuned: local - random [0] |  |
| `mech.rm.grand.range.l2a` | +0.024 to +0.028 | results/mech/random-mask.json: G random, L2-ARCTIC, the three seeds (range) |  |
| `mech.rm.share.range` | 61--71 \% | results/mech/random-mask.json: G random / G local, L2-ARCTIC, the three seeds (range, %) |  |
| `mech.sd.babble.v` | +0.118 | results/mech/synth-degraded.json, babble / limited run - free run [0] |  |
| `mech.sd.base.range` | 0.15 to 0.19 | results/mech/synth-degraded.json, every condition / base (range) |  |
| `mech.sd.clean` | +0.215 [+0.166, +0.266] | results/mech/synth-degraded.json, clean / limited run - free run |  |
| `mech.sd.phone.v` | +0.200 | results/mech/synth-degraded.json, phone / limited run - free run [0] |  |
| `mech.sd.room.v` | +0.223 | results/mech/synth-degraded.json, room / limited run - free run [0] |  |
| `mech.sd.runs.min` | 0.41 | results/mech/synth-degraded.json, every condition / lowest of the two runs |  |
| `mech.si.base` | 0.783 [0.768, 0.798] | results/mech/silence/base.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.base.heard` | 0.75 | results/mech/silence/base.json: written when heard / silenced |  |
| `mech.si.base.sil` | 0.60 | results/mech/silence/base.json: written when silenced / silenced |  |
| `mech.si.cl` | 0.507 [0.488, 0.525] | results/mech/silence/k-synth-a3m-cl11-s0@a3-9-16.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.cl.heard` | 0.80 | results/mech/silence/k-synth-a3m-cl11-s0@a3-9-16.json: written when heard / silenced |  |
| `mech.si.cl.sil` | 0.41 | results/mech/silence/k-synth-a3m-cl11-s0@a3-9-16.json: written when silenced / silenced |  |
| `mech.si.dict` | 0.854 [0.840, 0.867] | results/mech/silence/k-neutral-cl11-s0.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.dict-base` | +0.071 [+0.056, +0.084] | results/mech/silence/: kept, k-neutral-cl11-s0 - base, paired over the same draws |  |
| `mech.si.dict.heard` | 0.88 | results/mech/silence/k-neutral-cl11-s0.json: written when heard / silenced |  |
| `mech.si.dict.sil` | 0.76 | results/mech/silence/k-neutral-cl11-s0.json: written when silenced / silenced |  |
| `mech.si.koel` | 0.712 [0.693, 0.730] | results/mech/silence/koel.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.koel-base` | -0.071 [-0.090, -0.053] | results/mech/silence/: kept, koel - base, paired over the same draws |  |
| `mech.si.koel.heard` | 0.77 | results/mech/silence/koel.json: written when heard / silenced |  |
| `mech.si.koel.sil` | 0.56 | results/mech/silence/koel.json: written when silenced / silenced |  |
| `mech.si.koellim` | 0.393 [0.375, 0.410] | results/mech/silence/m-koel-a3m-cl11-s0@a3-9-16.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.koellim.heard` | 0.79 | results/mech/silence/m-koel-a3m-cl11-s0@a3-9-16.json: written when heard / silenced |  |
| `mech.si.koellim.sil` | 0.32 | results/mech/silence/m-koel-a3m-cl11-s0@a3-9-16.json: written when silenced / silenced |  |
| `mech.si.lim` | 0.573 [0.556, 0.591] | results/mech/silence/k-plain-a3m-cl11-s0@a3-9-16.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.lim-base` | -0.210 [-0.228, -0.192] | results/mech/silence/: kept, k-plain-a3m-cl11-s0@a3-9-16 - base, paired over the same draws |  |
| `mech.si.lim.heard` | 0.80 | results/mech/silence/k-plain-a3m-cl11-s0@a3-9-16.json: written when heard / silenced |  |
| `mech.si.lim.sil` | 0.47 | results/mech/silence/k-plain-a3m-cl11-s0@a3-9-16.json: written when silenced / silenced |  |
| `mech.si.mute` | 0.633 [0.611, 0.653] | results/mech/silence/k-mute-cl11-s0.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.mute.heard` | 0.87 | results/mech/silence/k-mute-cl11-s0.json: written when heard / silenced |  |
| `mech.si.mute.sil` | 0.56 | results/mech/silence/k-mute-cl11-s0.json: written when silenced / silenced |  |
| `mech.si.n.uk` | 22 | results/mech/silence/base.json, group uk (count) |  |
| `mech.si.n.usa` | 120 | results/mech/silence/base.json, other groups (count) |  |
| `mech.si.plain` | 0.856 [0.843, 0.868] | results/mech/silence/k-plain-cl11-s0.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.plain.heard` | 0.87 | results/mech/silence/k-plain-cl11-s0.json: written when heard / silenced |  |
| `mech.si.plain.sil` | 0.76 | results/mech/silence/k-plain-cl11-s0.json: written when silenced / silenced |  |
| `mech.si.speakers` | 142 | results/mech/silence/*.json, speakers |  |
| `mech.si.synth` | 0.831 [0.817, 0.844] | results/mech/silence/k-synth-cl11-s0.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.synth-dict` | -0.023 [-0.029, -0.017] | results/mech/silence/: kept, k-synth-cl11-s0 - k-neutral-cl11-s0, paired over the same draws |  |
| `mech.si.synth.heard` | 0.87 | results/mech/silence/k-synth-cl11-s0.json: written when heard / silenced |  |
| `mech.si.synth.sil` | 0.73 | results/mech/silence/k-synth-cl11-s0.json: written when silenced / silenced |  |
| `mech.si.timit` | 0.636 [0.619, 0.654] | results/mech/silence/timit-xlsr.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.timit-uk.v` | -0.120 | results/mech/silence/: kept, timit-xlsr - x-xlsr-cl3-s0, paired over the same draws [0] |  |
| `mech.si.timit-us.v` | -0.206 | results/mech/silence/: kept, timit-xlsr - x-xlsr-us3-s0, paired over the same draws [0] |  |
| `mech.si.timit.heard` | 0.78 | results/mech/silence/timit-xlsr.json: written when heard / silenced |  |
| `mech.si.timit.sil` | 0.52 | results/mech/silence/timit-xlsr.json: written when silenced / silenced |  |
| `mech.si.uk` | 0.756 [0.742, 0.769] | results/mech/silence/x-xlsr-cl3-s0.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.uk.heard` | 0.86 | results/mech/silence/x-xlsr-cl3-s0.json: written when heard / silenced |  |
| `mech.si.uk.sil` | 0.66 | results/mech/silence/x-xlsr-cl3-s0.json: written when silenced / silenced |  |
| `mech.si.us` | 0.842 [0.831, 0.854] | results/mech/silence/x-xlsr-us3-s0.json: written both times / written when heard, 2000 draws of speakers |  |
| `mech.si.us.heard` | 0.91 | results/mech/silence/x-xlsr-us3-s0.json: written when heard / silenced |  |
| `mech.si.us.sil` | 0.77 | results/mech/silence/x-xlsr-us3-s0.json: written when silenced / silenced |  |
| `mech.sw.1-8.l2a` | 0.24 [0.02, 0.42] | results/mech/swaps.json, 1-8 / L2-ARCTIC / share of the loss recovered |  |
| `mech.sw.1-8.l2a.v` | 0.24 | results/mech/swaps.json, 1-8 / L2-ARCTIC / share of the loss recovered [0] |  |
| `mech.sw.1-8.new` | 0.29 [0.13, 0.45] | results/mech/swaps.json, 1-8 / new learners / share of the loss recovered |  |
| `mech.sw.1-8.new.v` | 0.29 | results/mech/swaps.json, 1-8 / new learners / share of the loss recovered [0] |  |
| `mech.sw.17-24.l2a` | -0.00 [-0.19, 0.15] | results/mech/swaps.json, 17-24 / L2-ARCTIC / share of the loss recovered |  |
| `mech.sw.17-24.new` | 0.20 [0.02, 0.33] | results/mech/swaps.json, 17-24 / new learners / share of the loss recovered |  |
| `mech.sw.17-24h.l2a` | 0.41 [0.27, 0.55] | results/mech/swaps.json, 17-24h / L2-ARCTIC / share of the loss recovered |  |
| `mech.sw.17-24h.l2a.v` | 0.41 | results/mech/swaps.json, 17-24h / L2-ARCTIC / share of the loss recovered [0] |  |
| `mech.sw.17-24h.new` | 0.43 [0.25, 0.58] | results/mech/swaps.json, 17-24h / new learners / share of the loss recovered |  |
| `mech.sw.17-24h.new.v` | 0.43 | results/mech/swaps.json, 17-24h / new learners / share of the loss recovered [0] |  |
| `mech.sw.25-25h.l2a` | 0.18 [0.06, 0.29] | results/mech/swaps.json, 25-25h / L2-ARCTIC / share of the loss recovered |  |
| `mech.sw.25-25h.l2a.v` | 0.18 | results/mech/swaps.json, 25-25h / L2-ARCTIC / share of the loss recovered [0] |  |
| `mech.sw.25-25h.new` | 0.00 [-0.18, 0.13] | results/mech/swaps.json, 25-25h / new learners / share of the loss recovered |  |
| `mech.sw.25-25h.new.v` | 0.00 | results/mech/swaps.json, 25-25h / new learners / share of the loss recovered [0] |  |
| `mech.sw.9-16.l2a` | 0.43 [0.32, 0.59] | results/mech/swaps.json, 9-16 / L2-ARCTIC / share of the loss recovered |  |
| `mech.sw.9-16.new` | 0.40 [0.27, 0.51] | results/mech/swaps.json, 9-16 / new learners / share of the loss recovered |  |
| `mech.sy.base` | 0.19 [0.15, 0.23] | results/mech/synthanglish.json, base / asked errors flagged |  |
| `mech.sy.cl` | 0.67 [0.60, 0.73] | results/mech/synthanglish.json, contradictions, trained with the limit / asked errors flagged |  |
| `mech.sy.head` | 0.50 [0.43, 0.58] | results/mech/synthanglish.json, output layer only / asked errors flagged |  |
| `mech.sy.lim` | 0.66 [0.59, 0.73] | results/mech/synthanglish.json, trained with the limit / asked errors flagged |  |
| `mech.sy.mute` | 0.45 [0.39, 0.52] | results/mech/synthanglish.json, contradictions with removals / asked errors flagged |  |
| `mech.sy.pair` | 0.59 [0.52, 0.66] | results/mech/synthanglish.json, limited run + free run / asked errors flagged |  |
| `mech.sy.synth` | 0.45 [0.39, 0.52] | results/mech/synthanglish.json, contradictions / asked errors flagged |  |
| `mech.t1.pair-base.l2a` | +0.013 [+0.001, +0.029] | results/mech/two-readings-s1.json, minus / limited run + free run - base / L2-ARCTIC |  |
| `mech.t1.pair-base.l2a.v` | +0.013 | results/mech/two-readings-s1.json, minus / limited run + free run - base / L2-ARCTIC [0] |  |
| `mech.t1.pair-base.new` | +0.012 [+0.002, +0.021] | results/mech/two-readings-s1.json, minus / limited run + free run - base / new learners |  |
| `mech.t1.pair-base.new.v` | +0.012 | results/mech/two-readings-s1.json, minus / limited run + free run - base / new learners [0] |  |
| `mech.t1.pair-free.l2a.v` | +0.033 | results/mech/two-readings-s1.json, minus / limited run + free run - free run / L2-ARCTIC [0] |  |
| `mech.t1.pair-free.new.v` | +0.018 | results/mech/two-readings-s1.json, minus / limited run + free run - free run / new learners [0] |  |
| `mech.t1.pair-lim.l2a.v` | +0.008 | results/mech/two-readings-s1.json, minus / limited run + free run - limited run / L2-ARCTIC [0] |  |
| `mech.t1.pair-lim.new.v` | +0.018 | results/mech/two-readings-s1.json, minus / limited run + free run - limited run / new learners [0] |  |
| `mech.t1a.pair.l2a` | 0.800 | results/mech/two-readings-s1.json, AUC / limited run + free run / L2-ARCTIC [0] |  |
| `mech.t1a.pair.new` | 0.797 | results/mech/two-readings-s1.json, AUC / limited run + free run / new learners [0] |  |
| `mech.tr.pair-base.l2a` | +0.014 [+0.002, +0.030] | results/mech/two-readings.json, minus / limited run + free run - base / L2-ARCTIC |  |
| `mech.tr.pair-base.new` | +0.012 [+0.002, +0.022] | results/mech/two-readings.json, minus / limited run + free run - base / new learners |  |
| `mech.tr.pair-lim.l2a` | +0.007 [+0.003, +0.012] | results/mech/two-readings.json, minus / limited run + free run - limited run / L2-ARCTIC |  |
| `mech.tr.pair-lim.l2a.v` | +0.007 | results/mech/two-readings.json, minus / limited run + free run - limited run / L2-ARCTIC [0] |  |
| `mech.tr.pair-lim.new` | +0.018 [+0.012, +0.023] | results/mech/two-readings.json, minus / limited run + free run - limited run / new learners |  |
| `mech.tr.pair-lim.new.v` | +0.018 | results/mech/two-readings.json, minus / limited run + free run - limited run / new learners [0] |  |
| `mech.tr.pair-seeds.l2a` | +0.033 [+0.026, +0.041] | results/mech/two-readings.json, minus / limited run + free run - two free seeds / L2-ARCTIC |  |
| `mech.tr.pair-seeds.l2a.v` | +0.033 | results/mech/two-readings.json, minus / limited run + free run - two free seeds / L2-ARCTIC [0] |  |
| `mech.tr.pair-seeds.new` | +0.016 [+0.007, +0.026] | results/mech/two-readings.json, minus / limited run + free run - two free seeds / new learners |  |
| `mech.tr.pair-seeds.new.v` | +0.016 | results/mech/two-readings.json, minus / limited run + free run - two free seeds / new learners [0] |  |
| `mech.tr.readfree-lim.l2a` | -0.018 [-0.027, -0.009] | results/mech/two-readings.json, minus / limited run, read free - limited run / L2-ARCTIC |  |
| `mech.tr.seeds-free.l2a` | +0.001 [-0.001, +0.002] | results/mech/two-readings.json, minus / two free seeds - free run / L2-ARCTIC |  |
| `mech.tr.seeds-free.new` | +0.002 [+0.000, +0.003] | results/mech/two-readings.json, minus / two free seeds - free run / new learners |  |
| `mech.tr.two-base.l2a` | +0.011 [-0.002, +0.027] | results/mech/two-readings.json, minus / its two readings - base / L2-ARCTIC |  |
| `mech.tr.two-base.new` | +0.003 [-0.009, +0.013] | results/mech/two-readings.json, minus / its two readings - base / new learners |  |
| `mech.tra.base.l2a` | 0.787 | results/mech/two-readings.json, AUC / base / L2-ARCTIC [0] |  |
| `mech.tra.base.new` | 0.785 | results/mech/two-readings.json, AUC / base / new learners [0] |  |
| `mech.tra.free.l2a` | 0.768 | results/mech/two-readings.json, AUC / free run / L2-ARCTIC [0] |  |
| `mech.tra.free.new` | 0.779 | results/mech/two-readings.json, AUC / free run / new learners [0] |  |
| `mech.tra.lim.l2a` | 0.794 | results/mech/two-readings.json, AUC / limited run / L2-ARCTIC [0] |  |
| `mech.tra.lim.new` | 0.779 | results/mech/two-readings.json, AUC / limited run / new learners [0] |  |
| `mech.tra.pair.l2a` | 0.801 | results/mech/two-readings.json, AUC / limited run + free run / L2-ARCTIC [0] |  |
| `mech.tra.pair.new` | 0.797 | results/mech/two-readings.json, AUC / limited run + free run / new learners [0] |  |
| `mech.tra.readfree.l2a` | 0.776 | results/mech/two-readings.json, AUC / limited run, read free / L2-ARCTIC [0] |  |
| `mech.tra.readfree.new` | 0.770 | results/mech/two-readings.json, AUC / limited run, read free / new learners [0] |  |
| `mech.tra.seeds.l2a` | 0.768 | results/mech/two-readings.json, AUC / two free seeds / L2-ARCTIC [0] |  |
| `mech.tra.seeds.new` | 0.781 | results/mech/two-readings.json, AUC / two free seeds / new learners [0] |  |
| `mech.tra.two.l2a` | 0.798 | results/mech/two-readings.json, AUC / its two readings / L2-ARCTIC [0] |  |
| `mech.tra.two.new` | 0.787 | results/mech/two-readings.json, AUC / its two readings / new learners [0] |  |
| `mech.val.hours` | 0.5 | results/mech/logs/k-plain-cl11-s0.jsonl, split asr-val / hours |  |
| `mech.val.utts` | 291 | results/mech/logs/k-plain-cl11-s0.jsonl, split asr-val / utterances |  |
| `mech.vz.d0-base4` | +0.0103 [+0.0088, +0.0116] | results/mech/mech-value-zeroing.json, k-neutral-cl11-s0 / value-zeroing share beyond 3 frames, minus base / layers 9-16 mean (4 digits) |  |
| `mech.vz.gap` | 0.031 | results/mech/mech-value-zeroing.json, base and k-neutral-cl11-s0 / wrong - right, value-zeroing share beyond 3 frames, layers 9-16 mean, larger absolute value |  |
| `mech.vz.group.d0-base` | +0.0016 [+0.0014, +0.0018] | results/mech/mech-value-zeroing.json, k-neutral-cl11-s0 / group score beyond 3 frames, minus base / layers 9-16 mean |  |
| `mech.w.12-1-24.base.l2a` | -0.013 | results/mech/windows.json, 12-1-24 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-1-24.base.new` | -0.059 | results/mech/windows.json, 12-1-24 / base / new learners / limited - free [0] |  |
| `mech.w.12-1-24.beyond.l2a` | +0.024 [+0.012, +0.037] | results/mech/windows.json, 12-1-24 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.12-1-24.beyond.new` | +0.039 [+0.022, +0.055] | results/mech/windows.json, 12-1-24 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.12-1-24.ft.l2a.v` | +0.011 | results/mech/windows.json, 12-1-24 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-1-24.ft.new.v` | -0.020 | results/mech/windows.json, 12-1-24 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.12-1-24.vsbase.l2a.v` | -0.028 | results/mech/windows.json, 12-1-24 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free [0] |  |
| `mech.w.12-1-24.vsbase.new.v` | -0.054 | results/mech/windows.json, 12-1-24 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `mech.w.12-1-8.base.l2a` | -0.007 | results/mech/windows.json, 12-1-8 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-1-8.base.new` | -0.065 | results/mech/windows.json, 12-1-8 / base / new learners / limited - free [0] |  |
| `mech.w.12-1-8.beyond.l2a` | +0.005 [-0.005, +0.016] | results/mech/windows.json, 12-1-8 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.12-1-8.beyond.new` | +0.044 [+0.030, +0.059] | results/mech/windows.json, 12-1-8 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.12-1-8.ft.l2a.v` | -0.002 | results/mech/windows.json, 12-1-8 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-1-8.ft.new.v` | -0.021 | results/mech/windows.json, 12-1-8 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.12-1-8.vsbase.l2a.v` | -0.041 | results/mech/windows.json, 12-1-8 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free [0] |  |
| `mech.w.12-1-8.vsbase.new.v` | -0.055 | results/mech/windows.json, 12-1-8 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `mech.w.12-17-24.base.l2a` | -0.005 | results/mech/windows.json, 12-17-24 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-17-24.base.new` | -0.016 | results/mech/windows.json, 12-17-24 / base / new learners / limited - free [0] |  |
| `mech.w.12-17-24.beyond.l2a` | +0.001 [-0.004, +0.006] | results/mech/windows.json, 12-17-24 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.12-17-24.beyond.new` | +0.006 [-0.004, +0.015] | results/mech/windows.json, 12-17-24 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.12-17-24.ft.l2a.v` | -0.005 | results/mech/windows.json, 12-17-24 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-17-24.ft.new.v` | -0.011 | results/mech/windows.json, 12-17-24 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.12-17-24.vsbase.l2a.v` | -0.043 | results/mech/windows.json, 12-17-24 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free [0] |  |
| `mech.w.12-17-24.vsbase.new.v` | -0.045 | results/mech/windows.json, 12-17-24 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `mech.w.12-9-16.base.l2a` | +0.015 | results/mech/windows.json, 12-9-16 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-9-16.base.new` | +0.002 | results/mech/windows.json, 12-9-16 / base / new learners / limited - free [0] |  |
| `mech.w.12-9-16.beyond.l2a` | +0.009 [+0.000, +0.019] | results/mech/windows.json, 12-9-16 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.12-9-16.beyond.new` | +0.014 [+0.003, +0.024] | results/mech/windows.json, 12-9-16 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.12-9-16.ft.l2a.v` | +0.024 | results/mech/windows.json, 12-9-16 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.12-9-16.ft.new.v` | +0.016 | results/mech/windows.json, 12-9-16 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.12-9-16.vsbase.l2a.v` | -0.014 | results/mech/windows.json, 12-9-16 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free [0] |  |
| `mech.w.12-9-16.vsbase.new.v` | -0.019 | results/mech/windows.json, 12-9-16 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `mech.w.3-1-24.base.l2a` | -0.105 | results/mech/windows.json, 3-1-24 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-1-24.base.new` | -0.179 | results/mech/windows.json, 3-1-24 / base / new learners / limited - free [0] |  |
| `mech.w.3-1-24.beyond.l2a` | +0.061 [+0.045, +0.077] | results/mech/windows.json, 3-1-24 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.3-1-24.beyond.new` | +0.037 [+0.023, +0.051] | results/mech/windows.json, 3-1-24 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.3-1-24.ft.l2a.v` | -0.044 | results/mech/windows.json, 3-1-24 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-1-24.ft.new.v` | -0.142 | results/mech/windows.json, 3-1-24 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.3-1-24.vsbase.l2a.v` | -0.082 | results/mech/windows.json, 3-1-24 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free [0] |  |
| `mech.w.3-1-24.vsbase.new.v` | -0.176 | results/mech/windows.json, 3-1-24 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `mech.w.3-1-8.base.l2a` | -0.071 | results/mech/windows.json, 3-1-8 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-1-8.base.new` | -0.145 | results/mech/windows.json, 3-1-8 / base / new learners / limited - free [0] |  |
| `mech.w.3-1-8.beyond.l2a` | +0.045 [+0.031, +0.059] | results/mech/windows.json, 3-1-8 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.3-1-8.beyond.new` | +0.034 [+0.017, +0.052] | results/mech/windows.json, 3-1-8 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.3-1-8.ft.l2a.v` | -0.026 | results/mech/windows.json, 3-1-8 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-1-8.ft.new.v` | -0.112 | results/mech/windows.json, 3-1-8 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.3-1-8.vsbase.l2a.v` | -0.065 | results/mech/windows.json, 3-1-8 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free [0] |  |
| `mech.w.3-1-8.vsbase.new.v` | -0.146 | results/mech/windows.json, 3-1-8 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `mech.w.3-17-24.base.l2a` | -0.012 | results/mech/windows.json, 3-17-24 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-17-24.base.new` | -0.029 | results/mech/windows.json, 3-17-24 / base / new learners / limited - free [0] |  |
| `mech.w.3-17-24.beyond.l2a` | +0.014 [+0.007, +0.021] | results/mech/windows.json, 3-17-24 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.3-17-24.beyond.new` | +0.019 [+0.009, +0.028] | results/mech/windows.json, 3-17-24 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.3-17-24.ft.l2a.v` | +0.002 | results/mech/windows.json, 3-17-24 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-17-24.ft.new.v` | -0.010 | results/mech/windows.json, 3-17-24 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.3-17-24.vsbase.l2a.v` | -0.037 | results/mech/windows.json, 3-17-24 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free [0] |  |
| `mech.w.3-17-24.vsbase.new.v` | -0.044 | results/mech/windows.json, 3-17-24 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `mech.w.3-9-16.base.l2a` | +0.004 | results/mech/windows.json, 3-9-16 / base / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-9-16.base.new` | -0.031 | results/mech/windows.json, 3-9-16 / base / new learners / limited - free [0] |  |
| `mech.w.3-9-16.beyond.l2a` | +0.039 [+0.028, +0.052] | results/mech/windows.json, 3-9-16 / dictionary labels seed 0 / L2-ARCTIC / beyond the base's |  |
| `mech.w.3-9-16.beyond.new` | +0.032 [+0.017, +0.046] | results/mech/windows.json, 3-9-16 / dictionary labels seed 0 / new learners / beyond the base's |  |
| `mech.w.3-9-16.ft.l2a.v` | +0.043 | results/mech/windows.json, 3-9-16 / dictionary labels seed 0 / L2-ARCTIC / limited - free [0] |  |
| `mech.w.3-9-16.ft.new.v` | +0.001 | results/mech/windows.json, 3-9-16 / dictionary labels seed 0 / new learners / limited - free [0] |  |
| `mech.w.3-9-16.vsbase.l2a` | +0.004 [-0.008, +0.020] | results/mech/windows.json, 3-9-16 / dictionary labels seed 0 / L2-ARCTIC / limited - base, free |  |
| `mech.w.3-9-16.vsbase.new.v` | -0.033 | results/mech/windows.json, 3-9-16 / dictionary labels seed 0 / new learners / limited - base, free [0] |  |
| `ml.new.b+timit-base` | +0.017 [+0.006, +0.026] | results/p1/maxlogit.json, minus / new learners / scores averaged / base + timit - base |  |
| `ml.new.b+timit-base.rank` | +0.021 [+0.010, +0.029] | results/p1/maxlogit.json, minus / new learners / ranks averaged / base + timit - base |  |
| `ml.new.b+timithands0-b+timitdictionarys0` | +0.015 [+0.001, +0.027] | results/p1/maxlogit.json, minus / new learners / scores averaged / base + timit hand s0 - base + timit dictionary s0 |  |
| `ml.new.b+timithands0-b+timitdictionarys0.rank` | +0.025 [+0.013, +0.034] | results/p1/maxlogit.json, minus / new learners / ranks averaged / base + timit hand s0 - base + timit dictionary s0 |  |
| `ml.new.b+timithands1-b+timitdictionarys1` | +0.013 [-0.003, +0.026] | results/p1/maxlogit.json, minus / new learners / scores averaged / base + timit hand s1 - base + timit dictionary s1 |  |
| `ml.new.base-eq1` | -0.000 [-0.009, +0.009] | results/p1/maxlogit.json, MaxLogit - paper's score, base / new learners / difference | 1 |
| `ml.new.dictionary-base` | -0.021 [-0.032, -0.008] | results/p1/maxlogit.json, minus / new learners / scores averaged / dictionary - base |  |
| `neutral.per` | 6.3 | results/p1/training_logs.json, k-neutral-cl11-s0, k-neutral-cl11-s1, k-neutral-cl11-s2 / best_val_per, mean | 3 |
| `one.block-window.l2a` | -0.019 [-0.034, -0.003] | results/p1/extra.json, one_seed / differences / plain trained at 500 ms - base 500 ms / L2-ARCTIC | 1 vs 1 |
| `one.head-base.l2a` | -0.010 [-0.016, -0.004] | results/p1/extra.json, one_seed / differences / head - base / L2-ARCTIC | 1 vs 1 |
| `one.neutral-head.l2a` | -0.029 [-0.039, -0.019] | results/p1/extra.json, one_seed / differences / neutral - head / L2-ARCTIC | 1 vs 1 |
| `one.plain-base.l2a` | -0.042 [-0.053, -0.030] | results/p1/extra.json, one_seed / differences / plain - base / L2-ARCTIC | 1 vs 1 |
| `pa.att.l2a` | 0.67 [0.51, 0.88] | results/saa/patching.json, patches / attention 9-16 / L2-ARCTIC / R |  |
| `pa.att1.max.l2a` | 0.34 | results/saa/patching.json, patches / attention 9 ... 16 / L2-ARCTIC / R, largest point |  |
| `pa.p1` | fails | results/saa/patching.json, predictions / 1. R < 0.5 at the point estimate for every residual patch l <= 16 on L2-ARCTIC |  |
| `pa.p2` | fails | results/saa/patching.json, predictions / 2. R for the attention outputs of 9-16 all at once below 0.5 on L2-ARCTIC (point estimate) |  |
| `pa.p3` | holds | results/saa/patching.json, predictions / 3. R for the residual patch l = 24 above 0.5 on L2-ARCTIC (point estimate) |  |
| `pa.res12.l2a.v` | 0.50 | results/saa/patching.json, patches / residual after layer 12 / L2-ARCTIC / R, point |  |
| `pa.res16.l2a` | 0.72 [0.54, 0.91] | results/saa/patching.json, patches / residual after layer 16 / L2-ARCTIC / R |  |
| `pa.res16.l2a.v` | 0.72 | results/saa/patching.json, patches / residual after layer 16 / L2-ARCTIC / R, point |  |
| `pa.res17-23.l2a` | 0.77--0.82 | results/saa/patching.json, patches / residual after layers 17-23 / L2-ARCTIC / R, range of points |  |
| `pa.res24-base.l2a` | -0.010 [-0.016, -0.004] | results/saa/patching.json, patches / residual after layer 24 / L2-ARCTIC / patched - base |  |
| `pa.res24.l2a` | 0.75 [0.61, 0.88] | results/saa/patching.json, patches / residual after layer 24 / L2-ARCTIC / R |  |
| `pa.res8.l2a.v` | 0.26 | results/saa/patching.json, patches / residual after layer 8 / L2-ARCTIC / R, point |  |
| `rc.new.b+timithand-b+timitdict` | +0.025 [+0.010, +0.038] | results/p1/timit-labels.json, r-coloured vowels left out, 972 learners (exploratory) / minus / base + hand - base + dictionary | 1 |
| `rc.words` | \emph{for}, \emph{store} | results/p1/timit-labels.json, r-coloured vowels left out / words |  |
| `rd.kl.dict` | 0.34--0.35 | results/readings.json, drift / British, dictionary labels, three seeds (range) | 3 |
| `rd.kl.td` | 0.37--0.39 | results/readings.json, drift / TIMIT, dictionary labels, two seeds (range) | 2 |
| `rd.kl.th` | 0.43--0.52 | results/readings.json, drift / TIMIT, hand labels, two seeds (range) | 2 |
| `rd.w.att` | 57.5 | results/readings.json, written / attention 9-16 / dictionary phone | 1 |
| `rd.w.base` | 47.7 | results/readings.json, written / base / dictionary phone | 1 |
| `rd.w.ft` | 63.1 | results/readings.json, written / fine-tuned / dictionary phone | 1 |
| `rd.w.r16` | 55.4 | results/readings.json, written / residual after layer 16 / dictionary phone | 1 |
| `rd.w.r24` | 55.8 | results/readings.json, written / residual after layer 24 / dictionary phone | 1 |
| `rd.w.r8` | 61.2 | results/readings.json, written / residual after layer 8 / dictionary phone | 1 |
| `rd.wr.att` | 0.36 | results/readings.json, written / attention 9-16 / share of the bias removed, points over the fine-tuned - base gap | 1 |
| `rd.wr.r16` | 0.50 | results/readings.json, written / residual after layer 16 / share of the bias removed, points over the fine-tuned - base gap | 1 |
| `rd.wr.r24` | 0.47 | results/readings.json, written / residual after layer 24 / share of the bias removed, points over the fine-tuned - base gap | 1 |
| `rd.wr.r8` | 0.12 | results/readings.json, written / residual after layer 8 / share of the bias removed, points over the fine-tuned - base gap | 1 |
| `recipe.f1-lpft-llrd` | -0.019 [-0.027, -0.011] | results/p1/extra.json, l2arctic / f1-lpft-llrd / minus base | 1 |
| `recipe.f1-lpft-llrd-fr20` | -0.022 [-0.032, -0.014] | results/p1/extra.json, l2arctic / f1-lpft-llrd-fr20 / minus base | 1 |
| `recipe.f1-lpft-llrd-ml20` | -0.018 [-0.026, -0.011] | results/p1/extra.json, l2arctic / f1-lpft-llrd-ml20 / minus base | 1 |
| `recipe.wise-f1-lpft-0.25` | -0.006 [-0.010, -0.002] | results/p1/extra.json, l2arctic / wise-f1-lpft-0.25 / minus base | 1 |
| `ref.held.sign.b+timit` | 6 of 6 | results/p1/referee.json, per speaker / L2-ARCTIC, held out / base+timit-xlsr - base / sign test | 1 |
| `ref.holm.n` | 6 | results/p1/referee.json, primary contrasts / below 0.05 after Holm, count |  |
| `ref.holm.of` | six | results/p1/referee.json, primary contrasts, count |  |
| `ref.lam.gb` | 0.25 | results/p1/referee.json, lambda from L2-ARCTIC / lambda / British control | 1 |
| `ref.lam.new.gb-base` | +0.006 [+0.002, +0.011] | results/p1/referee.json, lambda from L2-ARCTIC / new learners, minus base / British control | 1 |
| `ref.lam.new.td-base` | +0.005 [+0.001, +0.008] | results/p1/referee.json, lambda from L2-ARCTIC / new learners, minus base / dictionary, two seeds | 2 |
| `ref.lam.new.th-base` | +0.019 [+0.003, +0.031] | results/p1/referee.json, lambda from L2-ARCTIC / new learners, minus base / hand, two seeds | 2 |
| `ref.lam.new.th-td.s0` | +0.015 [+0.001, +0.027] | results/p1/referee.json, lambda from L2-ARCTIC / new learners, differences / hand - dictionary, seed 0 | 1 |
| `ref.lam.new.th-td.s1` | +0.013 [-0.004, +0.026] | results/p1/referee.json, lambda from L2-ARCTIC / new learners, differences / hand - dictionary, seed 1 | 1 |
| `ref.lam.new.timit-base` | +0.025 [+0.009, +0.034] | results/p1/referee.json, lambda from L2-ARCTIC / new learners, minus base / TIMIT | 1 |
| `ref.lam.new.us-base` | +0.007 [+0.003, +0.012] | results/p1/referee.json, lambda from L2-ARCTIC / new learners, minus base / American control | 1 |
| `ref.lam.td` | 0.15 | results/p1/referee.json, lambda from L2-ARCTIC / lambda / dictionary, two seeds | 2 |
| `ref.lam.th` | 0.45 | results/p1/referee.json, lambda from L2-ARCTIC / lambda / hand, two seeds | 2 |
| `ref.lam.timit` | 0.55 | results/p1/referee.json, lambda from L2-ARCTIC / lambda / TIMIT | 1 |
| `ref.lam.us` | 0.20 | results/p1/referee.json, lambda from L2-ARCTIC / lambda / American control | 1 |
| `ref.new.median.b+head` | +0.029 | results/p1/referee.json, per speaker / new learners / base+h3-tf - base / median | 1 |
| `ref.new.median.b+timit` | +0.034 | results/p1/referee.json, per speaker / new learners / base+timit-xlsr - base / median | 1 |
| `ref.new.sign.b+head` | 627 of 893 | results/p1/referee.json, per speaker / new learners / base+h3-tf - base / sign test | 1 |
| `ref.new.sign.b+timit` | 651 of 896 | results/p1/referee.json, per speaker / new learners / base+timit-xlsr - base / sign test | 1 |
| `ref.new.sign.b+timit.p` | <0.001 | results/p1/referee.json, per speaker / new learners / base+timit-xlsr - base / sign test / p, two-sided | 1 |
| `ref.pool.held.b+th-b+td` | +0.034 [+0.015, +0.055] | results/p1/referee.json, two seeds pooled / L2-ARCTIC, held out (6) / paper's score / base + hand - base + dictionary | 2+2 |
| `ref.pool.new.b+th-b+td` | +0.026 [+0.009, +0.041] | results/p1/referee.json, two seeds pooled / new learners / paper's score / base + hand - base + dictionary | 2+2 |
| `ref.pool.new.th-td` | +0.054 [+0.028, +0.077] | results/p1/referee.json, two seeds pooled / new learners / paper's score / hand - dictionary | 2+2 |
| `ref.sub.cons.neutral-base` | -0.038 [-0.053, -0.023] | results/p1/referee.json, unit subsets, new learners / consonants / minus / dictionary - base |  |
| `ref.sub.ga.neutral-base` | -0.035 [-0.047, -0.021] | results/p1/referee.json, unit subsets, new learners / American reading agrees / minus / dictionary - base |  |
| `share.last` | 92 | results/p1/RESULTS.md, line 1584: « `h3` keeps 92 % of the teacher's gain » | 1 |
| `share.linear` | 13 | results/p1/RESULTS.md, line 1551: « / linear head, last layer / +0.005 [-0.014, +0.016] / 13 % / » | 1 |
| `share.mix` | 37 | results/p1/RESULTS.md, line 1552: « / linear head, sum of layers / +0.014 [-0.003, +0.034] / 37 % / » | 1 |
| `share.tf` | 82 | results/p1/RESULTS.md, line 1553: « +0.031 [+0.013, +0.056]** / **82 %** / » | 1 |
| `size.loss.high` | -0.039 | results/p1/extra.json, one_seed / differences, loss at the five sizes / L2-ARCTIC | 1 per size |
| `size.loss.low` | -0.045 | results/p1/extra.json, one_seed / differences, loss at the five sizes / L2-ARCTIC | 1 per size |
| `slope.synth.l2a` | +0.001 [-0.001, +0.002] | results/p1/extra.json, one_seed / slopes / synth / L2-ARCTIC | 1 per size |
| `so.fr.base` | 0.784 | results/p1/second_opinion.json, AUC / French, reliable / with blank / base |  |
| `so.held.b+timit-base` | +0.033 [+0.015, +0.055] | results/p1/second_opinion.json, minus / L2-ARCTIC, held out / with blank / base + timit - base |  |
| `so.heldnew.b+head-base` | +0.024 [+0.005, +0.044] | results/p1/second_opinion.json, minus / L2-ARCTIC, held out, new sentences / with blank / base + head - base |  |
| `so.heldnew.b+headn-base` | +0.021 [+0.005, +0.040] | results/p1/second_opinion.json, minus / L2-ARCTIC, held out, new sentences / with blank / base + head, natives - base |  |
| `so.l2.b+timit-b+xlsr.rank` | +0.022 [+0.013, +0.031] | results/p1/second_opinion.json, minus / L2-ARCTIC, all / ranks averaged / base + timit - base + xlsr dictionary |  |
| `so.l2.b+timit-b+xlsrus.rank` | +0.031 [+0.023, +0.040] | results/p1/second_opinion.json, minus / L2-ARCTIC, all / ranks averaged / base + timit - base + xlsr american dictionary |  |
| `so.l2.b+timithand-b+timitdict.rank` | +0.032 [+0.024, +0.041] | results/p1/timit-labels.json, minus / L2-ARCTIC (24) / ranks averaged / base + hand - base + dictionary | 1 |
| `so.l2.base` | 0.787 | results/p1/second_opinion.json, AUC / L2-ARCTIC, all / with blank / base |  |
| `so.l2.neutral-base` | -0.039 [-0.050, -0.029] | results/p1/second_opinion.json, minus / L2-ARCTIC, all / with blank / neutral - base |  |
| `so.l2.synth-base` | -0.019 [-0.030, -0.007] | results/p1/second_opinion.json, minus / L2-ARCTIC, all / with blank / synth - base |  |
| `so.l2.synth-neutral` | +0.020 [+0.013, +0.028] | results/p1/second_opinion.json, minus / L2-ARCTIC, all / with blank / synth - neutral |  |
| `so.languages` | 178 | results/p1/second_opinion.json, tests / others, reliable / languages |  |
| `so.new.b+head-base` | +0.019 [+0.005, +0.028] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + head - base |  |
| `so.new.b+neutral-base` | -0.005 [-0.011, +0.002] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + neutral - base |  |
| `so.new.b+timit-b+neutral` | +0.031 [+0.013, +0.042] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + timit - base + neutral |  |
| `so.new.b+timit-b+xlsr` | +0.031 [+0.013, +0.041] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + timit - base + xlsr dictionary |  |
| `so.new.b+timit-b+xlsr.rank` | +0.029 [+0.012, +0.038] | results/p1/second_opinion.json, minus / others, reliable / ranks averaged / base + timit - base + xlsr dictionary |  |
| `so.new.b+timit-b+xlsrus` | +0.031 [+0.014, +0.041] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + timit - base + xlsr american dictionary |  |
| `so.new.b+timit-b+xlsrus.rank` | +0.034 [+0.019, +0.044] | results/p1/second_opinion.json, minus / others, reliable / ranks averaged / base + timit - base + xlsr american dictionary |  |
| `so.new.b+timit-base` | +0.026 [+0.011, +0.034] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + timit - base |  |
| `so.new.b+timitdict-base` | -0.005 [-0.012, +0.003] | results/p1/timit-labels.json, minus / 972 learners / paper's score / base + dictionary - base | 1 |
| `so.new.b+timithand-b+timitdict` | +0.025 [+0.010, +0.038] | results/p1/timit-labels.json, minus / 972 learners / paper's score / base + hand - base + dictionary | 1 |
| `so.new.b+timithand-b+timitdict.rank` | +0.032 [+0.022, +0.041] | results/p1/timit-labels.json, minus / 972 learners / ranks averaged / base + hand - base + dictionary | 1 |
| `so.new.b+timithand-base` | +0.019 [+0.004, +0.032] | results/p1/timit-labels.json, minus / 972 learners / paper's score / base + hand - base | 1 |
| `so.new.b+xlsr-base` | -0.005 [-0.012, +0.003] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + xlsr dictionary - base |  |
| `so.new.b+xlsr-base.rank` | -0.003 [-0.009, +0.005] | results/p1/second_opinion.json, minus / others, reliable / ranks averaged / base + xlsr dictionary - base |  |
| `so.new.b+xlsrus-base` | -0.005 [-0.013, +0.006] | results/p1/second_opinion.json, minus / others, reliable / with blank / base + xlsr american dictionary - base |  |
| `so.new.b+xlsrus-base.rank` | -0.007 [-0.016, +0.003] | results/p1/second_opinion.json, minus / others, reliable / ranks averaged / base + xlsr american dictionary - base |  |
| `so.new.base` | 0.785 | results/p1/second_opinion.json, AUC / others, reliable / with blank / base |  |
| `so.new.caught.b+head` | 37.1 | results/p1/second_opinion.json, caught / others, reliable / base + head |  |
| `so.new.caught.b+head-base` | +3.1 [+1.7, +4.4] | results/p1/second_opinion.json, caught, minus / others, reliable / base + head - base |  |
| `so.new.caught.b+timit` | 37.6 | results/p1/second_opinion.json, caught / others, reliable / base + timit |  |
| `so.new.caught.b+timit-base` | +3.6 [+2.1, +5.3] | results/p1/second_opinion.json, caught, minus / others, reliable / base + timit - base |  |
| `so.new.caught.base` | 34.0 | results/p1/second_opinion.json, caught / others, reliable / base |  |
| `so.new.caught.neutral` | 31.5 | results/p1/second_opinion.json, caught / others, reliable / neutral |  |
| `so.new.errors` | 25 062 | results/p1/second_opinion.json, tests / others, reliable / errors |  |
| `so.new.expected.base` | 47.7 | results/p1/second_opinion.json, written / others, reliable / base / expected |  |
| `so.new.expected.neutral` | 63.0 | results/p1/second_opinion.json, written / others, reliable / neutral / expected |  |
| `so.new.expected.synth` | 56.7 | results/p1/second_opinion.json, written / others, reliable / synth / expected |  |
| `so.new.expected.synth-neutral` | -6.3 [-7.7, -4.9] | results/p1/second_opinion.json, written / others, reliable / synth / expected / minus neutral |  |
| `so.new.expected.timitdict` | 66.8 | results/p1/timit-labels.json, written / dictionary / expected / value | 1 |
| `so.new.expected.timithand` | 42.7 | results/p1/timit-labels.json, written / hand / expected / value | 1 |
| `so.new.neutral-base` | -0.035 [-0.047, -0.021] | results/p1/second_opinion.json, minus / others, reliable / with blank / neutral - base |  |
| `so.new.speakers` | 972 | results/p1/second_opinion.json, tests / others, reliable / speakers |  |
| `so.new.synth-neutral` | +0.029 [+0.017, +0.043] | results/p1/second_opinion.json, minus / others, reliable / with blank / synth - neutral |  |
| `so.new.timit-base` | +0.007 [-0.013, +0.021] | results/p1/second_opinion.json, minus / others, reliable / with blank / timit - base |  |
| `so1.l2.b+timithand-b+timitdict` | +0.037 [+0.028, +0.047] | results/p1/timit-labels.json, seed 1 / minus / L2-ARCTIC (24) / paper's score / base + hand - base + dictionary | 1 |
| `so1.l2.b+timithand-b+timitdict.rank` | +0.033 [+0.026, +0.043] | results/p1/timit-labels.json, seed 1 / minus / L2-ARCTIC (24) / ranks averaged / base + hand - base + dictionary | 1 |
| `so1.new.b+timithand-b+timitdict` | +0.027 [+0.008, +0.043] | results/p1/timit-labels.json, seed 1 / minus / 972 learners / paper's score / base + hand - base + dictionary | 1 |
| `so1.new.b+timithand-b+timitdict.noblank` | +0.019 [-0.002, +0.036] | results/p1/timit-labels.json, seed 1 / minus / 972 learners / without blank / base + hand - base + dictionary | 1 |
| `so1.new.b+timithand-b+timitdict.rank` | +0.037 [+0.023, +0.048] | results/p1/timit-labels.json, seed 1 / minus / 972 learners / ranks averaged / base + hand - base + dictionary | 1 |
| `so1.new.b+timithand-base` | +0.015 [-0.003, +0.029] | results/p1/timit-labels.json, seed 1 / minus / 972 learners / paper's score / base + hand - base | 1 |
| `so1.new.expected.timitdict` | 66.9 | results/p1/timit-labels.json, seed 1 / written / dictionary / expected / value | 1 |
| `so1.new.expected.timithand` | 48.0 | results/p1/timit-labels.json, seed 1 / written / hand / expected / value | 1 |
| `spliced.seeds` | three | results/p1/core.json, runs of the neutral, synth and wide arms at 10.87 h |  |
| `sy.changes` | 660 | results/p1/synthanglish.json, changes |  |
| `sy.f.b+dict-base` | +26.9 [+20.9, +33.0] | results/p1/synthanglish.json, flagged, differences / base + dictionary labels - base | 3 |
| `sy.f.b+th-b+td.s0` | -0.3 [-3.4, +3.0] | results/p1/synthanglish.json, flagged, differences / base + TIMIT audio, hand labels, seed 0 - base + TIMIT audio, dictionary labels, seed 0 | 1+1 |
| `sy.f.b+th-b+td.s1` | +0.5 [-3.0, +3.7] | results/p1/synthanglish.json, flagged, differences / base + TIMIT audio, hand labels, seed 1 - base + TIMIT audio, dictionary labels, seed 1 | 1+1 |
| `sy.f.b+timit-b+dict` | +1.2 [-2.2, +4.4] | results/p1/synthanglish.json, flagged, differences / base + TIMIT recognizer - base + dictionary labels | 3 |
| `sy.f.b+timit-base` | +28.0 [+22.0, +34.0] | results/p1/synthanglish.json, flagged, differences / base + TIMIT recognizer - base |  |
| `sy.f.base` | 19.9 | results/p1/synthanglish.json, flagged / base |  |
| `sy.f.dict-base` | +22.5 [+16.7, +28.4] | results/p1/synthanglish.json, flagged, differences / dictionary labels - base | 3 |
| `sy.voices` | 30 | results/p1/synthanglish.json, voices |  |
| `sy.w.base` | 38.6 | results/p1/synthanglish.json, written / base / dictionary phone |  |
| `sy.w.dict` | 48.5 | results/p1/synthanglish.json, written / dictionary labels / dictionary phone | 3 |
| `sy.w.dict-base` | +9.9 [+6.6, +13.4] | results/p1/synthanglish.json, written, differences / dictionary labels - base / dictionary phone | 3 |
| `sy.w.td-th.s0` | +12.9 [+9.2, +17.1] | results/p1/synthanglish.json, written, differences / TIMIT audio, dictionary labels, seed 0 - TIMIT audio, hand labels, seed 0 / dictionary phone | 1+1 |
| `sy.w.td-th.s1` | +13.5 [+9.9, +17.6] | results/p1/synthanglish.json, written, differences / TIMIT audio, dictionary labels, seed 1 - TIMIT audio, hand labels, seed 1 / dictionary phone | 1+1 |
| `synth.per` | 6.6 | results/p1/training_logs.json, k-synth-cl11-s0, k-synth-cl11-s1, k-synth-cl11-s2 / best_val_per, mean | 3 |
| `tie.max` | 0.0009 | results/p1/weights.json, ties / largest AUC difference, ties one half against ties by index |  |
| `tl.differ` | 4347 | results/p1/RESULTS.md, line 2441: « 4 347 of the 4 362 label sequences differ » |  |
| `tl.hours` | 3.1 | results/p1/RESULTS.md, line 2438: « speakers, 3.14 hours. Five utterances » |  |
| `tl.sequences` | 4362 | results/p1/RESULTS.md, line 2441: « 4 347 of the 4 362 label sequences differ » |  |
| `tl.speakers` | 462 | results/p1/RESULTS.md, line 2437: « not redistributed), 3 691 utterances, 462 » |  |
| `tl.utterances` | 3691 | results/p1/RESULTS.md, line 2437: « not redistributed), 3 691 utterances, 462 » |  |
| `tl.val.hours` | 0.6 | results/p1/RESULTS.md, line 2439: « Validation: 671 utterances, 0.57 hour, the 144 » |  |
| `tl.val.speakers` | 144 | results/p1/RESULTS.md, line 2439: « Validation: 671 utterances, 0.57 hour, the 144 » |  |
| `tl.val.utterances` | 671 | results/p1/RESULTS.md, line 2439: « Validation: 671 utterances, 0.57 hour, the 144 » |  |
| `tn.rh-ft.l2a` | +0.002 [+0.000, +0.003] | results/saa/reheaded.json, minus / reheaded - k-neutral / L2-ARCTIC | 1 |
| `tn.rh-ft.new` | +0.002 [-0.001, +0.005] | results/saa/reheaded.json, minus / reheaded - k-neutral / new learners | 1 |
| `tn.rh-head.l2a` | -0.027 [-0.037, -0.018] | results/saa/reheaded.json, minus / reheaded - k-head / L2-ARCTIC | 1 |
| `tn.rh.p1` | holds | results/saa/reheaded.json, predictions / 1. a(reheaded) - a(k-neutral) within +-0.010 on both corpora (point estimates) |  |
| `tn.rh.p2` | holds | results/saa/reheaded.json, predictions / 2. a(reheaded) - a(k-head) below zero with its interval below zero on L2-ARCTIC |  |
| `tn.rm2.gb.l2a` | +0.020 to +0.022 | results/saa/random-mask-2.json, seeds / * / L2-ARCTIC / G b (shifted band) / range of the three seeds' points | 3 |
| `tn.rm2.glr-a.l2a` | -0.001 to +0.002 | results/saa/random-mask-2.json, seeds / * / L2-ARCTIC / G local - G a / range of the three seeds' points | 3 |
| `tn.rm2.p1` | holds | results/saa/random-mask-2.json, predictions / 1. base^a - base^random > 0 at the point estimate, both corpora, every draw |  |
| `tn.rm2.p2` | fails | results/saa/random-mask-2.json, predictions / 2. G_local - G_a > 0 with its interval above zero on L2-ARCTIC for at least two of three seeds |  |
| `tn.rm2.p3` | holds | results/saa/random-mask-2.json, predictions / 3. G_b < G_local at the point estimate on L2-ARCTIC for all three seeds |  |
| `tn.rm2.selfsave.l2a` | +0.010 to +0.012 | results/saa/random-mask-2.json, seeds / * / L2-ARCTIC / base: self + random - random / range of the three seeds' points | 3 |
| `tn.st-base.l2a` | -0.013 [-0.020, -0.007] | results/saa/stopped.json, minus / stopped - base / L2-ARCTIC | 1 |
| `tn.st-base.new` | -0.008 [-0.016, -0.003] | results/saa/stopped.json, minus / stopped - base / new learners | 1 |
| `tn.st-lim.l2a` | -0.013 [-0.028, -0.000] | results/saa/stopped.json, minus / stopped - limited / L2-ARCTIC | 1 |
| `tn.st-lim.new` | +0.005 [-0.009, +0.018] | results/saa/stopped.json, minus / stopped - limited / new learners | 1 |
| `tn.st.p1` | fails | results/saa/stopped.json, predictions / 1. a(stop) - a(limited) within +-0.010 on both corpora (point estimates) |  |
| `tn.st.p2` | holds | results/saa/stopped.json, predictions / 2. the stopped run is not above the base on L2-ARCTIC (interval includes or is below zero) |  |
| `tn.tf.l2a.dict-base` | -0.049 [-0.063, -0.036] | results/saa/timit-finetune.json, minus / L2-ARCTIC (24) / paper's score / dictionary - base | 2+2 |
| `tn.tf.l2a.hand-base` | +0.003 [-0.006, +0.014] | results/saa/timit-finetune.json, minus / L2-ARCTIC (24) / paper's score / hand - base | 2+2 |
| `tn.tf.l2a.hand-dict` | +0.052 [+0.039, +0.066] | results/saa/timit-finetune.json, minus / L2-ARCTIC (24) / paper's score / hand - dictionary | 2+2 |
| `tn.tf.new.dict-base` | -0.032 [-0.043, -0.020] | results/saa/timit-finetune.json, minus / 972 learners / paper's score / dictionary - base | 2+2 |
| `tn.tf.new.hand-base` | -0.003 [-0.020, +0.012] | results/saa/timit-finetune.json, minus / 972 learners / paper's score / hand - base | 2+2 |
| `tn.tf.new.hand-dict` | +0.030 [+0.011, +0.046] | results/saa/timit-finetune.json, minus / 972 learners / paper's score / hand - dictionary | 2+2 |
| `tn.tf.p1` | holds | results/saa/timit-finetune.json, predictions (METHODOLOGY.md §4.77) / 1: dict - base below zero, interval below zero, on both corpora |  |
| `tn.tf.p2` | holds | results/saa/timit-finetune.json, predictions (METHODOLOGY.md §4.77) / 2: hand - dict above zero, interval above zero, on both corpora |  |
| `tn.tf.p3` | holds | results/saa/timit-finetune.json, predictions (METHODOLOGY.md §4.77) / 3: hand - base >= -0.010 at the point on both corpora |  |
| `tn.tf.p4` | holds | results/saa/timit-finetune.json, predictions (METHODOLOGY.md §4.77) / 4: hand runs write the dictionary phone at the 972's errors less often than dict runs (point) |  |
| `tn.tf.per.dictionary` | 5.5 | results/saa/timit-finetune.json, validation / k-timitdict-s0, -s1 / best validation PER, mean | 2 |
| `tn.tf.per.hand` | 12.4 | results/saa/timit-finetune.json, validation / k-timithand-s0, -s1 / best validation PER, mean | 2 |
| `tn.tf.w.dictionary` | 65.3 | results/saa/timit-finetune.json, written / dictionary / expected / value | 2 |
| `tn.tf.w.hand` | 49.6 | results/saa/timit-finetune.json, written / hand / expected / value | 2 |
| `tn.tf.w.hand-base` | +1.8 [-3.6, +8.4] | results/saa/timit-finetune.json, written / hand / expected / minus base | 2 |
| `tn.tf.w.hand-dict` | -15.7 [-18.9, -12.8] | results/saa/timit-finetune.json, written / hand / expected / minus dictionary | 2+2 |
| `tn.ts.new` | +0.017 [+0.001, +0.030] | results/saa/timit-third-seed.json, three seeds / 972 learners / base + hand - base + dictionary | 3+3 |
| `tn.ts.p1` | holds | results/saa/timit-third-seed.json, predictions (METHODOLOGY.md §4.78) |  |
| `tn.wh.chosen` | layers 1--24, k=3 | results/saa/window-heldout.json, chosen |  |
| `tn.wh.new.s0` | +0.037 [+0.023, +0.051] | results/saa/window-heldout.json, test / k-neutral-cl11-s0 / G, 972 learners | 1 |
| `tn.wh.p1` | fails | results/saa/window-heldout.json, predictions / 1. the setting chosen on the 18 is a window over layers 9-16 |  |
| `tn.wh.p2` | holds | results/saa/window-heldout.json, predictions / 2. G on the six > 0 at the point estimate for all three seeds, and > 0 for at least 5 of the 6 speakers with seed 0 |  |
| `tn.wh.p3` | holds | results/saa/window-heldout.json, predictions / 3. G on the 972 learners > 0 with its interval above zero, seed 0 |  |
| `tn.wh.six.s0` | +0.064 [+0.037, +0.091] | results/saa/window-heldout.json, test / k-neutral-cl11-s0 / G, held-out six | 1 |
| `tn.wh.spk` | 5 of 6 | results/saa/window-heldout.json, test / k-neutral-cl11-s0 / G per held-out speaker / positive | 1 |
| `tr.l2.replay-app` | +0.016 [+0.007, +0.025] | results/p1/timit-replay.json, minus / L2-ARCTIC (24) / timit replay - app | 1 |
| `tr.new.replay-app` | +0.006 [-0.003, +0.012] | results/p1/timit-replay.json, minus / 972 learners / timit replay - app | 1 |
| `tr.per.app` | 6.5 | results/p1/timit-replay.json, British validation PER (best_val_per) / app | 1 |
| `tr.per.replay` | 7.5 | results/p1/timit-replay.json, British validation PER (best_val_per) / timit replay | 1 |
| `tr.sy.replay-app` | +3.5 [+1.1, +5.9] | results/p1/timit-replay.json, SynthAnglish / minus / timit replay - app | 1 |
| `tr.w.replay-app` | +0.5 [-2.2, +3.9] | results/p1/timit-replay.json, written / timit replay / expected / minus app | 1 |
| `units.new.all.neutral-base` | -0.020 [-0.034, -0.009] | results/p1/all_units.json, new learners / all / dictionary - base |  |
| `weight.mix` | 97 | results/p1/RESULTS.md, line 1543: « The learned sum puts 97 % of its weight on layer 17 » | 1 |
| `wide-base.l2a` | -0.022 [-0.033, -0.009] | results/p1/core.json, comparisons / wide 10.87 h - base / AUC L2-ARCTIC | 3 vs 1 |
| `wide-neutral.l2a` | +0.018 [+0.012, +0.024] | results/p1/core.json, comparisons / wide 10.87 h - neutral 10.87 h / AUC L2-ARCTIC | 3 vs 3 |
| `wide-neutral.rel` | +0.014 [-0.002, +0.031] | results/p1/core.json, comparisons / wide 10.87 h - neutral 10.87 h / AUC reliable | 3 vs 3 |
| `wt.new.timithand.timitdict` | +0.017 [+0.007, +0.026] | results/p1/timit-labels.json, weights (exploratory) / new learners / hand at its best minus dictionary at its best | 1 |
