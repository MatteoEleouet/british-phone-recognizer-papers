# Where every number of the paper comes from

Written by `make_tables.py`; do not edit. Result files copied into `paper_f1/results/` from the bench data folder
(`precomputed/saa/f1-public.json`, rewritten on the CPU after review; `f1-protocol.json`, used only for the text-only limits).
`results/f1-revision.json` is written by `paper_f1/f1_revision.py` (Docker, CPU) after the referee report: added phones at deleted places, further paired differences on the same resamplings.
`results/f1-speakers.json` is written by `paper_f1/f1_speakers.py` (Docker, 2 CPUs): the key paired differences, speaker by speaker.
`results/f1-controls.json` is written by `paper_f1/f1_controls.py` (run.sh, on the GPU, after the second review): the strict rule with diagnosis, MCC over canonical places, the annotation degraded by known amounts (METHODOLOGY.md §4.64).
`results/f1-key.json` is written by `paper_f1/f1_key.py` (gpuq.sh, on the GPU, job q0117, after the third review): the key paired differences with 10 000 joint resamplings, Bonferroni intervals for their family, MCC, the insertion rate and two normalized expected costs over canonical places.
`results/f1-anatomy.json` is written by `paper_f1/f1_anatomy.py` (gpuq.sh, on the GPU, job q0158, for the rewrite): the outcome the usual rule gives each kind of event, the padding walk, the padding sweep with MCC and the insertion rate, and every score per test speaker.
`results/reported.json` holds only figures read in the papers cited. Values are rounded once, half up, from the six decimals of the result files.

## Values

| Key | Value | Source |
|---|---|---|
| `align.all.0` | 87.8 | f1-anatomy.json, alignments / gap first, match 1 / all 39 phones at each place |
| `align.all.1` | 87.7 | f1-anatomy.json, alignments / pair first, match 0 / all 39 phones at each place |
| `align.all.2` | 87.8 | f1-anatomy.json, alignments / gap first, match 0 / all 39 phones at each place |
| `align.base.0` | 45.0 | f1-public.json, alignments / gap first, match 1 / base |
| `align.base.1` | 44.0 | f1-public.json, alignments / pair first, match 0 / base |
| `align.base.2` | 45.0 | f1-public.json, alignments / gap first, match 0 / base |
| `align.maxgap` | 1.7 | f1-public.json, largest /usual F1 under another alignment - usual F1/ |
| `align.maxgap.pad` | 1.5 | f1-anatomy.json, largest /usual F1 under another alignment - usual F1/ of the padded base and all 39 phones |
| `align.rand1.0` | 66.6 | f1-anatomy.json, alignments / gap first, match 1 / base, 1 random phone after each phone |
| `align.rand1.1` | 67.8 | f1-anatomy.json, alignments / pair first, match 0 / base, 1 random phone after each phone |
| `align.rand1.2` | 66.6 | f1-anatomy.json, alignments / gap first, match 0 / base, 1 random phone after each phone |
| `align.rel.0` | 63.3 | f1-public.json, alignments / gap first, match 1 / released |
| `align.rel.1` | 63.3 | f1-public.json, alignments / pair first, match 0 / released |
| `align.rel.2` | 63.3 | f1-public.json, alignments / gap first, match 0 / released |
| `align.retr.0` | 71.6 | f1-public.json, alignments / gap first, match 1 / retrieval |
| `align.retr.1` | 71.3 | f1-public.json, alignments / pair first, match 0 / retrieval |
| `align.retr.2` | 71.6 | f1-public.json, alignments / gap first, match 0 / retrieval |
| `align.retrother.0` | 70.3 | f1-public.json, alignments / gap first, match 1 / retrieval, other sentences only |
| `align.retrother.1` | 70.0 | f1-public.json, alignments / pair first, match 0 / retrieval, other sentences only |
| `align.retrother.2` | 70.2 | f1-public.json, alignments / gap first, match 0 / retrieval, other sentences only |
| `align.second.0` | 76.3 | f1-public.json, alignments / gap first, match 1 / base, second choice added |
| `align.second.1` | 74.1 | f1-public.json, alignments / pair first, match 0 / base, second choice added |
| `align.second.2` | 76.3 | f1-public.json, alignments / gap first, match 0 / base, second choice added |
| `align.text.0` | 42.5 | f1-public.json, alignments / gap first, match 1 / other learners' errors |
| `align.text.1` | 42.7 | f1-public.json, alignments / pair first, match 0 / other learners' errors |
| `align.text.2` | 42.3 | f1-public.json, alignments / gap first, match 0 / other learners' errors |
| `an.base.sub.fa` | 1 768 | f1-anatomy.json, anatomy / base / substitution: FA |
| `an.rand1.A` | 29 052 | f1-anatomy.json, anatomy / base, p=1 / A |
| `an.rand1.sub.added` | 1 711 | f1-anatomy.json, anatomy / base, p=1 / substitution: TR, other phone, added by padding |
| `an.rand1.sub.fa` | 87 | f1-anatomy.json, anatomy / base, p=1 / substitution: FA |
| `base.pad.strict` | -28.6 | f1-public.json, padding / base: strict at 1.0 - at 0 |
| `base.pad.usual` | +23.8 | f1-public.json, padding / base: usual at 1.0 - at 0 |
| `bound.all` | 87.8 | f1-public.json, corpus: 2(S + I) / (2(S + I) + D) |
| `c.rand1-base.mcc` | -0.02 [-0.03, -0.01] | f1-controls.json, paired differences / base, 1 random phone after each phone - base / MCC over places |
| `c.rand1-base.sd` | -22.9 [-30.4, -16.7] | f1-controls.json, paired differences / base, 1 random phone after each phone - base / strict with diagnosis F1 |
| `c.rand2-base.sd` | -23.6 [-31.6, -17.2] | f1-controls.json, paired differences / base, 2 random phones added - base / strict with diagnosis F1 |
| `c.rand4-base.mcc` | -0.07 [-0.11, -0.04] | f1-controls.json, paired differences / base, 4 random phones added - base / MCC over places |
| `c.rand4-base.sd` | -23.8 [-31.9, -17.4] | f1-controls.json, paired differences / base, 4 random phones added - base / strict with diagnosis F1 |
| `c.rel-base.sd` | +8.0 [+3.5, +11.3] | f1-controls.json, paired differences / released - base / strict with diagnosis F1 |
| `c.rel-text.sd` | +4.4 [-1.9, +10.5] | f1-controls.json, paired differences / released - other learners' errors / strict with diagnosis F1 |
| `c.retr-rel.sd` | -30.6 [-40.0, -21.5] | f1-controls.json, paired differences / retrieval - released / strict with diagnosis F1 |
| `check.gap.strict` | 0.04 | f1-public.json, check: /ours - published/, insertions counted |
| `check.gap.usual` | 0.60 | f1-public.json, check: /ours - published/, insertions not counted |
| `check.ours.strict` | 42.29 | f1-public.json, check / ours / insertions counted |
| `check.ours.usual` | 63.78 | f1-public.json, check / ours / insertions not counted |
| `check.pub.strict` | 42.32 | f1-public.json, check / published / insertions counted |
| `check.pub.usual` | 63.18 | f1-public.json, check / published / insertions not counted |
| `corpus.canonical` | 29 787 | f1-public.json, corpus / canonical phones |
| `corpus.correct` | 25 703 | f1-public.json, corpus: canonical phones - substitutions - deletions |
| `corpus.del` | 941 | f1-public.json, corpus / deletions |
| `corpus.errors` | 4 323 | f1-public.json, corpus: substitutions + deletions + insertions |
| `corpus.heard` | 29 085 | f1-public.json, corpus: events - deletions (phones heard) |
| `corpus.ins` | 239 | f1-public.json, corpus / insertions |
| `corpus.sub` | 3143 | f1-public.json, corpus / substitutions |
| `cv.ed.strict` | 42.60 | f1-public.json, check / variants / plain edit distance, ties by pairing / insertions counted |
| `cv.ed.usual` | 63.28 | f1-public.json, check / variants / plain edit distance, ties by pairing / insertions not counted |
| `cv.edgap.strict` | 42.23 | f1-public.json, check / variants / plain edit distance, ties by a gap / insertions counted |
| `cv.edgap.usual` | 63.28 | f1-public.json, check / variants / plain edit distance, ties by a gap / insertions not counted |
| `cv.gap.strict` | 42.32 | f1-public.json, check / variants / ties resolved by a gap / insertions counted |
| `cv.gap.usual` | 63.32 | f1-public.json, check / variants / ties resolved by a gap / insertions not counted |
| `cv.same.files` | 896 | f1-public.json, check / variants / same / files |
| `cv.same.strict` | 42.28 | f1-public.json, check / variants / files whose reference sequences are the same in both copies / insertions counted |
| `cv.same.usual` | 63.77 | f1-public.json, check / variants / files whose reference sequences are the same in both copies / insertions not counted |
| `cv.theirs.strict` | 42.27 | f1-public.json, check / variants / the file's own reference pairs / insertions counted |
| `cv.theirs.usual` | 63.78 | f1-public.json, check / variants / the file's own reference pairs / insertions not counted |
| `d.hup-base.heard.v` | -2.0 | f1-public.json, paired differences / huper29/huper_recognizer - base / heard phone F1 [0] |
| `d.hup-base.inter.v` | +0.7 | f1-public.json, paired differences / huper29/huper_recognizer - base / intermediate F1 [0] |
| `d.hup-base.per.v` | +5.0 | f1-public.json, paired differences / huper29/huper_recognizer - base / phone error rate [0] |
| `d.hup-base.places` | -0.8 [-3.6, +3.5] | f1-public.json, paired differences / huper29/huper_recognizer - base / places only F1 |
| `d.hup-base.strict` | -0.8 [-3.2, +2.5] | f1-public.json, paired differences / huper29/huper_recognizer - base / strict F1 |
| `d.hup-base.usual` | -0.6 [-3.1, +3.2] | f1-public.json, paired differences / huper29/huper_recognizer - base / usual F1 |
| `d.koel-base.heard.v` | +28.5 | f1-public.json, paired differences / KoelLabs/xlsr-english-01 - base / heard phone F1 [0] |
| `d.koel-base.inter.v` | +22.4 | f1-public.json, paired differences / KoelLabs/xlsr-english-01 - base / intermediate F1 [0] |
| `d.koel-base.per.v` | -12.3 | f1-public.json, paired differences / KoelLabs/xlsr-english-01 - base / phone error rate [0] |
| `d.koel-base.places` | +23.9 [+20.5, +27.4] | f1-public.json, paired differences / KoelLabs/xlsr-english-01 - base / places only F1 |
| `d.koel-base.strict` | +24.6 [+21.3, +28.0] | f1-public.json, paired differences / KoelLabs/xlsr-english-01 - base / strict F1 |
| `d.koel-base.usual` | +22.1 [+18.9, +25.4] | f1-public.json, paired differences / KoelLabs/xlsr-english-01 - base / usual F1 |
| `d.rand1-base.usual` | +23.9 [+16.2, +31.4] | f1-revision.json, paired differences / base, 1 random phone after each phone - base / usual F1 |
| `d.rand2-base.usual` | +24.7 [+16.8, +32.4] | f1-revision.json, paired differences / base, 2 random phones added - base / usual F1 |
| `d.rand4-base.usual` | +25.4 [+16.5, +33.6] | f1-revision.json, paired differences / base, 4 random phones added - base / usual F1 |
| `d.relpad-rel.strict` | -32.4 [-39.7, -23.5] | f1-revision.json, paired differences / released, 1 random phone after each phone - released / strict F1 |
| `d.relpad-rel.usual` | +17.2 [+9.8, +25.8] | f1-revision.json, paired differences / released, 1 random phone after each phone - released / usual F1 |
| `d.retr-rel.usual.abs` | 7.7 | f1-public.json, paired differences / retrieval - released / usual F1 [0], absolute |
| `d.retr-retrother.usual` | +1.3 [+0.4, +2.4] | f1-public.json, paired differences / retrieval - retrieval, other sentences only / usual F1 |
| `d.tx-base.heard.v` | +1.4 | f1-public.json, paired differences / vitouphy/wav2vec2-xls-r-300m-timit-phoneme - base / heard phone F1 [0] |
| `d.tx-base.inter.v` | +2.6 | f1-public.json, paired differences / vitouphy/wav2vec2-xls-r-300m-timit-phoneme - base / intermediate F1 [0] |
| `d.tx-base.per.v` | +2.8 | f1-public.json, paired differences / vitouphy/wav2vec2-xls-r-300m-timit-phoneme - base / phone error rate [0] |
| `d.tx-base.places` | +1.7 [-0.7, +5.2] | f1-public.json, paired differences / vitouphy/wav2vec2-xls-r-300m-timit-phoneme - base / places only F1 |
| `d.tx-base.strict` | +1.9 [-0.3, +5.0] | f1-public.json, paired differences / vitouphy/wav2vec2-xls-r-300m-timit-phoneme - base / strict F1 |
| `d.tx-base.usual` | +1.7 [-0.7, +5.0] | f1-public.json, paired differences / vitouphy/wav2vec2-xls-r-300m-timit-phoneme - base / usual F1 |
| `d.txb-base.heard.v` | +0.8 | f1-public.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - base / heard phone F1 [0] |
| `d.txb-base.inter.v` | -1.1 | f1-public.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - base / intermediate F1 [0] |
| `d.txb-base.per.v` | +7.9 | f1-public.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - base / phone error rate [0] |
| `d.txb-base.places` | +1.7 [-0.8, +5.4] | f1-public.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - base / places only F1 |
| `d.txb-base.strict` | -2.4 [-4.3, +1.0] | f1-public.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - base / strict F1 |
| `d.txb-base.usual` | +3.2 [+0.5, +7.1] | f1-public.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - base / usual F1 |
| `d.txb-tx.strict` | -4.3 [-5.7, -2.7] | f1-revision.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - vitouphy/wav2vec2-xls-r-300m-timit-phoneme / strict F1 |
| `d.txb-tx.usual` | +1.5 [+0.4, +3.0] | f1-revision.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - vitouphy/wav2vec2-xls-r-300m-timit-phoneme / usual F1 |
| `dg.del.0.1.heard` | 71.9 | f1-controls.json, outputs / oracle, deletions 0.1 / heard phone F1 [0] |
| `dg.del.0.1.inter` | 76.8 | f1-controls.json, outputs / oracle, deletions 0.1 / intermediate F1 [0] |
| `dg.del.0.1.mcc` | 0.74 | f1-controls.json, outputs / oracle, deletions 0.1 / MCC over places [0] |
| `dg.del.0.1.places` | 75.7 | f1-controls.json, outputs / oracle, deletions 0.1 / places only F1 [0] |
| `dg.del.0.1.sd` | 64.3 | f1-controls.json, outputs / oracle, deletions 0.1 / strict with diagnosis F1 [0] |
| `dg.del.0.1.strict` | 75.2 | f1-controls.json, outputs / oracle, deletions 0.1 / strict F1 [0] |
| `dg.del.0.1.usual` | 76.8 | f1-controls.json, outputs / oracle, deletions 0.1 / usual F1 [0] |
| `dg.del.0.4.heard` | 32.5 | f1-controls.json, outputs / oracle, deletions 0.4 / heard phone F1 [0] |
| `dg.del.0.4.inter` | 44.6 | f1-controls.json, outputs / oracle, deletions 0.4 / intermediate F1 [0] |
| `dg.del.0.4.mcc` | 0.40 | f1-controls.json, outputs / oracle, deletions 0.4 / MCC over places [0] |
| `dg.del.0.4.places` | 43.8 | f1-controls.json, outputs / oracle, deletions 0.4 / places only F1 [0] |
| `dg.del.0.4.sd` | 22.9 | f1-controls.json, outputs / oracle, deletions 0.4 / strict with diagnosis F1 [0] |
| `dg.del.0.4.strict` | 43.5 | f1-controls.json, outputs / oracle, deletions 0.4 / strict F1 [0] |
| `dg.del.0.4.usual` | 44.6 | f1-controls.json, outputs / oracle, deletions 0.4 / usual F1 [0] |
| `dg.ins.0.1.heard` | 96.7 | f1-controls.json, outputs / oracle, insertions 0.1 / heard phone F1 [0] |
| `dg.ins.0.1.inter` | 73.9 | f1-controls.json, outputs / oracle, insertions 0.1 / intermediate F1 [0] |
| `dg.ins.0.1.mcc` | 0.99 | f1-controls.json, outputs / oracle, insertions 0.1 / MCC over places [0] |
| `dg.ins.0.1.places` | 98.9 | f1-controls.json, outputs / oracle, insertions 0.1 / places only F1 [0] |
| `dg.ins.0.1.sd` | 64.3 | f1-controls.json, outputs / oracle, insertions 0.1 / strict with diagnosis F1 [0] |
| `dg.ins.0.1.strict` | 73.4 | f1-controls.json, outputs / oracle, insertions 0.1 / strict F1 [0] |
| `dg.ins.0.1.usual` | 99.5 | f1-controls.json, outputs / oracle, insertions 0.1 / usual F1 [0] |
| `dg.ins.0.4.heard` | 93.8 | f1-controls.json, outputs / oracle, insertions 0.4 / heard phone F1 [0] |
| `dg.ins.0.4.inter` | 42.4 | f1-controls.json, outputs / oracle, insertions 0.4 / intermediate F1 [0] |
| `dg.ins.0.4.mcc` | 0.98 | f1-controls.json, outputs / oracle, insertions 0.4 / MCC over places [0] |
| `dg.ins.0.4.places` | 98.0 | f1-controls.json, outputs / oracle, insertions 0.4 / places only F1 [0] |
| `dg.ins.0.4.sd` | 25.6 | f1-controls.json, outputs / oracle, insertions 0.4 / strict with diagnosis F1 [0] |
| `dg.ins.0.4.strict` | 42.0 | f1-controls.json, outputs / oracle, insertions 0.4 / strict F1 [0] |
| `dg.ins.0.4.usual` | 99.4 | f1-controls.json, outputs / oracle, insertions 0.4 / usual F1 [0] |
| `dg.ins.drop.inter` | -57.3 [-63.3, -50.3] | f1-controls.json, degradation / insertions / level - oracle / 0.4 / intermediate F1 |
| `dg.ins.drop.mcc` | -0.02 [-0.02, -0.01] | f1-controls.json, degradation / insertions / level - oracle / 0.4 / MCC over places |
| `dg.ins.drop.sd` | -68.4 [-74.9, -61.6] | f1-controls.json, degradation / insertions / level - oracle / 0.4 / strict with diagnosis F1 |
| `dg.ins.drop.strict` | -56.3 [-63.0, -48.3] | f1-controls.json, degradation / insertions / level - oracle / 0.4 / strict F1 |
| `dg.ins.heard.max` | 4.2 | f1-controls.json: largest /level - oracle/ of the heard-phone F1 under insertions (points) |
| `dg.ins.places.max` | 1.5 | f1-controls.json: largest /level - oracle/ of the places-only F1 under insertions (points) |
| `dg.ins.usual.max` | 0.3 | f1-controls.json: largest /level - oracle/ of the usual F1 under insertions (points) |
| `dg.mono.heard` | subst., ins., del. | f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero |
| `dg.mono.inter` | subst., ins., del. | f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero |
| `dg.mono.mcc` | subst., ins., del. | f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero |
| `dg.mono.places` | subst., ins., del. | f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero |
| `dg.mono.sd` | subst., ins., del. | f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero |
| `dg.mono.strict` | subst., ins., del. | f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero |
| `dg.mono.usual` | subst., del. | f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero |
| `dg.oracle.heard` | 98.0 | f1-controls.json, outputs / oracle (annotators' heard phones) / heard phone F1 [0] |
| `dg.oracle.inter` | 99.7 | f1-controls.json, outputs / oracle (annotators' heard phones) / intermediate F1 [0] |
| `dg.oracle.mcc` | 0.99 | f1-controls.json, outputs / oracle (annotators' heard phones) / MCC over places [0] |
| `dg.oracle.places` | 99.5 | f1-controls.json, outputs / oracle (annotators' heard phones) / places only F1 [0] |
| `dg.oracle.sd` | 94.0 | f1-controls.json, outputs / oracle (annotators' heard phones) / strict with diagnosis F1 [0] |
| `dg.oracle.strict` | 98.3 | f1-controls.json, outputs / oracle (annotators' heard phones) / strict F1 [0] |
| `dg.oracle.usual` | 99.7 | f1-controls.json, outputs / oracle (annotators' heard phones) / usual F1 [0] |
| `dg.sub.0.1.heard` | 70.2 | f1-controls.json, outputs / oracle, substitutions 0.1 / heard phone F1 [0] |
| `dg.sub.0.1.inter` | 76.8 | f1-controls.json, outputs / oracle, substitutions 0.1 / intermediate F1 [0] |
| `dg.sub.0.1.mcc` | 0.73 | f1-controls.json, outputs / oracle, substitutions 0.1 / MCC over places [0] |
| `dg.sub.0.1.places` | 75.5 | f1-controls.json, outputs / oracle, substitutions 0.1 / places only F1 [0] |
| `dg.sub.0.1.sd` | 65.9 | f1-controls.json, outputs / oracle, substitutions 0.1 / strict with diagnosis F1 [0] |
| `dg.sub.0.1.strict` | 75.0 | f1-controls.json, outputs / oracle, substitutions 0.1 / strict F1 [0] |
| `dg.sub.0.1.usual` | 76.8 | f1-controls.json, outputs / oracle, substitutions 0.1 / usual F1 [0] |
| `dg.sub.0.4.heard` | 29.4 | f1-controls.json, outputs / oracle, substitutions 0.4 / heard phone F1 [0] |
| `dg.sub.0.4.inter` | 44.6 | f1-controls.json, outputs / oracle, substitutions 0.4 / intermediate F1 [0] |
| `dg.sub.0.4.mcc` | 0.39 | f1-controls.json, outputs / oracle, substitutions 0.4 / MCC over places [0] |
| `dg.sub.0.4.places` | 43.3 | f1-controls.json, outputs / oracle, substitutions 0.4 / places only F1 [0] |
| `dg.sub.0.4.sd` | 25.3 | f1-controls.json, outputs / oracle, substitutions 0.4 / strict with diagnosis F1 [0] |
| `dg.sub.0.4.strict` | 42.7 | f1-controls.json, outputs / oracle, substitutions 0.4 / strict F1 [0] |
| `dg.sub.0.4.usual` | 45.1 | f1-controls.json, outputs / oracle, substitutions 0.4 / usual F1 [0] |
| `draws.key` | 10 000 | f1-key.json, draws |
| `err.canon` | 13.7 | f1-public.json, corpus: (substitutions + deletions) / canonical phones |
| `est.m` | 54 | entries of the key table |
| `est.n` | 31 | count of established entries of the key table |
| `est.n95` | 34 | count of key-table entries whose 95 % interval excludes zero |
| `fam.m` | 54 | f1-key.json, family / m |
| `files.all` | 900 | f1-public.json, corpus / test files |
| `files.seen` | 896 | f1-public.json, corpus / test files whose sentence a training learner read |
| `files.unseen` | 4 | f1-public.json, corpus: test files - those whose sentence a training learner read |
| `geng.crctc.f1` | 58.45 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row CRCTC |
| `geng.crctc.ins` | 2.05 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row CRCTC, column INS |
| `geng.crctc.per` | 14.01 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row CRCTC |
| `geng.crottc.der` | 22.06 | reported.json: Geng et al., arXiv:2604.22133v1, Table 3, row CROTTC, column EDR (diagnosis error rate) |
| `geng.crottc.f1` | 62.39 | reported.json: Geng et al., arXiv:2604.22133v1, Tables 3 and 4(a), row CROTTC |
| `geng.crottc.ins` | 7.76 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row CROTTC, column INS |
| `geng.crottc.per` | 17.48 | reported.json: Geng et al., arXiv:2604.22133v1, Tables 3 and 4(a), row CROTTC |
| `geng.ctc.f1` | 57.89 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row CTC |
| `geng.ctc.ins` | 2.21 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row CTC, column INS |
| `geng.ctc.per` | 14.45 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row CTC |
| `geng.if.der` | 27.47 | reported.json: Geng et al., arXiv:2604.22133v1, Table 3, row CROTTC-IF, column EDR (diagnosis error rate) |
| `geng.if.f1` | 71.77 | reported.json: Geng et al., arXiv:2604.22133v1, Table 3, row CROTTC-IF |
| `geng.if.per` | 46.52 | reported.json: Geng et al., arXiv:2604.22133v1, Table 3, row CROTTC-IF |
| `geng.ottc.der` | 22.12 | reported.json: Geng et al., arXiv:2604.22133v1, Table 3, row OTTC, column EDR (diagnosis error rate) |
| `geng.ottc.f1` | 63.18 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row OTTC |
| `geng.ottc.ins` | 8.31 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row OTTC, column INS |
| `geng.ottc.per` | 18.35 | reported.json: Geng et al., arXiv:2604.22133v1, Table 4(a), row OTTC |
| `geng.ottc.per3` | 18.07 | reported.json: Geng et al., arXiv:2604.22133v1, Table 3, row OTTC (Table 4(a) gives 18.35 for the same model) |
| `hup.pad.strict` | -25.9 | f1-public.json, padding / huper29/huper_recognizer: strict at 1.0 - at 0 |
| `hup.pad.usual` | +17.4 | f1-public.json, padding / huper29/huper_recognizer: usual at 1.0 - at 0 |
| `i.all.usual` | 87.7 [82.5, 92.7] | f1-public.json, intervals / all 39 phones at each place / usual F1 |
| `i.base.places` | 40.4 [29.3, 53.3] | f1-public.json, intervals / base / places only F1 |
| `i.base.strict` | 38.8 [28.7, 50.8] | f1-public.json, intervals / base / strict F1 |
| `i.base.usual` | 44.3 [33.7, 56.4] | f1-public.json, intervals / base / usual F1 |
| `i.hup.places` | 39.6 [28.6, 51.2] | f1-public.json, intervals / huper29/huper_recognizer / places only F1 |
| `i.hup.strict` | 37.9 [27.3, 49.2] | f1-public.json, intervals / huper29/huper_recognizer / strict F1 |
| `i.hup.usual` | 43.7 [33.3, 54.4] | f1-public.json, intervals / huper29/huper_recognizer / usual F1 |
| `i.koel.places` | 64.2 [51.9, 74.9] | f1-public.json, intervals / KoelLabs/xlsr-english-01 / places only F1 |
| `i.koel.strict` | 63.3 [51.9, 73.4] | f1-public.json, intervals / KoelLabs/xlsr-english-01 / strict F1 |
| `i.koel.usual` | 66.4 [55.0, 76.4] | f1-public.json, intervals / KoelLabs/xlsr-english-01 / usual F1 |
| `i.retr.strict` | 4.8 [2.8, 7.3] | f1-public.json, intervals / retrieval / strict F1 |
| `i.text.usual` | 43.0 [34.4, 52.3] | f1-public.json, intervals / other learners' errors / usual F1 |
| `i.tx.places` | 42.1 [30.9, 54.6] | f1-public.json, intervals / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / places only F1 |
| `i.tx.strict` | 40.6 [30.4, 52.4] | f1-public.json, intervals / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / strict F1 |
| `i.tx.usual` | 46.0 [35.2, 57.5] | f1-public.json, intervals / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / usual F1 |
| `i.txb.places` | 42.1 [31.0, 54.4] | f1-public.json, intervals / jimregan/wav2vec2-xls-r-300m-phoneme-timit / places only F1 |
| `i.txb.strict` | 36.4 [26.8, 47.8] | f1-public.json, intervals / jimregan/wav2vec2-xls-r-300m-phoneme-timit / strict F1 |
| `i.txb.usual` | 47.5 [36.6, 58.9] | f1-public.json, intervals / jimregan/wav2vec2-xls-r-300m-phoneme-timit / usual F1 |
| `k.base-prior.heard.ci` | [-11.3, +11.6] | f1-key.json, paired differences / base - phone prior / heard phone F1 [1, 2] |
| `k.base-prior.heard.vstar` | -0.2\phantom{^{* | f1-key.json, paired differences / base - phone prior / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-prior.mcc.ci` | [-0.11, +0.12] | f1-key.json, paired differences / base - phone prior / MCC over places [1, 2] |
| `k.base-prior.mcc.vstar` | +0.01\phantom{^{* | f1-key.json, paired differences / base - phone prior / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-prior.places.ci` | [-9.8, +11.9] | f1-key.json, paired differences / base - phone prior / places only F1 [1, 2] |
| `k.base-prior.places.vstar` | +1.0\phantom{^{* | f1-key.json, paired differences / base - phone prior / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-prior.sd.ci` | [-15.0, +4.8] | f1-key.json, paired differences / base - phone prior / strict with diagnosis F1 [1, 2] |
| `k.base-prior.sd.vstar` | -5.4\phantom{^{* | f1-key.json, paired differences / base - phone prior / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-prior.strict.ci` | [-9.6, +10.5] | f1-key.json, paired differences / base - phone prior / strict F1 [1, 2] |
| `k.base-prior.strict.vstar` | +0.5\phantom{^{* | f1-key.json, paired differences / base - phone prior / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-prior.usual.ci` | [-6.6, +10.9] | f1-key.json, paired differences / base - phone prior / usual F1 [1, 2] |
| `k.base-prior.usual.vstar` | +2.5\phantom{^{* | f1-key.json, paired differences / base - phone prior / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-text.heard.ci` | [-6.6, +6.3] | f1-key.json, paired differences / base - other learners' errors / heard phone F1 [1, 2] |
| `k.base-text.heard.vstar` | +0.5\phantom{^{* | f1-key.json, paired differences / base - other learners' errors / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-text.mcc.ci` | [-0.08, +0.06] | f1-key.json, paired differences / base - other learners' errors / MCC over places [1, 2] |
| `k.base-text.mcc.vstar` | -0.00\phantom{^{* | f1-key.json, paired differences / base - other learners' errors / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-text.places.ci` | [-7.0, +4.3] | f1-key.json, paired differences / base - other learners' errors / places only F1 [1, 2] |
| `k.base-text.places.vstar` | -0.3\phantom{^{* | f1-key.json, paired differences / base - other learners' errors / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-text.sd.ci` | [-9.5, +1.4] | f1-key.json, paired differences / base - other learners' errors / strict with diagnosis F1 [1, 2] |
| `k.base-text.sd.vstar` | -3.5\phantom{^{* | f1-key.json, paired differences / base - other learners' errors / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-text.strict.ci` | [-6.8, +3.1] | f1-key.json, paired differences / base - other learners' errors / strict F1 [1, 2] |
| `k.base-text.strict.vstar` | -1.1\phantom{^{* | f1-key.json, paired differences / base - other learners' errors / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.base-text.usual.ci` | [-4.3, +5.2] | f1-key.json, paired differences / base - other learners' errors / usual F1 [1, 2] |
| `k.base-text.usual.vstar` | +1.3\phantom{^{* | f1-key.json, paired differences / base - other learners' errors / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand1-base.heard.ci` | [-6.8, +0.2] | f1-key.json, paired differences / base, 1 random phone after each phone - base / heard phone F1 [1, 2] |
| `k.rand1-base.heard.vstar` | -3.2\phantom{^{* | f1-key.json, paired differences / base, 1 random phone after each phone - base / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand1-base.mcc` | -0.02 [-0.03, -0.01] | f1-key.json, paired differences / base, 1 random phone after each phone - base / MCC over places |
| `k.rand1-base.mcc.ci` | [-0.03, -0.01] | f1-key.json, paired differences / base, 1 random phone after each phone - base / MCC over places [1, 2] |
| `k.rand1-base.mcc.vstar` | -0.02^{* | f1-key.json, paired differences / base, 1 random phone after each phone - base / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand1-base.nec2` | +0.02 [+0.01, +0.04] | f1-key.json, paired differences / base, 1 random phone after each phone - base / NEC_2 over places |
| `k.rand1-base.necb` | +0.03 [+0.02, +0.04] | f1-key.json, paired differences / base, 1 random phone after each phone - base / NEC_b over places |
| `k.rand1-base.places.ci` | [-2.7, -1.0] | f1-key.json, paired differences / base, 1 random phone after each phone - base / places only F1 [1, 2] |
| `k.rand1-base.places.vstar` | -1.8^{* | f1-key.json, paired differences / base, 1 random phone after each phone - base / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand1-base.sd.ci` | [-29.9, -16.8] | f1-key.json, paired differences / base, 1 random phone after each phone - base / strict with diagnosis F1 [1, 2] |
| `k.rand1-base.sd.vstar` | -22.9^{* | f1-key.json, paired differences / base, 1 random phone after each phone - base / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand1-base.strict.ci` | [-35.0, -21.9] | f1-key.json, paired differences / base, 1 random phone after each phone - base / strict F1 [1, 2] |
| `k.rand1-base.strict.vstar` | -28.6^{* | f1-key.json, paired differences / base, 1 random phone after each phone - base / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand1-base.usual.ci` | [+16.2, +31.5] | f1-key.json, paired differences / base, 1 random phone after each phone - base / usual F1 [1, 2] |
| `k.rand1-base.usual.vstar` | +23.9^{* | f1-key.json, paired differences / base, 1 random phone after each phone - base / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand4-base.heard.ci` | [+1.5, +13.4] | f1-key.json, paired differences / base, 4 random phones added - base / heard phone F1 [1, 2] |
| `k.rand4-base.heard.same` | 5 | f1-anatomy.json, by speaker: speakers sharing the commoner sign, rand4-base, heard |
| `k.rand4-base.heard.v` | +7.7 | f1-key.json, paired differences / base, 4 random phones added - base / heard phone F1 [0] |
| `k.rand4-base.heard.vstar` | +7.7\phantom{^{* | f1-key.json, paired differences / base, 4 random phones added - base / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand4-base.mcc.ci` | [-0.11, -0.04] | f1-key.json, paired differences / base, 4 random phones added - base / MCC over places [1, 2] |
| `k.rand4-base.mcc.vstar` | -0.07^{* | f1-key.json, paired differences / base, 4 random phones added - base / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand4-base.places.ci` | [-10.1, -4.6] | f1-key.json, paired differences / base, 4 random phones added - base / places only F1 [1, 2] |
| `k.rand4-base.places.vstar` | -7.2^{* | f1-key.json, paired differences / base, 4 random phones added - base / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand4-base.sd.ci` | [-31.4, -17.4] | f1-key.json, paired differences / base, 4 random phones added - base / strict with diagnosis F1 [1, 2] |
| `k.rand4-base.sd.vstar` | -23.8^{* | f1-key.json, paired differences / base, 4 random phones added - base / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand4-base.strict.ci` | [-46.8, -27.1] | f1-key.json, paired differences / base, 4 random phones added - base / strict F1 [1, 2] |
| `k.rand4-base.strict.vstar` | -36.2^{* | f1-key.json, paired differences / base, 4 random phones added - base / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rand4-base.usual.ci` | [+16.5, +33.7] | f1-key.json, paired differences / base, 4 random phones added - base / usual F1 [1, 2] |
| `k.rand4-base.usual.vstar` | +25.4^{* | f1-key.json, paired differences / base, 4 random phones added - base / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-base.heard.ci` | [+19.5, +27.0] | f1-key.json, paired differences / released - base / heard phone F1 [1, 2] |
| `k.rel-base.heard.vstar` | +23.5^{* | f1-key.json, paired differences / released - base / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-base.mcc` | +0.16 [+0.11, +0.20] | f1-key.json, paired differences / released - base / MCC over places |
| `k.rel-base.mcc.ci` | [+0.11, +0.20] | f1-key.json, paired differences / released - base / MCC over places [1, 2] |
| `k.rel-base.mcc.vstar` | +0.16^{* | f1-key.json, paired differences / released - base / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-base.nec2` | -0.17 [-0.21, -0.11] | f1-key.json, paired differences / released - base / NEC_2 over places |
| `k.rel-base.necb` | -0.09 [-0.13, -0.03] | f1-key.json, paired differences / released - base / NEC_b over places |
| `k.rel-base.places.ci` | [+6.9, +15.2] | f1-key.json, paired differences / released - base / places only F1 [1, 2] |
| `k.rel-base.places.vstar` | +12.1^{* | f1-key.json, paired differences / released - base / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-base.sd.ci` | [+3.4, +11.3] | f1-key.json, paired differences / released - base / strict with diagnosis F1 [1, 2] |
| `k.rel-base.sd.vstar` | +8.0^{* | f1-key.json, paired differences / released - base / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-base.strict.ci` | [-0.4, +6.5] | f1-key.json, paired differences / released - base / strict F1 [1, 2] |
| `k.rel-base.strict.same` | 5 | f1-anatomy.json, by speaker: speakers sharing the commoner sign, rel-base, strict |
| `k.rel-base.strict.vstar` | +3.5\phantom{^{* | f1-key.json, paired differences / released - base / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-base.usual.ci` | [+16.1, +23.5] | f1-key.json, paired differences / released - base / usual F1 [1, 2] |
| `k.rel-base.usual.vstar` | +19.5^{* | f1-key.json, paired differences / released - base / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-prior.heard.ci` | [+11.6, +34.4] | f1-key.json, paired differences / released - phone prior / heard phone F1 [1, 2] |
| `k.rel-prior.heard.vstar` | +23.3^{* | f1-key.json, paired differences / released - phone prior / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-prior.mcc` | +0.17 [+0.03, +0.29] | f1-key.json, paired differences / released - phone prior / MCC over places |
| `k.rel-prior.mcc.ci` | [+0.03, +0.29] | f1-key.json, paired differences / released - phone prior / MCC over places [1, 2] |
| `k.rel-prior.mcc.vstar` | +0.17^{* | f1-key.json, paired differences / released - phone prior / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-prior.nec2` | -0.17 [-0.32, -0.01] | f1-key.json, paired differences / released - phone prior / NEC_2 over places |
| `k.rel-prior.necb` | -0.11 [-0.28, +0.06] | f1-key.json, paired differences / released - phone prior / NEC_b over places |
| `k.rel-prior.places.ci` | [+0.5, +24.3] | f1-key.json, paired differences / released - phone prior / places only F1 [1, 2] |
| `k.rel-prior.places.vstar` | +13.1\phantom{^{* | f1-key.json, paired differences / released - phone prior / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-prior.sd.ci` | [-8.8, +14.4] | f1-key.json, paired differences / released - phone prior / strict with diagnosis F1 [1, 2] |
| `k.rel-prior.sd.vstar` | +2.5\phantom{^{* | f1-key.json, paired differences / released - phone prior / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-prior.strict.ci` | [-6.9, +14.8] | f1-key.json, paired differences / released - phone prior / strict F1 [1, 2] |
| `k.rel-prior.strict.vstar` | +4.0\phantom{^{* | f1-key.json, paired differences / released - phone prior / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-prior.usual.ci` | [+13.8, +28.4] | f1-key.json, paired differences / released - phone prior / usual F1 [1, 2] |
| `k.rel-prior.usual.vstar` | +22.0^{* | f1-key.json, paired differences / released - phone prior / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-text.heard.ci` | [+17.8, +28.8] | f1-key.json, paired differences / released - other learners' errors / heard phone F1 [1, 2] |
| `k.rel-text.heard.vstar` | +23.9^{* | f1-key.json, paired differences / released - other learners' errors / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-text.mcc` | +0.16 [+0.08, +0.22] | f1-key.json, paired differences / released - other learners' errors / MCC over places |
| `k.rel-text.mcc.ci` | [+0.08, +0.22] | f1-key.json, paired differences / released - other learners' errors / MCC over places [1, 2] |
| `k.rel-text.mcc.vstar` | +0.16^{* | f1-key.json, paired differences / released - other learners' errors / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-text.nec2` | -0.20 [-0.28, -0.10] | f1-key.json, paired differences / released - other learners' errors / NEC_2 over places |
| `k.rel-text.nec2.v` | -0.20 | f1-key.json, paired differences / released - other learners' errors / NEC_2 over places [0] |
| `k.rel-text.necb` | -0.03 [-0.13, +0.08] | f1-key.json, paired differences / released - other learners' errors / NEC_b over places |
| `k.rel-text.necb.v` | -0.03 | f1-key.json, paired differences / released - other learners' errors / NEC_b over places [0] |
| `k.rel-text.places.ci` | [+4.2, +16.4] | f1-key.json, paired differences / released - other learners' errors / places only F1 [1, 2] |
| `k.rel-text.places.vstar` | +11.8^{* | f1-key.json, paired differences / released - other learners' errors / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-text.sd.ci` | [-2.1, +10.4] | f1-key.json, paired differences / released - other learners' errors / strict with diagnosis F1 [1, 2] |
| `k.rel-text.sd.vstar` | +4.4\phantom{^{* | f1-key.json, paired differences / released - other learners' errors / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-text.strict.ci` | [-3.6, +7.0] | f1-key.json, paired differences / released - other learners' errors / strict F1 [1, 2] |
| `k.rel-text.strict.vstar` | +2.5\phantom{^{* | f1-key.json, paired differences / released - other learners' errors / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.rel-text.usual.ci` | [+16.2, +23.3] | f1-key.json, paired differences / released - other learners' errors / usual F1 [1, 2] |
| `k.rel-text.usual.vstar` | +20.8^{* | f1-key.json, paired differences / released - other learners' errors / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.relpad-rel.heard.ci` | [-7.9, +0.7] | f1-key.json, paired differences / released, 1 random phone after each phone - released / heard phone F1 [1, 2] |
| `k.relpad-rel.heard.vstar` | -3.4\phantom{^{* | f1-key.json, paired differences / released, 1 random phone after each phone - released / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.relpad-rel.mcc.ci` | [-0.03, -0.01] | f1-key.json, paired differences / released, 1 random phone after each phone - released / MCC over places [1, 2] |
| `k.relpad-rel.mcc.vstar` | -0.02^{* | f1-key.json, paired differences / released, 1 random phone after each phone - released / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.relpad-rel.places.ci` | [-3.4, -1.6] | f1-key.json, paired differences / released, 1 random phone after each phone - released / places only F1 [1, 2] |
| `k.relpad-rel.places.vstar` | -2.6^{* | f1-key.json, paired differences / released, 1 random phone after each phone - released / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.relpad-rel.sd.ci` | [-39.9, -22.0] | f1-key.json, paired differences / released, 1 random phone after each phone - released / strict with diagnosis F1 [1, 2] |
| `k.relpad-rel.sd.vstar` | -31.0^{* | f1-key.json, paired differences / released, 1 random phone after each phone - released / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.relpad-rel.strict.ci` | [-39.6, -23.6] | f1-key.json, paired differences / released, 1 random phone after each phone - released / strict F1 [1, 2] |
| `k.relpad-rel.strict.vstar` | -32.4^{* | f1-key.json, paired differences / released, 1 random phone after each phone - released / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.relpad-rel.usual.ci` | [+10.0, +25.5] | f1-key.json, paired differences / released, 1 random phone after each phone - released / usual F1 [1, 2] |
| `k.relpad-rel.usual.vstar` | +17.2^{* | f1-key.json, paired differences / released, 1 random phone after each phone - released / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.retr-rel.heard.ci` | [-7.7, +7.9] | f1-key.json, paired differences / retrieval - released / heard phone F1 [1, 2] |
| `k.retr-rel.heard.vstar` | -0.1\phantom{^{* | f1-key.json, paired differences / retrieval - released / heard phone F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.retr-rel.mcc` | -0.25 [-0.30, -0.19] | f1-key.json, paired differences / retrieval - released / MCC over places |
| `k.retr-rel.mcc.ci` | [-0.30, -0.19] | f1-key.json, paired differences / retrieval - released / MCC over places [1, 2] |
| `k.retr-rel.mcc.vstar` | -0.25^{* | f1-key.json, paired differences / retrieval - released / MCC over places [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.retr-rel.nec2` | +0.26 [+0.18, +0.34] | f1-key.json, paired differences / retrieval - released / NEC_2 over places |
| `k.retr-rel.necb` | +0.28 [+0.20, +0.35] | f1-key.json, paired differences / retrieval - released / NEC_b over places |
| `k.retr-rel.places.ci` | [-32.0, -21.5] | f1-key.json, paired differences / retrieval - released / places only F1 [1, 2] |
| `k.retr-rel.places.vstar` | -27.7^{* | f1-key.json, paired differences / retrieval - released / places only F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.retr-rel.sd.ci` | [-39.6, -21.6] | f1-key.json, paired differences / retrieval - released / strict with diagnosis F1 [1, 2] |
| `k.retr-rel.sd.vstar` | -30.6^{* | f1-key.json, paired differences / retrieval - released / strict with diagnosis F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.retr-rel.strict.ci` | [-47.9, -26.8] | f1-key.json, paired differences / retrieval - released / strict F1 [1, 2] |
| `k.retr-rel.strict.vstar` | -37.4^{* | f1-key.json, paired differences / retrieval - released / strict F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.retr-rel.usual.ci` | [+0.4, +16.0] | f1-key.json, paired differences / retrieval - released / usual F1 [1, 2] |
| `k.retr-rel.usual.same` | 5 | f1-anatomy.json, by speaker: speakers sharing the commoner sign, retr-rel, usual |
| `k.retr-rel.usual.vstar` | +7.7\phantom{^{* | f1-key.json, paired differences / retrieval - released / usual F1 [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers |
| `k.retr-retrother.usual.v` | +1.3 | f1-key.json, paired differences / retrieval - retrieval, other sentences only / usual F1 [0] |
| `k.txb-tx.mcc.same` | 3 | f1-anatomy.json, by speaker: speakers sharing the commoner sign, txb-tx, mcc |
| `k.txb-tx.strict.v` | -4.3 | f1-key.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - vitouphy/wav2vec2-xls-r-300m-timit-phoneme / strict F1 [0] |
| `k.txb-tx.usual.v` | +1.5 | f1-key.json, paired differences / jimregan/wav2vec2-xls-r-300m-phoneme-timit - vitouphy/wav2vec2-xls-r-300m-timit-phoneme / usual F1 [0] |
| `ko.all.ins.v` | 3894.1 | f1-key.json, outputs / all 39 phones at each place / insertion rate [0] |
| `ko.all.mcc` | -0.00 [-0.01, 0.00] | f1-key.json, outputs / all 39 phones at each place / MCC over places |
| `ko.all.nec2` | 1.00 [1.00, 1.00] | f1-key.json, outputs / all 39 phones at each place / NEC_2 over places |
| `ko.all.necb` | 1.00 [1.00, 1.00] | f1-key.json, outputs / all 39 phones at each place / NEC_b over places |
| `ko.base.ins.v` | 3.0 | f1-key.json, outputs / base / insertion rate [0] |
| `ko.base.mcc` | 0.30 [0.19, 0.42] | f1-key.json, outputs / base / MCC over places |
| `ko.base.nec2` | 0.80 [0.69, 0.91] | f1-key.json, outputs / base / NEC_2 over places |
| `ko.base.necb` | 0.67 [0.55, 0.78] | f1-key.json, outputs / base / NEC_b over places |
| `ko.empty.ins.v` | 0.0 | f1-key.json, outputs / empty output / insertion rate [0] |
| `ko.empty.mcc` | 0.00 [0.00, 0.00] | f1-key.json, outputs / empty output / MCC over places |
| `ko.empty.nec2` | 2.00 [2.00, 2.00] | f1-key.json, outputs / empty output / NEC_2 over places |
| `ko.empty.necb` | 1.00 [1.00, 1.00] | f1-key.json, outputs / empty output / NEC_b over places |
| `ko.oracle.ins.v` | 0.0 | f1-key.json, outputs / oracle (annotators' heard phones) / insertion rate [0] |
| `ko.oracle.mcc` | 0.99 [0.99, 1.00] | f1-key.json, outputs / oracle (annotators' heard phones) / MCC over places |
| `ko.oracle.nec2` | 0.01 [0.00, 0.02] | f1-key.json, outputs / oracle (annotators' heard phones) / NEC_2 over places |
| `ko.oracle.necb` | 0.01 [0.00, 0.02] | f1-key.json, outputs / oracle (annotators' heard phones) / NEC_b over places |
| `ko.prior.ins.v` | 3.2 | f1-key.json, outputs / phone prior / insertion rate [0] |
| `ko.prior.mcc` | 0.29 [0.25, 0.33] | f1-key.json, outputs / phone prior / MCC over places |
| `ko.prior.nec2` | 0.81 [0.75, 0.85] | f1-key.json, outputs / phone prior / NEC_2 over places |
| `ko.prior.necb` | 0.69 [0.64, 0.74] | f1-key.json, outputs / phone prior / NEC_b over places |
| `ko.rand1.ins.v` | 99.9 | f1-key.json, outputs / base, 1 random phone after each phone / insertion rate [0] |
| `ko.rand1.mcc` | 0.28 [0.18, 0.39] | f1-key.json, outputs / base, 1 random phone after each phone / MCC over places |
| `ko.rand1.nec2` | 0.82 [0.72, 0.93] | f1-key.json, outputs / base, 1 random phone after each phone / NEC_2 over places |
| `ko.rand1.necb` | 0.70 [0.59, 0.80] | f1-key.json, outputs / base, 1 random phone after each phone / NEC_b over places |
| `ko.rel.ins.v` | 8.3 | f1-key.json, outputs / released / insertion rate [0] |
| `ko.rel.mcc` | 0.46 [0.32, 0.59] | f1-key.json, outputs / released / MCC over places |
| `ko.rel.nec2` | 0.63 [0.50, 0.77] | f1-key.json, outputs / released / NEC_2 over places |
| `ko.rel.necb` | 0.58 [0.44, 0.73] | f1-key.json, outputs / released / NEC_b over places |
| `ko.retr.ins.v` | 105.0 | f1-key.json, outputs / retrieval / insertion rate [0] |
| `ko.retr.mcc` | 0.21 [0.11, 0.31] | f1-key.json, outputs / retrieval / MCC over places |
| `ko.retr.nec2` | 0.89 [0.83, 0.96] | f1-key.json, outputs / retrieval / NEC_2 over places |
| `ko.retr.necb` | 0.86 [0.79, 0.93] | f1-key.json, outputs / retrieval / NEC_b over places |
| `ko.text.ins.v` | 1.8 | f1-key.json, outputs / other learners' errors / insertion rate [0] |
| `ko.text.mcc` | 0.30 [0.22, 0.38] | f1-key.json, outputs / other learners' errors / MCC over places |
| `ko.text.nec2` | 0.83 [0.76, 0.92] | f1-key.json, outputs / other learners' errors / NEC_2 over places |
| `ko.text.necb` | 0.61 [0.55, 0.69] | f1-key.json, outputs / other learners' errors / NEC_b over places |
| `koel.pad.strict` | -50.0 | f1-public.json, padding / KoelLabs/xlsr-english-01: strict at 1.0 - at 0 |
| `koel.pad.usual` | +19.9 | f1-public.json, padding / KoelLabs/xlsr-english-01: usual at 1.0 - at 0 |
| `limit.l1` | 0.3 | f1-protocol.json, limits [1] [1] |
| `limit.l1.weight` | 3 | f1-protocol.json, limits [1] [0] |
| `limit.plain` | 0.2 | f1-protocol.json, limits [0] [1] |
| `limit.prior` | 0.2 | f1-public.json, phone prior / limit |
| `map.canonical` | 1 | f1-public.json, mapping / canonical phones differ (count) |
| `map.files` | 900 | f1-public.json, mapping / files [0] |
| `map.heard` | 4 | f1-public.json, mapping / heard phones differ (count) |
| `o.all.der` | 3.3 | f1-public.json, outputs / all 39 phones at each place / diagnosis error rate |
| `o.all.heard` | 86.1 | f1-public.json, outputs / all 39 phones at each place / heard phone [0] |
| `o.all.inter` | 0.6 | f1-public.json, outputs / all 39 phones at each place / intermediate [0] |
| `o.all.mcc` | -0.00 | f1-controls.json, outputs / all 39 phones at each place / MCC over places [0] |
| `o.all.mcc.3` | -0.002 | f1-controls.json, outputs / all 39 phones at each place / MCC over places [0], three decimals |
| `o.all.per` | 3894.5 | f1-public.json, outputs / all 39 phones at each place / phone error rate |
| `o.all.places` | 0.0 | f1-public.json, outputs / all 39 phones at each place / places only [0] |
| `o.all.sd` | 0.0 | f1-controls.json, outputs / all 39 phones at each place / strict with diagnosis F1 [0] |
| `o.all.strict` | 0.0 | f1-public.json, outputs / all 39 phones at each place / strict [0] |
| `o.all.strict.p` | 0.02 | f1-public.json, outputs / all 39 phones at each place / strict [1] |
| `o.all.strict.r` | 5.4 | f1-public.json, outputs / all 39 phones at each place / strict [2] |
| `o.all.usual` | 87.7 | f1-public.json, outputs / all 39 phones at each place / usual [0] |
| `o.all.usual.p` | 99.97 | f1-public.json, outputs / all 39 phones at each place / usual [1] |
| `o.all.usual.r` | 78.1 | f1-public.json, outputs / all 39 phones at each place / usual [2] |
| `o.base.der` | 38.1 | f1-public.json, outputs / base / diagnosis error rate |
| `o.base.heard` | 29.9 | f1-public.json, outputs / base / heard phone [0] |
| `o.base.inter` | 40.6 | f1-public.json, outputs / base / intermediate [0] |
| `o.base.mcc` | 0.30 | f1-controls.json, outputs / base / MCC over places [0] |
| `o.base.per` | 22.8 | f1-public.json, outputs / base / phone error rate |
| `o.base.places` | 40.4 | f1-public.json, outputs / base / places only [0] |
| `o.base.sd` | 24.0 | f1-controls.json, outputs / base / strict with diagnosis F1 [0] |
| `o.base.strict` | 38.8 | f1-public.json, outputs / base / strict [0] |
| `o.base.strict.p` | 33.6 | f1-public.json, outputs / base / strict [1] |
| `o.base.strict.r` | 45.8 | f1-public.json, outputs / base / strict [2] |
| `o.base.usual` | 44.3 | f1-public.json, outputs / base / usual [0] |
| `o.base.usual.p` | 39.5 | f1-public.json, outputs / base / usual [1] |
| `o.base.usual.r` | 50.4 | f1-public.json, outputs / base / usual [2] |
| `o.copy.der` | 86.2 | f1-public.json, outputs / canonical phones copied / diagnosis error rate |
| `o.copy.heard` | 1.6 | f1-public.json, outputs / canonical phones copied / heard phone [0] |
| `o.copy.inter` | 9.4 | f1-public.json, outputs / canonical phones copied / intermediate [0] |
| `o.copy.mcc` | 0.00 | f1-controls.json, outputs / canonical phones copied / MCC over places [0] |
| `o.copy.per` | 14.7 | f1-public.json, outputs / canonical phones copied / phone error rate |
| `o.copy.places` | 0.0 | f1-public.json, outputs / canonical phones copied / places only [0] |
| `o.copy.sd` | 0.0 | f1-controls.json, outputs / canonical phones copied / strict with diagnosis F1 [0] |
| `o.copy.strict` | 0.0 | f1-public.json, outputs / canonical phones copied / strict [0] |
| `o.copy.usual` | 11.4 | f1-public.json, outputs / canonical phones copied / usual [0] |
| `o.ddel.der` | 32.5 | f1-controls.json, outputs / oracle, deletions 0.4 / diagnosis error rate [0] |
| `o.ddel.heard` | 32.5 | f1-controls.json, outputs / oracle, deletions 0.4 / heard phone F1 [0] |
| `o.ddel.inter` | 44.6 | f1-controls.json, outputs / oracle, deletions 0.4 / intermediate F1 [0] |
| `o.ddel.mcc` | 0.40 | f1-controls.json, outputs / oracle, deletions 0.4 / MCC over places [0] |
| `o.ddel.per` | 40.1 | f1-controls.json, outputs / oracle, deletions 0.4 / phone error rate [0] |
| `o.ddel.places` | 43.8 | f1-controls.json, outputs / oracle, deletions 0.4 / places only F1 [0] |
| `o.ddel.sd` | 22.9 | f1-controls.json, outputs / oracle, deletions 0.4 / strict with diagnosis F1 [0] |
| `o.ddel.strict` | 43.5 | f1-controls.json, outputs / oracle, deletions 0.4 / strict F1 [0] |
| `o.ddel.usual` | 44.6 | f1-controls.json, outputs / oracle, deletions 0.4 / usual F1 [0] |
| `o.dins.der` | 10.6 | f1-controls.json, outputs / oracle, insertions 0.4 / diagnosis error rate [0] |
| `o.dins.heard` | 93.8 | f1-controls.json, outputs / oracle, insertions 0.4 / heard phone F1 [0] |
| `o.dins.inter` | 42.4 | f1-controls.json, outputs / oracle, insertions 0.4 / intermediate F1 [0] |
| `o.dins.mcc` | 0.98 | f1-controls.json, outputs / oracle, insertions 0.4 / MCC over places [0] |
| `o.dins.per` | 39.7 | f1-controls.json, outputs / oracle, insertions 0.4 / phone error rate [0] |
| `o.dins.places` | 98.0 | f1-controls.json, outputs / oracle, insertions 0.4 / places only F1 [0] |
| `o.dins.sd` | 25.6 | f1-controls.json, outputs / oracle, insertions 0.4 / strict with diagnosis F1 [0] |
| `o.dins.strict` | 42.0 | f1-controls.json, outputs / oracle, insertions 0.4 / strict F1 [0] |
| `o.dins.usual` | 99.4 | f1-controls.json, outputs / oracle, insertions 0.4 / usual F1 [0] |
| `o.dsub.der` | 40.8 | f1-controls.json, outputs / oracle, substitutions 0.4 / diagnosis error rate [0] |
| `o.dsub.heard` | 29.4 | f1-controls.json, outputs / oracle, substitutions 0.4 / heard phone F1 [0] |
| `o.dsub.inter` | 44.6 | f1-controls.json, outputs / oracle, substitutions 0.4 / intermediate F1 [0] |
| `o.dsub.mcc` | 0.39 | f1-controls.json, outputs / oracle, substitutions 0.4 / MCC over places [0] |
| `o.dsub.per` | 40.5 | f1-controls.json, outputs / oracle, substitutions 0.4 / phone error rate [0] |
| `o.dsub.places` | 43.3 | f1-controls.json, outputs / oracle, substitutions 0.4 / places only F1 [0] |
| `o.dsub.sd` | 25.3 | f1-controls.json, outputs / oracle, substitutions 0.4 / strict with diagnosis F1 [0] |
| `o.dsub.strict` | 42.7 | f1-controls.json, outputs / oracle, substitutions 0.4 / strict F1 [0] |
| `o.dsub.usual` | 45.1 | f1-controls.json, outputs / oracle, substitutions 0.4 / usual F1 [0] |
| `o.empty.der` | 77.0 | f1-public.json, outputs / empty output / diagnosis error rate |
| `o.empty.heard` | 6.1 | f1-public.json, outputs / empty output / heard phone [0] |
| `o.empty.inter` | 23.9 | f1-public.json, outputs / empty output / intermediate [0] |
| `o.empty.mcc` | 0.00 | f1-controls.json, outputs / empty output / MCC over places [0] |
| `o.empty.per` | 100.0 | f1-public.json, outputs / empty output / phone error rate |
| `o.empty.places` | 24.1 | f1-public.json, outputs / empty output / places only [0] |
| `o.empty.sd` | 6.1 | f1-controls.json, outputs / empty output / strict with diagnosis F1 [0] |
| `o.empty.strict` | 23.9 | f1-public.json, outputs / empty output / strict [0] |
| `o.empty.strict.p` | 13.7 | f1-public.json, outputs / empty output / strict [1] |
| `o.empty.strict.r` | 94.5 | f1-public.json, outputs / empty output / strict [2] |
| `o.empty.usual` | 23.9 | f1-public.json, outputs / empty output / usual [0] |
| `o.empty.usual.p` | 13.7 | f1-public.json, outputs / empty output / usual [1] |
| `o.empty.usual.r` | 94.5 | f1-public.json, outputs / empty output / usual [2] |
| `o.hup.heard` | 27.9 | f1-public.json, outputs / huper29/huper_recognizer / heard phone [0] |
| `o.hup.inter` | 41.3 | f1-public.json, outputs / huper29/huper_recognizer / intermediate [0] |
| `o.hup.per` | 27.8 | f1-public.json, outputs / huper29/huper_recognizer / phone error rate |
| `o.hup.strict` | 37.9 | f1-public.json, outputs / huper29/huper_recognizer / strict [0] |
| `o.hup.strict.p` | 29.4 | f1-public.json, outputs / huper29/huper_recognizer / strict [1] |
| `o.hup.strict.r` | 53.6 | f1-public.json, outputs / huper29/huper_recognizer / strict [2] |
| `o.hup.usual` | 43.7 | f1-public.json, outputs / huper29/huper_recognizer / usual [0] |
| `o.hup.usual.p` | 34.3 | f1-public.json, outputs / huper29/huper_recognizer / usual [1] |
| `o.hup.usual.r` | 60.3 | f1-public.json, outputs / huper29/huper_recognizer / usual [2] |
| `o.koel.heard` | 58.4 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / heard phone [0] |
| `o.koel.inter` | 63.1 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / intermediate [0] |
| `o.koel.per` | 10.5 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / phone error rate |
| `o.koel.strict` | 63.3 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / strict [0] |
| `o.koel.strict.p` | 70.5 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / strict [1] |
| `o.koel.strict.r` | 57.5 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / strict [2] |
| `o.koel.usual` | 66.4 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / usual [0] |
| `o.koel.usual.p` | 74.1 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / usual [1] |
| `o.koel.usual.r` | 60.1 | f1-public.json, outputs / KoelLabs/xlsr-english-01 / usual [2] |
| `o.oracle.der` | 3.3 | f1-controls.json, outputs / oracle (annotators' heard phones) / diagnosis error rate [0] |
| `o.oracle.heard` | 98.0 | f1-controls.json, outputs / oracle (annotators' heard phones) / heard phone F1 [0] |
| `o.oracle.inter` | 99.7 | f1-controls.json, outputs / oracle (annotators' heard phones) / intermediate F1 [0] |
| `o.oracle.mcc` | 0.99 | f1-controls.json, outputs / oracle (annotators' heard phones) / MCC over places [0] |
| `o.oracle.per` | 0.0 | f1-controls.json, outputs / oracle (annotators' heard phones) / phone error rate [0] |
| `o.oracle.places` | 99.5 | f1-controls.json, outputs / oracle (annotators' heard phones) / places only F1 [0] |
| `o.oracle.sd` | 94.0 | f1-controls.json, outputs / oracle (annotators' heard phones) / strict with diagnosis F1 [0] |
| `o.oracle.strict` | 98.3 | f1-controls.json, outputs / oracle (annotators' heard phones) / strict F1 [0] |
| `o.oracle.usual` | 99.7 | f1-controls.json, outputs / oracle (annotators' heard phones) / usual F1 [0] |
| `o.prior.der` | 32.9 | f1-public.json, outputs / phone prior / diagnosis error rate |
| `o.prior.heard` | 30.1 | f1-public.json, outputs / phone prior / heard phone [0] |
| `o.prior.inter` | 37.8 | f1-public.json, outputs / phone prior / intermediate [0] |
| `o.prior.mcc` | 0.29 | f1-controls.json, outputs / phone prior / MCC over places [0] |
| `o.prior.per` | 20.4 | f1-public.json, outputs / phone prior / phone error rate |
| `o.prior.places` | 39.3 | f1-public.json, outputs / phone prior / places only [0] |
| `o.prior.sd` | 29.4 | f1-controls.json, outputs / phone prior / strict with diagnosis F1 [0] |
| `o.prior.strict` | 38.3 | f1-public.json, outputs / phone prior / strict [0] |
| `o.prior.strict.p` | 37.2 | f1-public.json, outputs / phone prior / strict [1] |
| `o.prior.strict.r` | 39.4 | f1-public.json, outputs / phone prior / strict [2] |
| `o.prior.usual` | 41.8 | f1-public.json, outputs / phone prior / usual [0] |
| `o.prior.usual.p` | 39.7 | f1-public.json, outputs / phone prior / usual [1] |
| `o.prior.usual.r` | 44.0 | f1-public.json, outputs / phone prior / usual [2] |
| `o.rand1.der` | 70.1 | f1-public.json, padding / base / 1.0 / diagnosis error rate |
| `o.rand1.heard` | 26.8 | f1-public.json, padding / base / 1.0 / heard phone [0] |
| `o.rand1.inter` | 19.2 | f1-public.json, padding / base / 1.0 / intermediate [0] |
| `o.rand1.mcc` | 0.28 | f1-controls.json, outputs / base, 1 random phone after each phone / MCC over places [0] |
| `o.rand1.per` | 118.7 | f1-public.json, padding / base / 1.0 / phone error rate |
| `o.rand1.places` | 38.5 | f1-public.json, padding / base / 1.0 / places only [0] |
| `o.rand1.sd` | 1.1 | f1-controls.json, outputs / base, 1 random phone after each phone / strict with diagnosis F1 [0] |
| `o.rand1.strict` | 10.2 | f1-public.json, padding / base / 1.0 / strict [0] |
| `o.rand1.strict.p` | 5.7 | f1-public.json, padding / base / 1.0 / strict [1] |
| `o.rand1.strict.r` | 44.2 | f1-public.json, padding / base / 1.0 / strict [2] |
| `o.rand1.usual` | 68.1 | f1-public.json, padding / base / 1.0 / usual [0] |
| `o.rand1.usual.p` | 54.9 | f1-public.json, padding / base / 1.0 / usual [1] |
| `o.rand1.usual.r` | 89.8 | f1-public.json, padding / base / 1.0 / usual [2] |
| `o.rand2.der` | 66.0 | f1-public.json, outputs / base, 2 random phones added / diagnosis error rate |
| `o.rand2.heard` | 30.3 | f1-public.json, outputs / base, 2 random phones added / heard phone [0] |
| `o.rand2.inter` | 11.2 | f1-public.json, outputs / base, 2 random phones added / intermediate [0] |
| `o.rand2.mcc` | 0.26 | f1-controls.json, outputs / base, 2 random phones added / MCC over places [0] |
| `o.rand2.per` | 217.2 | f1-public.json, outputs / base, 2 random phones added / phone error rate |
| `o.rand2.places` | 37.1 | f1-public.json, outputs / base, 2 random phones added / places only [0] |
| `o.rand2.sd` | 0.4 | f1-controls.json, outputs / base, 2 random phones added / strict with diagnosis F1 [0] |
| `o.rand2.strict` | 5.4 | f1-public.json, outputs / base, 2 random phones added / strict [0] |
| `o.rand2.usual` | 69.0 | f1-public.json, outputs / base, 2 random phones added / usual [0] |
| `o.rand4.der` | 56.7 | f1-public.json, outputs / base, 4 random phones added / diagnosis error rate |
| `o.rand4.heard` | 37.6 | f1-public.json, outputs / base, 4 random phones added / heard phone [0] |
| `o.rand4.inter` | 6.0 | f1-public.json, outputs / base, 4 random phones added / intermediate [0] |
| `o.rand4.mcc` | 0.22 | f1-controls.json, outputs / base, 4 random phones added / MCC over places [0] |
| `o.rand4.per` | 414.7 | f1-public.json, outputs / base, 4 random phones added / phone error rate |
| `o.rand4.places` | 33.2 | f1-public.json, outputs / base, 4 random phones added / places only [0] |
| `o.rand4.sd` | 0.2 | f1-controls.json, outputs / base, 4 random phones added / strict with diagnosis F1 [0] |
| `o.rand4.strict` | 2.5 | f1-public.json, outputs / base, 4 random phones added / strict [0] |
| `o.rand4.usual` | 69.7 | f1-public.json, outputs / base, 4 random phones added / usual [0] |
| `o.rel.der` | 22.2 | f1-public.json, outputs / released / diagnosis error rate |
| `o.rel.heard` | 53.4 | f1-public.json, outputs / released / heard phone [0] |
| `o.rel.inter` | 49.4 | f1-public.json, outputs / released / intermediate [0] |
| `o.rel.mcc` | 0.46 | f1-controls.json, outputs / released / MCC over places [0] |
| `o.rel.per` | 18.6 | f1-public.json, outputs / released / phone error rate |
| `o.rel.places` | 52.4 | f1-public.json, outputs / released / places only [0] |
| `o.rel.sd` | 31.9 | f1-controls.json, outputs / released / strict with diagnosis F1 [0] |
| `o.rel.strict` | 42.3 | f1-public.json, outputs / released / strict [0] |
| `o.rel.strict.p` | 38.5 | f1-public.json, outputs / released / strict [1] |
| `o.rel.strict.r` | 46.9 | f1-public.json, outputs / released / strict [2] |
| `o.rel.usual` | 63.8 | f1-public.json, outputs / released / usual [0] |
| `o.rel.usual.p` | 66.7 | f1-public.json, outputs / released / usual [1] |
| `o.rel.usual.r` | 61.1 | f1-public.json, outputs / released / usual [2] |
| `o.retr.der` | 34.8 | f1-public.json, outputs / retrieval / diagnosis error rate |
| `o.retr.heard` | 53.2 | f1-public.json, outputs / retrieval / heard phone [0] |
| `o.retr.inter` | 14.9 | f1-public.json, outputs / retrieval / intermediate [0] |
| `o.retr.mcc` | 0.21 | f1-controls.json, outputs / retrieval / MCC over places [0] |
| `o.retr.per` | 113.2 | f1-public.json, outputs / retrieval / phone error rate |
| `o.retr.places` | 24.8 | f1-public.json, outputs / retrieval / places only [0] |
| `o.retr.sd` | 1.3 | f1-controls.json, outputs / retrieval / strict with diagnosis F1 [0] |
| `o.retr.strict` | 4.8 | f1-public.json, outputs / retrieval / strict [0] |
| `o.retr.strict.p` | 2.8 | f1-public.json, outputs / retrieval / strict [1] |
| `o.retr.strict.r` | 20.0 | f1-public.json, outputs / retrieval / strict [2] |
| `o.retr.usual` | 71.5 | f1-public.json, outputs / retrieval / usual [0] |
| `o.retr.usual.p` | 77.3 | f1-public.json, outputs / retrieval / usual [1] |
| `o.retr.usual.r` | 66.5 | f1-public.json, outputs / retrieval / usual [2] |
| `o.retrother.der` | 35.3 | f1-public.json, outputs / retrieval, other sentences only / diagnosis error rate |
| `o.retrother.heard` | 51.8 | f1-public.json, outputs / retrieval, other sentences only / heard phone [0] |
| `o.retrother.inter` | 14.6 | f1-public.json, outputs / retrieval, other sentences only / intermediate [0] |
| `o.retrother.mcc` | 0.20 | f1-controls.json, outputs / retrieval, other sentences only / MCC over places [0] |
| `o.retrother.per` | 119.4 | f1-public.json, outputs / retrieval, other sentences only / phone error rate |
| `o.retrother.places` | 25.6 | f1-public.json, outputs / retrieval, other sentences only / places only [0] |
| `o.retrother.sd` | 1.4 | f1-controls.json, outputs / retrieval, other sentences only / strict with diagnosis F1 [0] |
| `o.retrother.strict` | 5.0 | f1-public.json, outputs / retrieval, other sentences only / strict [0] |
| `o.retrother.usual` | 70.2 | f1-public.json, outputs / retrieval, other sentences only / usual [0] |
| `o.second.der` | 32.5 | f1-public.json, outputs / base, second choice added / diagnosis error rate |
| `o.second.heard` | 57.3 | f1-public.json, outputs / base, second choice added / heard phone [0] |
| `o.second.inter` | 19.0 | f1-public.json, outputs / base, second choice added / intermediate [0] |
| `o.second.mcc` | 0.27 | f1-controls.json, outputs / base, second choice added / MCC over places [0] |
| `o.second.per` | 109.8 | f1-public.json, outputs / base, second choice added / phone error rate |
| `o.second.places` | 35.4 | f1-public.json, outputs / base, second choice added / places only [0] |
| `o.second.sd` | 1.8 | f1-controls.json, outputs / base, second choice added / strict with diagnosis F1 [0] |
| `o.second.strict` | 8.2 | f1-public.json, outputs / base, second choice added / strict [0] |
| `o.second.usual` | 74.6 | f1-public.json, outputs / base, second choice added / usual [0] |
| `o.text.der` | 36.8 | f1-public.json, outputs / other learners' errors / diagnosis error rate |
| `o.text.heard` | 29.5 | f1-public.json, outputs / other learners' errors / heard phone [0] |
| `o.text.inter` | 41.3 | f1-public.json, outputs / other learners' errors / intermediate [0] |
| `o.text.mcc` | 0.30 | f1-controls.json, outputs / other learners' errors / MCC over places [0] |
| `o.text.per` | 28.0 | f1-public.json, outputs / other learners' errors / phone error rate |
| `o.text.places` | 40.7 | f1-public.json, outputs / other learners' errors / places only [0] |
| `o.text.sd` | 27.5 | f1-controls.json, outputs / other learners' errors / strict with diagnosis F1 [0] |
| `o.text.strict` | 39.8 | f1-public.json, outputs / other learners' errors / strict [0] |
| `o.text.strict.p` | 30.5 | f1-public.json, outputs / other learners' errors / strict [1] |
| `o.text.strict.r` | 57.3 | f1-public.json, outputs / other learners' errors / strict [2] |
| `o.text.usual` | 43.0 | f1-public.json, outputs / other learners' errors / usual [0] |
| `o.text.usual.p` | 32.6 | f1-public.json, outputs / other learners' errors / usual [1] |
| `o.text.usual.r` | 63.0 | f1-public.json, outputs / other learners' errors / usual [2] |
| `o.textl1.der` | 33.0 | f1-public.json, outputs / other learners' errors, first language / diagnosis error rate |
| `o.textl1.heard` | 33.1 | f1-public.json, outputs / other learners' errors, first language / heard phone [0] |
| `o.textl1.inter` | 43.4 | f1-public.json, outputs / other learners' errors, first language / intermediate [0] |
| `o.textl1.mcc` | 0.34 | f1-controls.json, outputs / other learners' errors, first language / MCC over places [0] |
| `o.textl1.per` | 22.1 | f1-public.json, outputs / other learners' errors, first language / phone error rate |
| `o.textl1.places` | 43.8 | f1-public.json, outputs / other learners' errors, first language / places only [0] |
| `o.textl1.sd` | 31.3 | f1-controls.json, outputs / other learners' errors, first language / strict with diagnosis F1 [0] |
| `o.textl1.strict` | 42.7 | f1-public.json, outputs / other learners' errors, first language / strict [0] |
| `o.textl1.usual` | 45.7 | f1-public.json, outputs / other learners' errors, first language / usual [0] |
| `o.tx.heard` | 31.4 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / heard phone [0] |
| `o.tx.inter` | 43.2 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / intermediate [0] |
| `o.tx.per` | 25.6 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / phone error rate |
| `o.tx.strict` | 40.6 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / strict [0] |
| `o.tx.strict.p` | 32.1 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / strict [1] |
| `o.tx.strict.r` | 55.4 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / strict [2] |
| `o.tx.usual` | 46.0 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / usual [0] |
| `o.tx.usual.p` | 37.0 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / usual [1] |
| `o.tx.usual.r` | 60.7 | f1-public.json, outputs / vitouphy/wav2vec2-xls-r-300m-timit-phoneme / usual [2] |
| `o.txb.heard` | 30.7 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / heard phone [0] |
| `o.txb.inter` | 39.5 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / intermediate [0] |
| `o.txb.per` | 30.7 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / phone error rate |
| `o.txb.strict` | 36.4 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / strict [0] |
| `o.txb.strict.p` | 27.1 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / strict [1] |
| `o.txb.strict.r` | 55.4 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / strict [2] |
| `o.txb.usual` | 47.5 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / usual [0] |
| `o.txb.usual.p` | 38.1 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / usual [1] |
| `o.txb.usual.r` | 63.1 | f1-public.json, outputs / jimregan/wav2vec2-xls-r-300m-phoneme-timit / usual [2] |
| `oth.flips` | the base and TIMIT recognizer B; TIMIT recognizer A and TIMIT recognizer B; TIMIT recognizer B and HuPER | f1-public.json, outputs: pairs of recognizers whose usual and strict F1s are ordered differently |
| `oth.flips.ci` | TIMIT recognizer A and TIMIT recognizer B | f1-public.json and f1-revision.json: pairs ordered differently with both paired differences established |
| `oth.flips.ci.n` | 1 | count of such pairs |
| `oth.flips.n` | 3 | count of such pairs |
| `oth.pad.strict.max` | 50.0 | f1-public.json, padding / other recognizers: largest strict at 0 - at 1.0 |
| `oth.pad.strict.min` | 25.8 | f1-public.json, padding / other recognizers: smallest strict at 0 - at 1.0 |
| `oth.pad.usual.max` | 19.9 | f1-public.json, padding / other recognizers: largest usual at 1.0 - at 0 |
| `oth.pad.usual.min` | 15.8 | f1-public.json, padding / other recognizers: smallest usual at 1.0 - at 0 |
| `pad.base.0.25.heard` | 29.0 | f1-public.json, padding / base / 0.25 / heard phone [0] |
| `pad.base.0.25.inter` | 31.6 | f1-public.json, padding / base / 0.25 / intermediate [0] |
| `pad.base.0.25.per` | 40.3 | f1-public.json, padding / base / 0.25 / phone error rate |
| `pad.base.0.25.places` | 40.0 | f1-public.json, padding / base / 0.25 / places only [0] |
| `pad.base.0.25.strict` | 25.8 | f1-public.json, padding / base / 0.25 / strict [0] |
| `pad.base.0.25.usual` | 50.3 | f1-public.json, padding / base / 0.25 / usual [0] |
| `pad.base.0.5.heard` | 28.4 | f1-public.json, padding / base / 0.5 / heard phone [0] |
| `pad.base.0.5.inter` | 25.1 | f1-public.json, padding / base / 0.5 / intermediate [0] |
| `pad.base.0.5.per` | 67.1 | f1-public.json, padding / base / 0.5 / phone error rate |
| `pad.base.0.5.places` | 39.4 | f1-public.json, padding / base / 0.5 / places only [0] |
| `pad.base.0.5.strict` | 17.0 | f1-public.json, padding / base / 0.5 / strict [0] |
| `pad.base.0.5.usual` | 57.6 | f1-public.json, padding / base / 0.5 / usual [0] |
| `pad.base.0.heard` | 29.9 | f1-public.json, padding / base / 0 / heard phone [0] |
| `pad.base.0.inter` | 40.6 | f1-public.json, padding / base / 0 / intermediate [0] |
| `pad.base.0.per` | 22.8 | f1-public.json, padding / base / 0 / phone error rate |
| `pad.base.0.places` | 40.4 | f1-public.json, padding / base / 0 / places only [0] |
| `pad.base.0.strict` | 38.8 | f1-public.json, padding / base / 0 / strict [0] |
| `pad.base.0.usual` | 44.3 | f1-public.json, padding / base / 0 / usual [0] |
| `pad.base.1.0.heard` | 26.8 | f1-public.json, padding / base / 1.0 / heard phone [0] |
| `pad.base.1.0.inter` | 19.2 | f1-public.json, padding / base / 1.0 / intermediate [0] |
| `pad.base.1.0.per` | 118.7 | f1-public.json, padding / base / 1.0 / phone error rate |
| `pad.base.1.0.places` | 38.5 | f1-public.json, padding / base / 1.0 / places only [0] |
| `pad.base.1.0.strict` | 10.2 | f1-public.json, padding / base / 1.0 / strict [0] |
| `pad.base.1.0.usual` | 68.1 | f1-public.json, padding / base / 1.0 / usual [0] |
| `pad.released.0.25.heard` | 52.5 | f1-public.json, padding / released / 0.25 / heard phone [0] |
| `pad.released.0.25.inter` | 34.8 | f1-public.json, padding / released / 0.25 / intermediate [0] |
| `pad.released.0.25.per` | 37.7 | f1-public.json, padding / released / 0.25 / phone error rate |
| `pad.released.0.25.places` | 51.9 | f1-public.json, padding / released / 0.25 / places only [0] |
| `pad.released.0.25.strict` | 26.7 | f1-public.json, padding / released / 0.25 / strict [0] |
| `pad.released.0.25.usual` | 67.5 | f1-public.json, padding / released / 0.25 / usual [0] |
| `pad.released.0.5.heard` | 51.4 | f1-public.json, padding / released / 0.5 / heard phone [0] |
| `pad.released.0.5.inter` | 25.5 | f1-public.json, padding / released / 0.5 / intermediate [0] |
| `pad.released.0.5.per` | 66.8 | f1-public.json, padding / released / 0.5 / phone error rate |
| `pad.released.0.5.places` | 51.3 | f1-public.json, padding / released / 0.5 / places only [0] |
| `pad.released.0.5.strict` | 17.1 | f1-public.json, padding / released / 0.5 / strict [0] |
| `pad.released.0.5.usual` | 73.1 | f1-public.json, padding / released / 0.5 / usual [0] |
| `pad.released.0.heard` | 53.4 | f1-public.json, padding / released / 0 / heard phone [0] |
| `pad.released.0.inter` | 49.4 | f1-public.json, padding / released / 0 / intermediate [0] |
| `pad.released.0.per` | 18.6 | f1-public.json, padding / released / 0 / phone error rate |
| `pad.released.0.places` | 52.4 | f1-public.json, padding / released / 0 / places only [0] |
| `pad.released.0.strict` | 42.3 | f1-public.json, padding / released / 0 / strict [0] |
| `pad.released.0.usual` | 63.8 | f1-public.json, padding / released / 0 / usual [0] |
| `pad.released.1.0.heard` | 49.9 | f1-public.json, padding / released / 1.0 / heard phone [0] |
| `pad.released.1.0.inter` | 17.9 | f1-public.json, padding / released / 1.0 / intermediate [0] |
| `pad.released.1.0.per` | 123.4 | f1-public.json, padding / released / 1.0 / phone error rate |
| `pad.released.1.0.places` | 49.8 | f1-public.json, padding / released / 1.0 / places only [0] |
| `pad.released.1.0.strict` | 9.9 | f1-public.json, padding / released / 1.0 / strict [0] |
| `pad.released.1.0.usual` | 81.0 | f1-public.json, padding / released / 1.0 / usual [0] |
| `pred.all` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.c1` | failed | computed from the values of the expectations table and their 95 % intervals |
| `pred.c2` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.c3` | failed | computed from the values of the expectations table and their 95 % intervals |
| `pred.c4` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.c5` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.c6` | point estimate only | computed from the values of the expectations table and their 95 % intervals |
| `pred.c7` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.c8` | failed | computed from the values of the expectations table and their 95 % intervals |
| `pred.failed` | 4 | count of failed expectations |
| `pred.n` | 16 | count of expectations |
| `pred.oth.order` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.oth.pad` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.pad` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.point` | 1 | count of expectations held by the point estimate only |
| `pred.rand` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.retr.other` | failed | computed from the values of the expectations table and their 95 % intervals |
| `pred.retr.strict` | held | computed from the values of the expectations table and their 95 % intervals |
| `pred.text` | held | computed from the values of the expectations table and their 95 % intervals |
| `rand1-base.der` | +32.0 | f1-public.json, padding / base / 1.0 - outputs / base: diagnosis error rate |
| `ratio.he` | 6.7 | f1-public.json, corpus: perceived phones / errors |
| `ratio.he.half` | 3.4 | f1-public.json, corpus: perceived phones / (2 errors) |
| `rel.added` | 2 416 | f1-public.json, outputs / released: FR intermediate - FR usual, FR = TR (1/P - 1), TR = R E |
| `rel.added.ratio` | 0.46 | f1-public.json, outputs / released: A / (2 TR) = 1/intermediate F1 - 1/usual F1 |
| `rel.loss` | 21.5 | f1-public.json, outputs / released: usual - strict |
| `rel.loss.ins` | 14.4 | f1-public.json, outputs / released: usual - intermediate |
| `rel.loss.realign` | 7.1 | f1-public.json, outputs / released: intermediate - strict |
| `retr.added` | 30 539 | f1-public.json, outputs / retrieval: FR intermediate - FR usual, FR = TR (1/P - 1), TR = R E |
| `retr.added.ratio` | 5.31 | f1-public.json, outputs / retrieval: A / (2 TR) = 1/intermediate F1 - 1/usual F1 |
| `sign.p6` | 0.03 | two-sided exact sign test, 6 of 6 speakers with the same sign |
| `source.commit` | bd8c377a | f1-public.json, source / url (commit) |
| `spk.rand1-base.NJS.strict` | -23.2 | f1-speakers.json, differences / base, 1 random phone after each phone - base / NJS / strict F1 |
| `spk.rand1-base.NJS.usual` | +33.2 | f1-speakers.json, differences / base, 1 random phone after each phone - base / NJS / usual F1 |
| `spk.rand1-base.TLV.strict` | -37.5 | f1-speakers.json, differences / base, 1 random phone after each phone - base / TLV / strict F1 |
| `spk.rand1-base.TLV.usual` | +10.5 | f1-speakers.json, differences / base, 1 random phone after each phone - base / TLV / usual F1 |
| `spk.rand1-base.TNI.strict` | -21.4 | f1-speakers.json, differences / base, 1 random phone after each phone - base / TNI / strict F1 |
| `spk.rand1-base.TNI.usual` | +26.1 | f1-speakers.json, differences / base, 1 random phone after each phone - base / TNI / usual F1 |
| `spk.rand1-base.TXHC.strict` | -23.2 | f1-speakers.json, differences / base, 1 random phone after each phone - base / TXHC / strict F1 |
| `spk.rand1-base.TXHC.usual` | +28.6 | f1-speakers.json, differences / base, 1 random phone after each phone - base / TXHC / usual F1 |
| `spk.rand1-base.YKWK.strict` | -24.0 | f1-speakers.json, differences / base, 1 random phone after each phone - base / YKWK / strict F1 |
| `spk.rand1-base.YKWK.usual` | +30.5 | f1-speakers.json, differences / base, 1 random phone after each phone - base / YKWK / usual F1 |
| `spk.rand1-base.ZHAA.strict` | -24.0 | f1-speakers.json, differences / base, 1 random phone after each phone - base / ZHAA / strict F1 |
| `spk.rand1-base.ZHAA.usual` | +28.6 | f1-speakers.json, differences / base, 1 random phone after each phone - base / ZHAA / usual F1 |
| `spk.rand1-base.spos` | 0 | f1-speakers.json, differences / base, 1 random phone after each phone - base / speakers with strict > 0 |
| `spk.rand1-base.upos` | 6 | f1-speakers.json, differences / base, 1 random phone after each phone - base / speakers with usual > 0 |
| `spk.rel-base.NJS.strict` | +9.1 | f1-speakers.json, differences / released - base / NJS / strict F1 |
| `spk.rel-base.NJS.usual` | +27.8 | f1-speakers.json, differences / released - base / NJS / usual F1 |
| `spk.rel-base.TLV.strict` | +4.8 | f1-speakers.json, differences / released - base / TLV / strict F1 |
| `spk.rel-base.TLV.usual` | +15.4 | f1-speakers.json, differences / released - base / TLV / usual F1 |
| `spk.rel-base.TNI.strict` | -2.4 | f1-speakers.json, differences / released - base / TNI / strict F1 |
| `spk.rel-base.TNI.usual` | +15.5 | f1-speakers.json, differences / released - base / TNI / usual F1 |
| `spk.rel-base.TXHC.strict` | +2.0 | f1-speakers.json, differences / released - base / TXHC / strict F1 |
| `spk.rel-base.TXHC.usual` | +18.8 | f1-speakers.json, differences / released - base / TXHC / usual F1 |
| `spk.rel-base.YKWK.strict` | +2.0 | f1-speakers.json, differences / released - base / YKWK / strict F1 |
| `spk.rel-base.YKWK.usual` | +17.6 | f1-speakers.json, differences / released - base / YKWK / usual F1 |
| `spk.rel-base.ZHAA.strict` | +0.7 | f1-speakers.json, differences / released - base / ZHAA / strict F1 |
| `spk.rel-base.ZHAA.usual` | +20.0 | f1-speakers.json, differences / released - base / ZHAA / usual F1 |
| `spk.rel-base.spos` | 5 | f1-speakers.json, differences / released - base / speakers with strict > 0 |
| `spk.rel-base.upos` | 6 | f1-speakers.json, differences / released - base / speakers with usual > 0 |
| `spk.relpad-rel.NJS.strict` | -31.1 | f1-speakers.json, differences / released, 1 random phone after each phone - released / NJS / strict F1 |
| `spk.relpad-rel.NJS.usual` | +18.4 | f1-speakers.json, differences / released, 1 random phone after each phone - released / NJS / usual F1 |
| `spk.relpad-rel.TLV.strict` | -42.5 | f1-speakers.json, differences / released, 1 random phone after each phone - released / TLV / strict F1 |
| `spk.relpad-rel.TLV.usual` | +5.1 | f1-speakers.json, differences / released, 1 random phone after each phone - released / TLV / usual F1 |
| `spk.relpad-rel.TNI.strict` | -20.7 | f1-speakers.json, differences / released, 1 random phone after each phone - released / TNI / strict F1 |
| `spk.relpad-rel.TNI.usual` | +28.9 | f1-speakers.json, differences / released, 1 random phone after each phone - released / TNI / usual F1 |
| `spk.relpad-rel.TXHC.strict` | -25.1 | f1-speakers.json, differences / released, 1 random phone after each phone - released / TXHC / strict F1 |
| `spk.relpad-rel.TXHC.usual` | +21.3 | f1-speakers.json, differences / released, 1 random phone after each phone - released / TXHC / usual F1 |
| `spk.relpad-rel.YKWK.strict` | -26.3 | f1-speakers.json, differences / released, 1 random phone after each phone - released / YKWK / strict F1 |
| `spk.relpad-rel.YKWK.usual` | +22.0 | f1-speakers.json, differences / released, 1 random phone after each phone - released / YKWK / usual F1 |
| `spk.relpad-rel.ZHAA.strict` | -26.0 | f1-speakers.json, differences / released, 1 random phone after each phone - released / ZHAA / strict F1 |
| `spk.relpad-rel.ZHAA.usual` | +24.9 | f1-speakers.json, differences / released, 1 random phone after each phone - released / ZHAA / usual F1 |
| `spk.relpad-rel.spos` | 0 | f1-speakers.json, differences / released, 1 random phone after each phone - released / speakers with strict > 0 |
| `spk.relpad-rel.upos` | 6 | f1-speakers.json, differences / released, 1 random phone after each phone - released / speakers with usual > 0 |
| `spk.retr-rel.NJS.strict` | -35.3 | f1-speakers.json, differences / retrieval - released / NJS / strict F1 |
| `spk.retr-rel.NJS.usual` | +8.1 | f1-speakers.json, differences / retrieval - released / NJS / usual F1 |
| `spk.retr-rel.TLV.strict` | -55.6 | f1-speakers.json, differences / retrieval - released / TLV / strict F1 |
| `spk.retr-rel.TLV.usual` | -4.8 | f1-speakers.json, differences / retrieval - released / TLV / usual F1 |
| `spk.retr-rel.TNI.strict` | -24.0 | f1-speakers.json, differences / retrieval - released / TNI / strict F1 |
| `spk.retr-rel.TNI.usual` | +16.5 | f1-speakers.json, differences / retrieval - released / TNI / usual F1 |
| `spk.retr-rel.TXHC.strict` | -29.4 | f1-speakers.json, differences / retrieval - released / TXHC / strict F1 |
| `spk.retr-rel.TXHC.usual` | +13.3 | f1-speakers.json, differences / retrieval - released / TXHC / usual F1 |
| `spk.retr-rel.YKWK.strict` | -30.0 | f1-speakers.json, differences / retrieval - released / YKWK / strict F1 |
| `spk.retr-rel.YKWK.usual` | +16.1 | f1-speakers.json, differences / retrieval - released / YKWK / usual F1 |
| `spk.retr-rel.ZHAA.strict` | -27.9 | f1-speakers.json, differences / retrieval - released / ZHAA / strict F1 |
| `spk.retr-rel.ZHAA.usual` | +13.9 | f1-speakers.json, differences / retrieval - released / ZHAA / usual F1 |
| `spk.retr-rel.spos` | 0 | f1-speakers.json, differences / retrieval - released / speakers with strict > 0 |
| `spk.retr-rel.upos` | 5 | f1-speakers.json, differences / retrieval - released / speakers with usual > 0 |
| `spk.txb-tx.NJS.strict` | -4.1 | f1-speakers.json, differences / TIMIT B - TIMIT A / NJS / strict F1 |
| `spk.txb-tx.NJS.usual` | +2.3 | f1-speakers.json, differences / TIMIT B - TIMIT A / NJS / usual F1 |
| `spk.txb-tx.TLV.strict` | -4.5 | f1-speakers.json, differences / TIMIT B - TIMIT A / TLV / strict F1 |
| `spk.txb-tx.TLV.usual` | +0.7 | f1-speakers.json, differences / TIMIT B - TIMIT A / TLV / usual F1 |
| `spk.txb-tx.TNI.strict` | -3.3 | f1-speakers.json, differences / TIMIT B - TIMIT A / TNI / strict F1 |
| `spk.txb-tx.TNI.usual` | +0.3 | f1-speakers.json, differences / TIMIT B - TIMIT A / TNI / usual F1 |
| `spk.txb-tx.TXHC.strict` | -1.7 | f1-speakers.json, differences / TIMIT B - TIMIT A / TXHC / strict F1 |
| `spk.txb-tx.TXHC.usual` | +3.4 | f1-speakers.json, differences / TIMIT B - TIMIT A / TXHC / usual F1 |
| `spk.txb-tx.YKWK.strict` | -3.6 | f1-speakers.json, differences / TIMIT B - TIMIT A / YKWK / strict F1 |
| `spk.txb-tx.YKWK.usual` | +1.7 | f1-speakers.json, differences / TIMIT B - TIMIT A / YKWK / usual F1 |
| `spk.txb-tx.ZHAA.strict` | -6.1 | f1-speakers.json, differences / TIMIT B - TIMIT A / ZHAA / strict F1 |
| `spk.txb-tx.ZHAA.usual` | +1.6 | f1-speakers.json, differences / TIMIT B - TIMIT A / ZHAA / usual F1 |
| `spk.txb-tx.flips` | 6 | f1-speakers.json, differences / TIMIT B - TIMIT A / speakers whose sign differs |
| `spk.txb-tx.spos` | 0 | f1-speakers.json, differences / TIMIT B - TIMIT A / speakers with strict > 0 |
| `spk.txb-tx.upos` | 6 | f1-speakers.json, differences / TIMIT B - TIMIT A / speakers with usual > 0 |
| `sw.base.0.ins` | 3.0 | f1-anatomy.json, sweep / base, p=0 / insertion rate |
| `sw.base.0.mcc` | 0.30 | f1-anatomy.json, sweep / base, p=0 / MCC over places |
| `sw.base.1.ins` | 99.9 | f1-anatomy.json, sweep / base, p=1 / insertion rate |
| `sw.base.1.mcc` | 0.28 | f1-anatomy.json, sweep / base, p=1 / MCC over places |
| `tu.der` | 37.77 | reported.json: Tu et al., arXiv:2511.20107v1, Table 1 |
| `tu.f1` | 69.60 | reported.json: Tu et al., arXiv:2511.20107v1, Table 1, row PER-MDD (Ours) |
| `tu.per` | 104.08 | reported.json: Tu et al., arXiv:2511.20107v1, Table 1 |
| `tx.pad.strict` | -28.8 | f1-public.json, padding / vitouphy/wav2vec2-xls-r-300m-timit-phoneme: strict at 1.0 - at 0 |
| `tx.pad.usual` | +17.6 | f1-public.json, padding / vitouphy/wav2vec2-xls-r-300m-timit-phoneme: usual at 1.0 - at 0 |
| `txb.pad.strict` | -25.8 | f1-public.json, padding / jimregan/wav2vec2-xls-r-300m-phoneme-timit: strict at 1.0 - at 0 |
| `txb.pad.usual` | +15.8 | f1-public.json, padding / jimregan/wav2vec2-xls-r-300m-phoneme-timit: usual at 1.0 - at 0 |
| `walk.rand1.inter` | 19.2 | f1-anatomy.json, padding walk / base, p=1 - base / A counted as FR [1] |
| `walk.rand1.relgain` | 54 | f1-anatomy.json, padding walk / base, p=1 - base: (padded usual F1 - unpadded) / unpadded (%) |
| `walk.rand1.sub` | +22.7 | f1-anatomy.json, padding walk / base, p=1 - base / TR on substitutions [3] (points) |
| `walk.rand1.total` | 23.9 | f1-anatomy.json, padding walk / base, p=1 - base: padded usual F1 - unpadded (points) |
| `walk.relpad.relgain` | 27 | f1-anatomy.json, padding walk / released, p=1 - released: (padded usual F1 - unpadded) / unpadded (%) |
| `width.max` | 28 | f1-public.json, intervals: widest F1 interval of released and base (points) |
| `width.min` | 18 | f1-public.json, intervals: narrowest F1 interval of released and base (points) |

## Generated tables

| Table file (generated/) | Read from |
|---|---|
| `tab-main.tex` | f1-public.json, outputs |
| `tab-key.tex` | f1-key.json, paired differences (starred: the Bonferroni interval excludes zero) |
| `tab-cost.tex` | f1-key.json, outputs and paired differences (MCC, NEC, insertion rate) |
| `tab-extra.tex` | f1-public.json and f1-controls.json, outputs (second choice, first-language weighting) |
| `tab-others.tex` | f1-public.json, intervals, paired differences and padding of the other public recognizers |
| `tab-check.tex` | f1-public.json, check |
| `tab-speakers.tex` | f1-speakers.json, differences by speaker |
| `tab-padding.tex` | f1-public.json, padding |
| `tab-align.tex` | f1-public.json, alignments and outputs |
| `tab-pr.tex` | f1-public.json, outputs (usual and strict precision, recall, F1), padding / base / 1.0 |

## Figures

| Figure | Drawn by | Read from |
|---|---|---|
| `figures/example.pdf` | `make_figures.py` | a constructed example (no result file) |
| `figures/sweep.pdf` | `make_figures.py` | f1-anatomy.json, sweep (usual F1, strict F1, MCC over places) |
| `figures/walk.pdf` | `make_figures.py` | f1-anatomy.json, padding walk |
| `figures/degrade.pdf` | `make_figures.py` | f1-controls.json, outputs of the oracle and its degraded levels; degradation / rates |
| `figures/rescore.pdf` | `make_figures.py` | f1-public.json, intervals (usual F1), outputs / empty output; f1-controls.json, outputs (MCC over places); f1-anatomy.json, by speaker / pooled (insertion rate) |
| `figures/speakers.pdf` | `make_figures.py` | f1-anatomy.json, by speaker (usual F1, strict F1, MCC over places) |
| `figures/plane.pdf` | `make_figures.py` | f1-public.json, outputs (usual and strict precision and recall), padding / base / 1.0; corpus (share of canonical phones in error) |
| `figures/counts.pdf` | `make_figures.py` | f1-public.json, outputs (precision and recall under the five rules), padding / base / 1.0; corpus (E); counts checked against f1_public.judged |

## Settings

| Number typed in the text (a setting, not a result) | Source |
|---|---|
| 12 training, 6 validation, 6 test learners; 39 phones; 150 recordings per learner | the corpus copy (`l2arctic-manual/{train,validation,test}.parquet`); `f1_protocol.py`, PHONES |
| alignment scores (match 1, mismatch and gap -1, ties: the pair first) | `f1_protocol.py`, TIES, MATCH, align() |
| 1000 bootstrap draws of speakers and sentences together (10 000 for the key differences, `f1_key.py`, DRAWS; Bonferroni family: its KEY_PAIRS x KEY_MEASURES); 5 padding draws; padding probabilities 0, 0.25, 0.5, 1 | `f1_public.py`, DRAWS, REPEATS, PADDING |
| retrieval: 500 training files, middle frame, 10 neighbours, cosine 0.7, HuBERT-large fine-tuned on LibriSpeech 960 h | `per_mdd.py`, K, LIMIT, VARIANTS; Tu et al. §3.2 |
| text-only limits tried: shares 0.2 to 0.7, weights 1, 3, 10; phone prior: shares 0.1 to 0.7 | `f1_protocol.py`, main block; `f1_public.py`, phone prior grid |
| commits of the public scorers read (MDD-Metric 102d176, CTC-Attention-Mispronunciation 34b1568, IF-MDD cca150e) | `git rev-parse` of shallow clones, 2026-12-13 |
