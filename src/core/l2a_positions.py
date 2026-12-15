# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""L2-ARCTIC evaluation positions: for each utterance, the consonants of its canonical British reading that match the
annotators' American reference, each with its human error label (the learner's perceived phones differ there).
Positions heard as wrong for at least 75 % of the learners reading the prompt are dropped: such a position more likely
marks a difference between espeak-ng en-us and the dictionary the annotators judged against than an error of all of
them (review, 2026-12-12). Which learners' labels decide that is `judges` (default: all); an evaluation on held-out
learners passes the training learners only, so that no held-out label chooses the positions (review, 2026-12-12).
Shared by l2a_posterior.py and learned_scoring.py.
"""
from collections import defaultdict

from gpu_bootstrap import align_many

MOSTLY_WRONG = 0.75
CONSONANTS = set("bdfɡhjklmnpstvwzðŋɹʃʒθ") | {"tʃ", "dʒ"}
MERGE = {("e", "ɪ"): "eɪ", ("a", "ɪ"): "aɪ", ("a", "ʊ"): "aʊ", ("o", "ʊ"): "oʊ", ("ɔ", "ɪ"): "ɔɪ",
         ("t", "ʃ"): "tʃ", ("d", "ʒ"): "dʒ"}
# espeak-ng en-us units in the transcriptions' ARPAbet-derived convention (vowels only need to align roughly).
US = {"ɾ": ["t"], "ʔ": ["t"], "ɜ": ["ɚ"], "ɝ": ["ɚ"], "ɐ": ["ʌ"], "ᵻ": ["ɪ"], "ə": ["ʌ"], "n̩": ["ʌ", "n"],
      "əl": ["ʌ", "l"], "ɚ": ["ɚ"], "ɛɹ": ["ɛ", "ɹ"], "ɪɹ": ["ɪ", "ɹ"], "ʊɹ": ["ʊ", "ɹ"], "ɔɹ": ["ɔ", "ɹ"],
      "ɑɹ": ["ɑ", "ɹ"], "aɪɚ": ["aɪ", "ɚ"], "aɪə": ["aɪ", "ʌ"], "oːɹ": ["ɔ", "ɹ"], "o": ["oʊ"],
      "iə": ["ɪ", "ʌ"]}


def tokens(transcript):
    """ARPAbet-derived IPA string -> phones (r-colouring attached, diphthongs and affricates merged, g -> ɡ)."""
    out = []
    for c in transcript.replace("g", "ɡ"):
        if c == "˞" and out:
            out[-1] = "ɚ" if out[-1] == "ə" else out[-1] + c
        elif out and (out[-1], c) in MERGE:
            out[-1] = MERGE[out[-1], c]
        else:
            out.append(c)
    return out


def american_phones(units):
    return [p for u in units for p in US.get(u.replace("ː", ""), [u.replace("ː", "")])]


def l2a_positions(utterances, canonical, american, judges=None):
    """uid -> [(canonical unit index, error)] over every utterance of utterances.json."""
    by_utt = defaultdict(list)
    for uid, u in utterances.items():
        by_utt[u["utt"]].append(uid)
    positions = {}
    for utt, uids in by_utt.items():
        seqs = {uid: tokens(utterances[uid]["transcript"]) for uid in uids}
        cons = american_phones(american[utt])
        canon = canonical[utt]
        cc = [i for i, x in enumerate(cons) if x in CONSONANTS]
        kc = [k for k, x in enumerate(canon) if x in CONSONANTS]
        match = align_many([cons[i] for i in cc], [[canon[k] for k in kc]])[0] if cc and kc else [None] * len(cc)
        pairs = [(cc[a], kc[b]) for a, b in enumerate(match) if b is not None and cons[cc[a]] == canon[kc[b]]]
        for (uid, s), c2s in zip(seqs.items(), align_many(cons, list(seqs.values()))):  # saa_common.align, on the GPU
            positions[uid] = [(k, c2s[i] is None or s[c2s[i]] != cons[i]) for i, k in pairs]
        voters = [uid for uid in seqs if judges is None or utterances[uid]["speaker"] in judges]
        wrong = defaultdict(int)
        for uid in voters:
            for k, err in positions[uid]:
                wrong[k] += err
        doubtful = {k for k, n in wrong.items() if voters and n >= MOSTLY_WRONG * len(voters)}
        for uid in seqs:
            positions[uid] = [(k, err) for k, err in positions[uid] if k not in doubtful]
    return positions
