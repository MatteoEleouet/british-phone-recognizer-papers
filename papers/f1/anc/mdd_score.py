"""Scores phone hypotheses for mispronunciation detection on L2-ARCTIC. It prints MCC over canonical places with the insertion
rate first, then the F1 of the six rules of the paper, the diagnosis error rate, the phone error rate, the floor of the empty
output, the counts over canonical places and a signature string to print beside any number it gives (in the manner of
SacreBLEU). Self-contained: Python's standard library only, no other module of the repository.

Usage:  python mdd_score.py REF HYP
        python mdd_score.py --selftest
  REF  a JSON file {recording: [[canonical or null, heard or null], ...]}: the annotated events of each recording in order, phones
       folded to the corpus's 39 ARPAbet phones (stress marks removed; an unnamed substituted phone written ERR; silences left out)
  HYP  a JSON file {recording: [phone, ...] or "PH PH ..."}, phones in the 39-phone set

Every recording of REF must have a hypothesis, and every hypothesis a recording. The alignment and the counts are the definitions
the paper's tables were computed with (f1_protocol.align and judge, f1_public.judged and scores, run there on the GPU); the self
test checks them on the worked example of the paper (canonical TH IH NG K, heard S IH NG K).
"""
import hashlib
import json
import sys
from pathlib import Path

VERSION = "1.3"  # 1.1: strict with diagnosis; 1.2: MCC over places and the insertion rate first; 1.3: self-contained, self test
PHONES = "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
TIES, MATCH = "pair first", 1
RULES = ("usual", "intermediate", "strict", "places only", "heard phone")


def align(a, b):
    """Needleman-Wunsch (match 1, mismatch and gap -1; traceback from the end, ties: the pair, then a gap in b): [(i or None, j or None)]."""
    n, m = len(a), len(b); S = [[-j for j in range(m + 1)]]
    for i in range(1, n + 1):
        prev, row, x = S[-1], [-i], a[i - 1]
        for j in range(1, m + 1):
            row.append(max(prev[j - 1] + (MATCH if x == b[j - 1] else -1), prev[j] - 1, row[-1] - 1))
        S.append(row)
    i, j, res = n, m, []
    while i or j:
        pair = i and j and S[i][j] == S[i - 1][j - 1] + (MATCH if a[i - 1] == b[j - 1] else -1)
        if pair:
            i, j = i - 1, j - 1; res.append((i, j))
        elif i and S[i][j] == S[i - 1][j] - 1:
            i -= 1; res.append((i, None))
        else:
            j -= 1; res.append((None, j))
    return res[::-1]


def judge(ev, hyp):
    """Counts of one recording. usual: the walk over the heard phones (alignment heard-output); strict and places only: the
    canonical places (alignment canonical-output), strict adding the output phones between places, set against the learner's
    insertions there. Returns the three counters, the edits of the heard-output alignment and the number of heard phones."""
    ref = [c for c, _ in ev if c]; heard = [p for _, p in ev if p]; u, s, w = {}, {}, {}
    inc = lambda t, k, v=1: t.__setitem__(k, t.get(k, 0) + v)
    to_heard = {i: j for i, j in align(heard, hyp) if i is not None}; pairs = align(ref, hyp); to_ref = {i: j for i, j in pairs if i is not None}
    added, at = {}, 0
    for i, j in pairs:
        if i is None:
            inc(added, at)
        else:
            at = i + 1
    i = k = 0; extra = {}
    for c, p in ev:
        if p:
            j = to_heard[k]; same = j is not None and hyp[j] == p; k += 1
            if c == p:
                inc(u, "TA" if same else "FR")
            elif c:
                inc(u, "TR" if same or j is None or hyp[j] != c else "FA"); inc(u, "CD", int(same))
            else:
                inc(u, "FA" if j is None else "TR"); inc(u, "CD", int(same))
        if c:
            ok = to_ref[i] is not None and hyp[to_ref[i]] == c; i += 1
            if not p:
                inc(u, "FA" if ok else "TR"); inc(u, "CD", int(to_ref[i - 1] is None))
            for t in (s, w):
                inc(t, ("TA" if ok else "FR") if c == p else ("FA" if ok else "TR"))
        else:
            inc(extra, i)
    for g in set(added) | set(extra):
        a, x = added.get(g, 0), extra.get(g, 0)
        inc(s, "TR", min(a, x)); inc(s, "FR", max(0, a - x)); inc(s, "FA", max(0, x - a))
    edits = sum(i is None or j is None or heard[i] != hyp[j] for i, j in align(heard, hyp))
    return u, s, w, edits, len(heard)


def strict_diagnoses(ev, out):
    """The strict rule's true rejections that give what was heard: at a substituted place the output phone aligned with the canonical
    one is the heard phone; at a deleted place no output phone is aligned with it; between two places, added output phones of the
    same identity as the learner's inserted phones."""
    ref = [c for c, _ in ev if c]
    pairs = align(ref, out); to_ref = {i: j for i, j in pairs if i is not None}
    added, at = {}, 0
    for i, j in pairs:
        if i is None:
            added.setdefault(at, []).append(out[j])
        else:
            at = i + 1
    cd, i, inserted = 0, 0, {}
    for c, p in ev:
        if c:
            j = to_ref[i]; i += 1
            cd += c != p and ((p is None and j is None) or (p is not None and j is not None and out[j] == p))
        else:
            inserted.setdefault(i, []).append(p)
    for g, said in inserted.items():
        left = list(added.get(g, []))
        for p in said:
            if p in left:
                left.remove(p); cd += 1
    return cd


def counts(ev, hyp):
    """{rule: {TR, FR, FA}} of one recording under the six rules, with the usual TA and correct diagnoses, the number of output
    phones aligned with no heard phone (A), the edits and the heard phones."""
    u, s, w, edits, n = judge(ev, hyp)
    g = lambda t, k: t.get(k, 0)
    A = sum(i is None for i, _ in align([p for _, p in ev if p], hyp))
    cd, cds = g(u, "CD"), strict_diagnoses(ev, hyp)
    return {"usual": {"TR": g(u, "TR"), "FR": g(u, "FR"), "FA": g(u, "FA")},
            "intermediate": {"TR": g(u, "TR"), "FR": g(u, "FR") + A, "FA": g(u, "FA")},
            "strict": {"TR": g(s, "TR"), "FR": g(s, "FR"), "FA": g(s, "FA")},
            "places only": {"TR": g(w, "TR"), "FR": g(w, "FR"), "FA": g(w, "FA")},
            "heard phone": {"TR": cd, "FR": g(u, "FR"), "FA": g(u, "FA") + g(u, "TR") - cd},
            "strict+diag": {"TR": cds, "FR": g(s, "FR"), "FA": g(s, "FA") + g(s, "TR") - cds},
            "extra": {"TA": g(u, "TA"), "CD": cd, "A": A, "edits": edits, "heard": n, "correct": sum(bool(c) and c == p for c, p in ev)}}


def add(a, b):
    return {k: add(a[k], b[k]) if isinstance(a[k], dict) else a[k] + b[k] for k in a}


def f1(c):
    P, R = c["TR"] / max(1, c["TR"] + c["FR"]), c["TR"] / max(1, c["TR"] + c["FA"])
    return 2 * P * R / max(1e-9, P + R), P, R


def scores(c):
    """F1, precision and recall of each rule, MCC over places, insertion rate, DER, false rejection rate, PER from summed counts."""
    x = c["extra"]; res = {r: f1(c[r]) for r in (*RULES, "strict+diag")}
    tp, fp, fn = c["places only"]["TR"], c["places only"]["FR"], c["places only"]["FA"]; tn = x["correct"] - fp
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    res["MCC over places"] = (tp * tn - fp * fn) / den if den else 0.0
    res["insertion rate"] = x["A"] / x["heard"]
    res["diagnosis error rate"] = 1 - x["CD"] / max(1, c["usual"]["TR"])
    res["false rejection rate"] = c["usual"]["FR"] / max(1, c["usual"]["FR"] + x["TA"])
    res["phone error rate"] = x["edits"] / x["heard"]
    res["places counts"] = {"TR": tp, "FR": fp, "FA": fn, "TA": tn}
    return res


def total(truth, hyp):
    c = None
    for k in sorted(truth):
        v = counts(truth[k], hyp[k]); c = v if c is None else add(c, v)
    return c


def selftest():
    """The worked example of the paper: canonical TH IH NG K, heard S IH NG K (one substitution), three outputs."""
    ev = [("TH", "S"), ("IH", "IH"), ("NG", "NG"), ("K", "K")]
    tri = lambda tr, fr, fa: {"TR": tr, "FR": fr, "FA": fa}
    expected = {  # (a) writes TH; (b) adds V after TH; (c) writes S
        "TH IH NG K": {"usual": tri(0, 0, 1), "intermediate": tri(0, 0, 1), "strict": tri(0, 0, 1), "places only": tri(0, 0, 1),
                       "heard phone": tri(0, 0, 1), "strict+diag": tri(0, 0, 1)},
        "TH V IH NG K": {"usual": tri(1, 0, 0), "intermediate": tri(1, 1, 0), "strict": tri(0, 1, 1), "places only": tri(0, 0, 1),
                         "heard phone": tri(0, 0, 1), "strict+diag": tri(0, 1, 1)},
        "S IH NG K": {"usual": tri(1, 0, 0), "intermediate": tri(1, 0, 0), "strict": tri(1, 0, 0), "places only": tri(1, 0, 0),
                      "heard phone": tri(1, 0, 0), "strict+diag": tri(1, 0, 0)}}
    assert align("S IH NG K".split(), "TH V IH NG K".split()) == [(None, 0), (0, 1), (1, 2), (2, 3), (3, 4)]  # S meets V; TH is unpaired
    for out, want in expected.items():
        got = counts(ev, out.split())
        for rule, c in want.items():
            assert got[rule] == c, (out, rule, got[rule], c)
        assert got["extra"]["TA"] == 3 and got["extra"]["correct"] == 3, out
    assert counts(ev, "TH V IH NG K".split())["extra"]["A"] == 1 and counts(ev, [])["usual"] == tri(1, 3, 0)  # empty output: all rejected
    print(f"mdd_score {VERSION}: self test passed (worked example, six rules)")


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        selftest(); sys.exit(0)
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ref_path, hyp_path = map(Path, sys.argv[1:3])
    truth = {k: [tuple(e) for e in v] for k, v in json.loads(ref_path.read_text(encoding="utf8")).items()}
    hyp = {k: v.split() if isinstance(v, str) else list(v) for k, v in json.loads(hyp_path.read_text(encoding="utf8")).items()}
    if set(truth) != set(hyp):
        sys.exit(f"recordings differ: {len(set(truth) - set(hyp))} without a hypothesis, {len(set(hyp) - set(truth))} not in REF")
    unknown = {p for v in hyp.values() for p in v} - set(PHONES)
    if unknown:
        sys.exit(f"phones outside the 39-phone set: {sorted(unknown)}")
    s, floor = scores(total(truth, hyp)), scores(total(truth, {k: [] for k in truth}))
    ref_hash = hashlib.sha256(json.dumps([truth[k] for k in sorted(truth)]).encode()).hexdigest()[:8]
    print(f"mdd-f1|v{VERSION}|align:nw+1-1-1|ties:{TIES.replace(' ', '-')}|phones:39|ref:{len(truth)}rec:{ref_hash}")
    print(f"primary: MCC over canonical places {s['MCC over places']:.3f}  insertion rate {100 * s['insertion rate']:.1f} %  "
          f"(usual F1 {100 * s['usual'][0]:.1f}, for continuity)")
    print(f"{'rule':<14}{'F1':>7}{'P':>7}{'R':>7}{'floor F1':>10}")
    for r in (*RULES, "strict+diag"):
        print(f"{r:<14}" + "".join(f"{100 * x:7.1f}" for x in s[r]) + f"{100 * floor[r][0]:10.1f}")
    print(f"diagnosis error rate (usual) {100 * s['diagnosis error rate']:.1f}  false rejection rate (usual) {100 * s['false rejection rate']:.1f}  "
          f"phone error rate {100 * s['phone error rate']:.1f}")
    print("counts over canonical places (positive class: an error):", "  ".join(f"{k} {v:g}" for k, v in s["places counts"].items()))
