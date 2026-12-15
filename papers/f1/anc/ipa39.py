"""The map from recognizers' IPA symbols to the 39 L2-ARCTIC phones used in the paper, in one file with no dependency (Python 3
standard library only). The same tables as the code that made the paper's outputs: ARPA is f1_protocol.ARPA (the base
recognizer's table), EXTRA and UNNAMED are f1_public.EXTRA and f1_public.UNNAMED, and broad() is the helper f1_public.other_said
calls last (diacritics, modifiers and length marks dropped, some convention-neutral equivalences).

    from ipa39 import to39, vocabulary_table
    to39("ɹ")                     # ['R']
    to39("n̩")                    # ['AH', 'N']   syllabic consonants: a vowel and the consonant
    to39("x")                     # []            no equivalent: the token is dropped
    vocabulary_table(vocab, blank, name="timit-xlsr2")   # {token id: [phones]} for a CTC vocabulary {symbol: id}

The base recognizer's tokens are mapped with ARPA alone, after removing the length mark (f1_public.base_said); the other public
recognizers' tokens with EXTRA, then ARPA, then ARPA after broad() (f1_public.other_said). A token with no equivalent is dropped.
"""
import unicodedata


# The base recognizer's tokens in the corpus' phones.
ARPA = {"ɑ": "AA", "ɒ": "AA", "æ": "AE", "a": "AE", "ʌ": "AH", "ə": "AH", "ɐ": "AH", "ɔ": "AO", "aʊ": "AW", "aɪ": "AY", "b": "B", "tʃ": "CH", "d": "D", "ð": "DH", "ɛ": "EH", "e": "EH", "ɚ": "ER",
        "ɜ": "ER", "ɝ": "ER", "eɪ": "EY", "f": "F", "ɡ": "G", "h": "HH", "ɪ": "IH", "ᵻ": "IH", "i": "IY", "dʒ": "JH", "k": "K", "l": "L", "ɫ": "L", "m": "M", "n": "N", "ŋ": "NG", "oʊ": "OW", "əʊ": "OW", "o": "OW",
        "ɔɪ": "OY", "p": "P", "ɹ": "R", "r": "R", "ɾ": "T", "s": "S", "ʃ": "SH", "t": "T", "θ": "TH", "ʊ": "UH", "u": "UW", "v": "V", "w": "W", "j": "Y", "z": "Z", "ʒ": "ZH", "ɛɹ": "EH R", "ɪɹ": "IH R",

# Their symbols that the base's table (f1_protocol.ARPA) lacks even after broad(): TIMIT's flap and nasal flap, the barred or
# centralised high vowels, the breathy h, syllabic consonants (vowel and consonant, as the base's syllabic n).
EXTRA = {"dx": "T", "ɾ̃": "N", "ɪ̈": "IH", "ɨ": "IH", "ʉ": "UW", "ɦ": "HH", "l̩": "AH L", "m̩": "AH M", "ŋ̩": "AH NG", "ŋ̍": "AH NG"}
# A token that a vocabulary file names with no symbol (the recognizer jimregan/wav2vec2-xls-r-300m-phoneme-timit, stored as
# "timit-xlsr2"): its output 23 sits where TIMIT's voiced h falls in its order, and most of its emissions align with a heard HH.
UNNAMED = {("timit-xlsr2", 23): "ɦ"}

# saa_common.broad's sets: modifiers dropped, and the convention-neutral equivalences.
MODIFIERS = set("ʰʲʷˠˤ˺˞ˀ̚ʼ")
EQUIV = {"g": "ɡ", "ʧ": "tʃ", "ʤ": "dʒ", "r": "ɹ", "ɫ": "l", "ʦ": "ts", "ɝ": "ɜ", "ɚ": "ə", "æ": "a"}


def broad(ipa, keep=""):
    """Broad, convention-neutral IPA (saa_common.broad); modifiers in `keep` are kept."""
    s = unicodedata.normalize("NFD", ipa)
    s = "".join(c for c in s if c in keep or (unicodedata.category(c) != "Mn" and c not in MODIFIERS))
    for a, b in EQUIV.items():
        s = s.replace(a, b)
    return unicodedata.normalize("NFC", s.replace("ː", "").replace(" ", "").replace(".", ""))


def base39(symbol):
    """A token of the base recognizer (facebook/wav2vec2-xlsr-53-espeak-cv-ft): ARPA after removing the length mark."""
    return ARPA.get(symbol.replace("ː", ""), "").split()


def to39(symbol):
    """A token of another public recognizer: EXTRA, then ARPA (as written, then without the length mark), then ARPA after broad()."""
    for c in (symbol, symbol.replace("ː", "")):
        if c in EXTRA or c in ARPA:
            return (EXTRA.get(c) or ARPA[c]).split()
    return ARPA.get(broad(symbol), "").split()


def vocabulary_table(vocab, blank, name=None):
    """{token id: phones} for a CTC vocabulary {symbol: id}: each id read by the first symbol the vocabulary gives it, unnamed ids
    from UNNAMED, the blank left out."""
    sym = {}
    for s, i in vocab.items():
        sym.setdefault(i, s)
    sym |= {i: s for (n, i), s in UNNAMED.items() if n == name and i not in sym}
    return {i: to39(s) for i, s in sym.items() if i != blank}
