# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Writes cited.bib: the entries main.tex and appendix.tex cite, under short keys, from the registry-generated files copied from
the two studies: references-mech.bib (paper_mech, fetch_refs.sh; title words checked) and references-p1.bib and
references-p1-extra.bib (paper). A key used by both studies for different works was renamed: the mechanism study's
« zhang2022 » (Are All Layers Created Equal?) is « zhang2022layers », its « bharadwaj2026 » (PRiSM) is « bharadwaj2026prism ».
Fails when a cited key has no entry or matches several, or (mechanism study's keys) when its title is not the one checked.

Usage: python make_bib.py <paper folder>
"""
import re
import sys
from pathlib import Path

paper = Path(sys.argv[1])
# The mechanism study's keys: short key -> (a distinctive piece of the entry's identifier, words of the title read on its page)
ENTRIES = {
    "xu2022": ("10.21437/Interspeech.2022-60", "Zero-shot Cross-lingual Phoneme Recognition"),
    "conneau2021": ("10.21437/Interspeech.2021-329", "Unsupervised Cross-Lingual Representation Learning"),
    "l2arctic2018": ("10.21437/Interspeech.2018-1110", "L2-ARCTIC: A Non-native English Speech Corpus"),
    "weinberger2011": ("10.1163/9789401206884_014", "The Speech Accent Archive"),
    "witt2000": ("10.1016/S0167-6393(99)00044-8", "Phone-level pronunciation scoring"),
    "shahin2025": ("10.1016/j.specom.2025.103249", "Phonological level wav2vec2-based Mispronunciation Detection"),
    "zhao2025": ("10.1109/icassp49660.2025.10889577", "Regarding the Existence of the Internal Language Model"),
    "yang2025": ("10.21437/interspeech.2025-1378", "Label-Context-Dependent Internal Language Model Estimation"),
    "pasad2021": ("10.1109/asru51503.2021.9688093", "Layer-Wise Analysis of a Self-Supervised Speech Representation Model"),
    "pasad2023": ("10.1109/icassp49357.2023.10096149", "Comparative Layer-Wise Analysis"),
    "walther2016": ("10.1016/j.neuroimage.2015.12.012", "Reliability of dissimilarity measures"),
    "kirkpatrick2017": ("10.1073/pnas.1611835114", "Overcoming catastrophic forgetting"),
    "povey2018": ("10.1109/icassp.2018.8462497", "A Time-Restricted Self-Attention Layer for ASR"),
    "timit1993": ("10.6028/nist.ir.4930", "TIMIT"),
    "panayotov2015": ("10.1109/icassp.2015.7178964", "Librispeech"),
    "cao2026": ("10.1109/taslpro.2026.3654852", "Segmentation-Free Goodness of Pronunciation"),
    "tortel2008": ("10.4000/tipa.321", "ANGLISH"),
    "elkheir2023": ("10.21437/slate.2023-6", "SpeechBlender"),
    "zhang2022gen": ("10.21437/interspeech.2022-209", "L2-GEN"),
    "vctk2019": ("10.7488/ds/2645", "CSTR VCTK Corpus"),
    "demirsahin2020": ("2020.lrec-1.804", "Open-source Multi-speaker Corpora"),
    "baevski2020": ("NEURIPS2020_92d1e1eb", "wav2vec 2.0"),
    "bartelds2022": ("10.1016/j.wocn.2022.101137", "Neural Representations for Modeling Variation in Speech"),
    "toro2026": ("eprint={2612.05214}", "Global Patterns of English"),
    "yang2023": ("10.21437/interspeech.2023-2254", "What Can an Accent Identifier Learn?"),
    "wang2025": ("eprint={2503.04814}", "Normalization through Fine-tuning"),
    "cheng2026": ("eprint={2608.30853}", "Linguistic Distance Segregates Latent Representations"),
    "li2018": ("pmlr-v80-li18a", "Explicit Inductive Bias for Transfer Learning"),
    "qian2024": ("10.21437/interspeech.2024-1045", "Adding a New Language to ASR Foundation Models"),
    "vandereeckt2022": ("10.23919/eusipco55093.2022.9909589", "Continual Learning for Monolingual End-to-End"),
    "jain2019": ("jain-wallace-2019-attention", "Attention is not Explanation"),
    "meng2025": ("eprint={2505.22487}", "Effective Context in Neural Speech Models"),
    "deheerkloots2024": ("10.21437/interspeech.2024-2490", "Human-like Linguistic Biases in Neural Speech Models"),
    "pouw2024": ("10.1162/coli_a_00526", "Perception of Phonological Assimilation"),
    "mohebbi2023": ("mohebbi-etal-2023-homophone", "Homophone Disambiguation Reveals Patterns of Context Mixing"),
    "zhang2022": ("JMLR:v23:20-069", "Are All Layers Created Equal?"),
    "lee2023": ("eprint={2210.11466}", "Surgical Fine-Tuning"),
    "liu2021": ("liu-etal-2021-dexperts", "DExperts"),
    "li2023": ("li-etal-2023-contrastive", "Contrastive Decoding"),
    "das2023": ("10.1109/icassp49357.2023.10096405", "Mask The Bias"),
    "bharadwaj2026": ("eprint={2601.14046}", "PRiSM"),
    "choi2026": ("eprint={2603.12642}", "Position-dependent Orthogonal Subspaces"),
    "fu2021": ("eprint={2104.08428}", "A Full Text-Dependent End to End Mispronunciation Detection"),
    "zhang2021": ("10.1109/slt48900.2021.9383521", "On the Usefulness of Self-Attention"),
    "shi2021": ("eprint={2010.10759}", "Emformer"),
    "zhang2020u2": ("eprint={2012.05481}", "Unified Streaming and Non-streaming Two-pass"),
    "zhang2020tt": ("10.1109/icassp40776.2020.9053896", "Transformer Transducer"),
    "kumar2022": ("eprint={2202.10054}", "Fine-Tuning can Distort Pretrained Features"),
    "shi2020": ("10.21437/interspeech.2020-2953", "Context-aware Goodness of Pronunciation"),
    "wortsman2022": ("10.1109/cvpr52688.2022.00780", "Robust fine-tuning of zero-shot models"),
    "peng2021": ("10.21437/interspeech.2021-1344", "A Study on Fine-Tuning wav2vec2.0 Model for the Task of Mispronunciation Detection"),
    "xu2021": ("10.21437/interspeech.2021-777", "Explore wav2vec 2.0 for Mispronunciation Detection"),
    "leung2019": ("10.1109/icassp.2019.8682654", "CNN-RNN-CTC Based End-to-end Mispronunciation Detection and Diagnosis"),
    "gelman2006": ("10.1198/000313006x152649", "is not Itself Statistically Significant"),
    "metzger2026": ("10.21437/interspeech.2026-3271", "Scaling Human and G2P Supervision"),
    "belinkov2017": ("NIPS2017_b069b341", "Analyzing Hidden Representations in End-to-End Automatic Speech Recognition Systems"),
    "prasad2020": ("2020.acl-main.345", "How Accents Confound"),
    "hsu2021robust": ("10.21437/interspeech.2021-236", "Robust wav2vec 2.0"),
    "graves2006": ("10.1145/1143844.1143891", "Connectionist temporal classification"),
    "babu2022": ("10.21437/interspeech.2022-143", "XLS-R: Self-supervised Cross-lingual Speech Representation Learning"),
    "hu2015": ("10.1016/j.specom.2014.12.008", "Improved mispronunciation detection with deep neural network"),
    "kobayashi2020": ("kobayashi-etal-2020-attention", "Attention is Not Only a Weight"),
    "zeyer2021": ("eprint={2105.14849}", "Why does CTC result in peaky behavior"),
    # Added after the second review; each record read on its arXiv or ACL Anthology page.
    "mohebbi2023vz": ("mohebbi-etal-2023-quantifying", "Quantifying Context Mixing in Transformers"),
    "rehman2025": ("eprint={2508.15316}", "CUPE"),
    "aparin2026": ("eprint={2602.05027}", "AudioSAE"),
    "shi2026": ("eprint={2610.20830}", "PEDBench"),
    # Added after the third review; each record read on its arXiv, ACL Anthology, NeurIPS or PMLR page.
    "yang2020sa": ("eprint={2006.03265}", "Understanding Self-Attention of Self-Supervised Audio Transformers"),
    "hewitt2019": ("hewitt-liang-2019-designing", "Designing and Interpreting Probes with Control Tasks"),
    "elazar2021": ("10.1162/tacl_a_00359", "Amnesic Probing"),
    "vig2020": ("NEURIPS2020_92650b2e", "Causal Mediation Analysis"),
    "geiger2021": ("NEURIPS2021_4f5c422f", "Causal Abstractions of Neural Networks"),
    "kornblith2019": ("pmlr-v97-kornblith19a", "Similarity of Neural Network Representations Revisited"),
}
ENTRIES["zhang2022layers"] = ENTRIES.pop("zhang2022"); ENTRIES["bharadwaj2026prism"] = ENTRIES.pop("bharadwaj2026")
MECH = ENTRIES
ICLR = {"kumar2022": ("2022", None, "https://iclr.cc/virtual/2022/oral/5946"),
        "lee2023": ("2023", None, "https://iclr.cc/virtual/2023/poster/12230")}
# Not on arXiv and no registry reachable: typed from the conference's page (https://iclr.cc/virtual/2022/poster/6116, 2026-12-14).
TYPED = {"companion": "@misc{companion,\n      title={{Fine-Tuning on Dictionary Labels Hurts, a Second Opinion Helps: Mispronunciation Detection without Annotated Learner Speech}},\n"
                      "      author={Eleouet, Matt\u00e9o},\n      howpublished={Companion preprint, released with this paper},\n      year={2026}\n}",
         "shim2022": "@inproceedings{shim2022,\n      title={{Understanding the Role of Self Attention for Efficient Speech Recognition}},\n"
                     "      author={Shim, Kyuhong and Choi, Jungwook and Sung, Wonyong},\n"
                     "      booktitle={International Conference on Learning Representations (ICLR)},\n      year={2022},\n"
                     "      url={https://openreview.net/forum?id=AvcfxqRy4Y}\n}"}
TYPED.pop("companion")
# The fine-tuning study's keys: short key -> a distinctive piece of the entry's identifier (arXiv number or DOI)
ENTRIES = {
    "xu2022": "10.21437/Interspeech.2022-60", "conneau2021": "10.21437/Interspeech.2021-329", "baevski2020": "92d1e1eb1cd6f9fba3227870bb6d7f07", "graves2006": "10.1145/1143844.1143891",
    "ardila2020": "2020.lrec-1.520", "witt2000": "10.1016/S0167-6393(99)00044-8", "metzger2026": "10.21437/interspeech.2026-3271", "yang2022": "10.21437/Interspeech.2022-11039",
    "shahin2024": "10.21437/Interspeech.2024-2217", "shahin2025": "10.1016/j.specom.2025.103249", "vidal2023": "10.21437/SLaTE.2023-15", "nijat2026": "10.3390/app16020647", "geng2026": "10.21437/interspeech.2026-711",
    "yang2025": "10.21437/interspeech.2025-1378", "elkheir2023": "10.21437/slate.2023-6", "l2gen2022": "10.21437/Interspeech.2022-209", "zhang2022": "10.21437/Interspeech.2022-870",
    "korzekwa2022": "10.1016/j.specom.2022.06.003", "strik2007": "10.21437/Interspeech.2007-512", "grafe2025": "10.1109/asru65441.2025.11434768", "kumar2026": "2609.30160",
    "tu2026": "10.1109/icassp55912.2026.11462649", "liu2026": "2611.29985", "demirsahin2020": "2020.lrec-1.804", "vctk2019": "10.7488/ds/2645", "weinberger2011": "10.1163/9789401206884_014",
    "l2arctic2018": "10.21437/Interspeech.2018-1110", "speechocean2021": "10.21437/Interspeech.2021-1259", "mls2020": "10.21437/interspeech.2020-2826", "bisani2004": "10.1109/ICASSP.2004.1326009",
    "kumar2022": "UYneFzXSJWh", "li2018": "v80/li18a.html", "wortsman2022": "10.1109/CVPR52688.2022.00780", "park2019": "10.21437/Interspeech.2019-2680", "howard2018": "10.18653/v1/P18-1031",
    "yao2025": "CIs9x2ZRgh", "choi2025": "2025.naacl-long.132", "zipa2025": "2025.acl-long.961", "xeus2026": "10.21437/interspeech.2026-1462", "powsm2025": "2026.acl-long.813", "gbphone2025": "10.57967/hf/4818",
    "hsu2021": "10.21437/interspeech.2021-236", "seamless2023": "Seamless: Multilingual Expressive", "matcha2024": "10.1109/icassp48485.2024.10448291", "yang2021superb": "10.21437/interspeech.2021-1775", "panphon2016": "C16-1328", "cao2026": "10.1109/TASLPRO.2026.3654852",
    "hinton2015": "eprint={1503.02531}", "franco2000": "10.1016/s0167-6393(99)00045-x", "chebotar2016": "10.21437/interspeech.2016-1190", "timit1993": "10.6028/nist.ir.4930", "phy2022": "10.57967/HF/0125",
    "pasad2021": "10.1109/asru51503.2021.9688093", "zhao2025": "10.1109/icassp49660.2025.10889577", "sara2026": "2606.19910", "huper2026": "2602.01634",
    "panayotov2015": "10.1109/icassp.2015.7178964", "peng2021": "10.21437/Interspeech.2021-1344", "xu2021": "10.21437/Interspeech.2021-777",
    "kurata2019": "10.21437/Interspeech.2019-1952", "babu2022": "10.21437/interspeech.2022-143", "hu2015": "10.1016/j.specom.2014.12.008",
    "li2020": "10.1109/icassp40776.2020.9054362", "geirhos2020": "10.1038/s42256-020-00257-z", "gontijolopes2022": "BK-4qbGgIE3", "fiscus1997": "10.1109/ASRU.1997.659110", "gong2022": "10.1109/icassp43922.2022.9746743",
    "eleouet2026mech": "Where Does Fine-Tuning Lose Mispronunciation Detection in a CTC Phone Recognizer?",
    "eleouet2026f1": "Longer Outputs Score Higher: What the Usual F1 on L2-ARCTIC Rewards", "parikh2025": "10.21437/interspeech.2025-1012",
    "parikh2025b": "10.21437/interspeech.2025-829", "phan2025": "10.21437/interspeech.2025-1375", "liu2018": "Connectionist Temporal Classification with Maximum Entropy",
    "glocker2023": "doi={10.21437/interspeech.2023-772}", "tweddle2026": "10.3390/electronics15173873", "partridge2026": "10.7275/amphonology.3874",
    "bharadwaj2026": "eprint={2607.09020}"}
P1 = {k: v for k, v in ENTRIES.items() if k not in MECH and not k.startswith("eleouet2026")}
# Theory (references-theory.bib, fetch_refs.sh's theory block): (identifier, words of the title read on the record, 2026-12-15:
# Crossref for the chapter, Europe PMC for the articles, whose abstracts were read before citing).
THEORY = {"best2007": ("10.1075/lllt.17.07bes", "Nonnative and second-language speech perception"),
          "kuhl1991": ("10.3758/bf03212211", "perceptual magnet effect"),
          "kuhl2008": ("10.1098/rstb.2007.2154", "native language magnet theory expanded"),
          "warren1970": ("10.1126/science.167.3917.392", "Perceptual Restoration of Missing Speech Sounds"),
          "ganong1980": ("10.1037/0096-1523.6.1.110", "Phonetic categorization in auditory word perception")}
MECH = MECH | THEORY


def blocks_of(*names):
    found = []
    for name in names:
        text = (paper / name).read_text(encoding="utf8")
        for m in re.finditer(r"^\s*@\w+\{", text, re.M):
            depth, i = 0, m.end() - 1
            while True:
                depth += {"{": 1, "}": -1}.get(text[i], 0); i += 1
                if not depth:
                    break
            found.append((text[m.start():i].strip(), name))
    return found


MB, PB = blocks_of("references-mech.bib", "references-theory.bib"), blocks_of("references-p1.bib", "references-p1-extra.bib")
used = {k.strip() for f in [paper / "main.tex", paper / "appendix.tex", paper / "overview.tex", *sorted((paper / "generated").glob("*.tex"))] if f.exists()
        for m in re.findall(r"\\cite\w*\*?(?:\[[^]]*\])*\{([^}]*)\}", f.read_text(encoding="utf8")) for k in m.split(",")}
missing = used - set(MECH) - set(P1) - set(TYPED)
assert not missing, f"cited without an entry: {missing}"
out = []
for key in sorted(used):
    if key in TYPED:
        out.append(TYPED[key]); continue
    if key in MECH:
        ident, title = MECH[key]
        found = [b for b, _ in MB if ident.lower() in b.lower()]
        assert len(found) == 1, f"{key}: {len(found)} entries"
        b = found[0]
        assert title.lower() in re.sub(r"[{}]", "", b).lower(), f"{key}: the title is not the one checked"
    else:
        found = [(b, n) for b, n in PB if P1[key].lower() in b.lower()]
        if len(found) > 1:  # both files may hold it: the extra file's one came from the publisher's record
            found = [(b, n) for b, n in found if n == "references-p1-extra.bib"]
        assert len(found) == 1, f"{key}: {len(found)} entries"
        b = found[0][0]
    b = re.sub(r"^(@\w+\{)[^,]*,", rf"\g<1>{key},", b)
    b = re.sub(r"\b(url|DOI|doi|ISSN|ISBN|keywords|copyright|collection|series|language|month|editor|note|primaryClass|address|abstract)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"(?:[^\"])*\"|[A-Za-z]+)\s*,?\s*", "", b, flags=re.S)
    b = b.replace("&amp;", r"\&").replace("–", "--").replace("—", "---").replace("’", "'")
    if "archivePrefix" in b:  # arXiv entries print their number
        n = re.search(r"eprint\s*=\s*\{([^}]*)\}", b).group(1)
        b = re.sub(r"(title\s*=)", rf"howpublished={{arXiv:{n}}}, \1", b, count=1)
    b = re.sub(r"(?<![\w])title\s*=\s*(?:\"([^\"]*)\"|\{((?:[^{}]|\{[^{}]*\})*)\})\s*,", lambda m: "title={{" + (m[1] or m[2]) + "}},", b, count=1, flags=re.S)
    # What the registries garble: a person entered as an organisation, a collective name, a missing year.
    b = b.replace("@inbook{", "@incollection{").replace("BRILL", "Brill").replace("Hugo Van hamme", "{Van hamme}, Hugo").replace("Hamme, Hugo Van", "{Van hamme}, Hugo")
    b = b.replace("Yassine El Kheir", "{El Kheir}, Yassine").replace("EL Kheir, Yassine", "{El Kheir}, Yassine").replace("{{Mark Huckvale}}", "{Huckvale, Mark}")
    b = b.replace("Steven Vander Eeckt", "{Vander Eeckt}, Steven").replace("LI, Xuhong", "Li, Xuhong").replace("Van Hamme, Hugo", "{Van hamme}, Hugo").replace("Wet, Febe de", "de Wet, Febe")
    b = b.replace("DARPA TIMIT::", "DARPA TIMIT:").replace("Zhan, Jinsong", "Zhang, Jinsong").replace("Shu-wen Yang", "Yang, Shu-wen")
    b = re.sub(r"author=\{Seamless Communication and .*?\},", "author={{Seamless Communication} and others},", b, flags=re.S)
    b = re.sub(r"\bpages\s*=\s*\{\}\s*,?\s*", "", b)  # NeurIPS files may leave it empty
    if key == "timit1993" and "LDC93S1" not in b:  # the corpus as distributed
        b = b.rstrip().rstrip("}").rstrip().rstrip(",") + ", note={Linguistic Data Consortium, LDC93S1} }"
    if key in ICLR and key in MECH:
        year, url, _ = ICLR[key]
        b = re.sub(r"(?<![\w])(howpublished|eprint|archivePrefix|year)\s*=\s*\{[^}]*\}\s*,?\s*", "", b).replace("@misc{", "@inproceedings{", 1)
        b = (b.rstrip().rstrip("}").rstrip().rstrip(",") + ",\n      booktitle={International Conference on Learning Representations (ICLR)},\n"
             + f"      year={{{year}}}" + (f",\n      url={{{url}}}" if url else "") + "\n}")
    b = re.sub(r"ICASSP (\d{4}) - \d{4} IEEE International Conference on Acoustics, Speech and Signal Processing \(ICASSP\)", r"IEEE ICASSP \1", b)
    b = re.sub(r"(\d{4}) IEEE International Conference on Acoustics, Speech and Signal Processing \(ICASSP\)", r"IEEE ICASSP \1", b)
    b = re.sub(r"Proceedings of the 23rd international conference on Machine learning\s+-\s+ICML '06", "International Conference on Machine Learning (ICML)", b)
    if b.lower().startswith("@inproceedings"):  # the proceedings' title names the venue; its publisher only lengthens the list
        b = re.sub(r"(?<![\w])publisher\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\")\s*,?\s*", "", b)
    if b.startswith("@misc") and "publisher" in b:  # plainnat prints no publisher for @misc
        b = re.sub(r"publisher\s*=", "howpublished =", b)
    if key == "kuhl2008":  # Crossref gives the online year; the issue (363, 1493) is 2008, as Europe PMC records it
        b = b.replace("year={2007}", "year={2008}")
    b = b.replace("“", "``").replace("”", "''")
    if key == "bisani2004" and "year" not in b:
        b = b.rstrip("} \n,") + "}, year={2004}}"
    out.append(b if b.rstrip().endswith("}") else b + "}")
(paper / "cited.bib").write_text("% Written by make_bib.py; do not edit.\n\n" + "\n\n".join(out) + "\n", encoding="utf8")
print(len(out), "entries")
