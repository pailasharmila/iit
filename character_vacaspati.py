#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Outputs (per run)
  <label>_char_stats.csv        – clusters/word, fixed C:V, …
  <label>_entropy_stats.csv     – H1, H2*, H3*, perplexities, redundancy
  <label>_word_trigrams.csv     – high-freq word trigrams (≥3)
  <label>_bigram_followers.csv  – word  → most-likely next-word
  <label>_char_ngrams.csv       – char bigrams & trigrams (≥5)
"""

import argparse, math, regex as re
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
from tqdm import tqdm

# ─────– regexes & Unicode sets ────────────────────────────────────────────────
WORD_RE      = re.compile(r"\p{Letter}[\p{Letter}\p{Mark}]+")        # strip digits/punct
X_RE         = re.compile(r"\X")                                     # grapheme cluster
CONSONANTS   = set(chr(c) for c in range(0x0995,0x09B0))|\
               set(chr(c) for c in range(0x09B2,0x09B4))|\
               set(chr(c) for c in range(0x09B6,0x09BC))|{"ড়","ঢ়","য়"}
DEP_VOWELS   = set("ািীুূেৈোৌৃৗ")
INDEP_VOWELS = set("অআইঈউঊঋঌএঐওঔ")
VOWELS_ALL   = DEP_VOWELS | INDEP_VOWELS
# ──────────────────────────────────────────────────────────────────────────────

def H(counter:Counter)->float:
    tot = sum(counter.values())
    return -sum(c/tot*math.log2(c/tot) for c in counter.values())

def maxH(m):       # maximal entropy if equiprobable
    return math.log2(m) if m else 0

def analyse(path:Path, label:str,
            min_word_ngram=3, min_char_ngram=5):

    # Counters
    stats = Counter()
    uni  = Counter(); bi = Counter(); tri = Counter()
    char_bi = Counter(); char_tri = Counter()
    followers   = defaultdict(Counter)
    word_tris   = Counter()

    with path.open(encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Scanning {label}"):
            words = WORD_RE.findall(line.lower())
            if len(words) < 2:                      # need ≥2 for most tasks
                continue

            # char-level n-grams (white-space removed)
            joined = "".join(words)
            chars  = list(joined)
            char_bi.update(zip(chars, chars[1:]))
            char_tri.update(zip(chars, chars[1:], chars[2:]))

            # C / V counts (per code-point, not per cluster)
            for ch in chars:
                stats["C" if ch in CONSONANTS else
                      "V" if ch in VOWELS_ALL else "other"] += 1

            # word n-grams
            uni.update(words)
            bi.update(zip(words, words[1:]))
            tri.update(zip(words, words[1:], words[2:]))
            word_tris.update(zip(words, words[1:], words[2:]))
            for w, nxt in zip(words, words[1:]):
                followers[w][nxt] += 1

            # grapheme-cluster stats
            for w in words:
                cl = X_RE.findall(w)
                stats["words"]    += 1
                stats["clusters"] += len(cl)
                stats["chars"]    += len(w)
                if cl and cl[0][0] in CONSONANTS:
                    stats["conj_depth_total"] += cl[0].count("্")+1

    # ── 1) character grouping table ───────────────────────────────────────────
    char_tbl = pd.Series({
        "Clusters/Word" : stats["clusters"]/stats["words"],
        "Chars/Cluster" : stats["chars"]/stats["clusters"],
        "C:V Ratio"     : stats["C"]/max(1,stats["V"]),
        "Avg Conj Depth": stats["conj_depth_total"]/max(1, stats["words"]),
        "Words"         : stats["words"], "C" : stats["C"], "V": stats["V"]
    })
    char_tbl.to_csv(f"{label}_char_stats.csv")

    # ── 2) entropy (conditional) & redundancy ────────────────────────────────
    H1 = H(uni)                                        # bits / word
    H2_joint = H(bi);      H2 = H2_joint - H1          # cond bits
    H3_joint = H(tri);     H3 = H3_joint - H2_joint    # cond bits

    red1 = 1 - H1 / maxH(len(uni))
    red2 = 1 - H2 / maxH(len(uni))                     # same denom: log|V|
    red3 = 1 - H3 / maxH(len(uni))

    ent_df = pd.DataFrame([{
        "Tokens" : sum(uni.values()), "Vocab" : len(uni),
        "H1 (bits)" : round(H1,3), "R1" : round(red1,3),
        "H2* (bits)": round(H2,3), "R2" : round(red2,3),
        "H3* (bits)": round(H3,3), "R3" : round(red3,3),
        "PP1" : round(2**H1,2),   "PP2" : round(2**H2,2), "PP3": round(2**H3,2)
    }])
    ent_df.to_csv(f"{label}_entropy_stats.csv", index=False)

    # ── 3) most-frequent next word ────────────────────────────────────────────
    rows = [(w, nxt, f) for w,c in followers.items()
                          for nxt, f in [c.most_common(1)[0]]
                          if f >= min_word_ngram]
    (pd.DataFrame(rows, columns=["word","next","freq"])
       .sort_values("freq",ascending=False)
       .to_csv(f"{label}_bigram_followers.csv", index=False))

    # ── 4) frequent word trigrams ────────────────────────────────────────────
    pd.DataFrame([( " ".join(t), f) for t,f in word_tris.items()
                                         if f >= min_word_ngram],
                 columns=["trigram","freq"])\
      .sort_values("freq",ascending=False)\
      .to_csv(f"{label}_word_trigrams.csv", index=False)

    # ── 5) char bigrams & trigrams ───────────────────────────────────────────
    pd.DataFrame([( "".join(k), v, 2) for k,v in char_bi.items()  if v>=min_char_ngram] +
                 [( "".join(k), v, 3) for k,v in char_tri.items() if v>=min_char_ngram],
                 columns=["ngram","freq","n"])\
      .sort_values("freq",ascending=False)\
      .to_csv(f"{label}_char_ngrams.csv", index=False)

    print(f"✓  {label}: H1={H1:.2f}, H2*={H2:.2f}, H3*={H3:.2f}")
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True, help="plain-text file")
    p.add_argument("--label",  required=True, help="prefix for output files")
    args = p.parse_args()
    analyse(Path(args.corpus), args.label)

