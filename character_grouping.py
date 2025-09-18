#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run with, e.g.:
    python corpus_stats.py --corpus vacaspati_news.txt --label vacaspati
    python corpus_stats.py --corpus merged_corpus.txt   --label merged
Produces:
    vacaspati_char_stats.csv
    vacaspati_entropy_stats.csv
    vacaspati_bigram_followers.csv
(and the same three for 'merged')
"""

import argparse, math, regex as re
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
from tqdm import tqdm

# ---------- helpers ----------------------------------------------------------
WORD_RE      = re.compile(r"\p{Word}+")
CLUSTER_RE   = re.compile(r"\X")             # Unicode extended grapheme cluster
CONSONANTS   = set(chr(c) for c in range(0x0995,0x09B0))|\
               set(chr(c) for c in range(0x09B2,0x09B4))|\
               set(chr(c) for c in range(0x09B6,0x09BC))|{"ড়","ঢ়","য়"}
INDEP_VOWELS = set("অআইঈউঊঋঌএঐওঔ")

def classify_cluster(cl:str)->str:
    """Return C, V or O for a Bangla grapheme cluster."""
    if cl[0] in INDEP_VOWELS: return "V"
    if cl[0] in CONSONANTS:   return "C"
    return "O"

def entropy(counter:Counter)->float:
    tot = sum(counter.values())
    return -sum(c/tot*math.log2(c/tot) for c in counter.values() if c)

def redundancy(counter:Counter, H:float)->float:
    maxH = math.log2(len(counter)) if counter else 0
    return 1 - H/maxH if maxH else 0
# -----------------------------------------------------------------------------

def analyse_corpus(corpus_path:Path, label:str, min_bigram_freq:int=2):
    """Compute all requested stats and write three CSV files."""
    # --- collectors ----------------------------------------------------------
    stats             = Counter()           # char-grouping aggregates
    unigram, bigram, trigram = Counter(), Counter(), Counter()
    follower_counts   = defaultdict(Counter)  # word -> Counter(next_words)
    # -------------------------------------------------------------------------

    with corpus_path.open(encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Scanning {label}"):
            words = WORD_RE.findall(line)
            N = len(words)
            # char-grouping section
            for w in words:
                clusters = CLUSTER_RE.findall(w)
                stats["words"]     += 1
                stats["clusters"]  += len(clusters)
                stats["chars"]     += len(w)
                for cl in clusters:
                    stats[f"type_{classify_cluster(cl)}"] += 1
                    depth = cl.count("্")+1 if "্" in cl else 1
                    stats["conj_depth_total"] += depth
            # n-gram section
            unigram.update(words)
            bigram.update(zip(words, words[1:]))
            trigram.update(zip(words, words[1:], words[2:]))
            for a,b in zip(words, words[1:]):
                follower_counts[a][b] += 1

    # ---------- 1) character-group stats -------------------------------------
    char_summary = {
        "Clusters/Word"  : stats["clusters"]/stats["words"],
        "Chars/Cluster"  : stats["chars"]/stats["clusters"],
        "C:V Ratio"      : stats["type_C"]/max(1,stats["type_V"]),
        "Avg Conj Depth" : stats["conj_depth_total"]/max(1,stats["type_C"]),
        "Total Words"    : stats["words"],
    }
    pd.Series(char_summary).to_csv(f"{label}_char_stats.csv")

    # ---------- 2) entropy + redundancy --------------------------------------
    H1, H2, H3 = entropy(unigram), entropy(bigram), entropy(trigram)
    R1, R2, R3 = (redundancy(unigram,H1), redundancy(bigram,H2),
                  redundancy(trigram,H3))
    ent_row = {
        "Tokens"     : sum(unigram.values()),
        "Vocab |V|"  : len(unigram),
        "Bigrams"    : len(bigram),
        "Trigrams"   : len(trigram),
        "H1" : H1, "R1": R1,
        "H2" : H2, "R2": R2,
        "H3" : H3, "R3": R3
    }
    pd.DataFrame([ent_row]).to_csv(f"{label}_entropy_stats.csv", index=False)

    # ---------- 3) most-frequent followers -----------------------------------
    rows=[]
    for w,counter in follower_counts.items():
        nxt, freq = counter.most_common(1)[0]
        if freq>=min_bigram_freq:
            rows.append((w,nxt,freq))
    (pd.DataFrame(rows,columns=["word","most_freq_next","freq"])
       .sort_values("freq",ascending=False)
       .to_csv(f"{label}_bigram_followers.csv",index=False))

    print(f"✓ {label}: 3 files written")

# ------------------------------- main ----------------------------------------
if __name__ == "__main__":
    argp = argparse.ArgumentParser()
    argp.add_argument("--corpus", required=True,
                      help="Plain-text corpus file (one sentence per line).")
    argp.add_argument("--label",  required=True,
                      help="Short label used as prefix for output files.")
    args = argp.parse_args()

    analyse_corpus(Path(args.corpus), args.label)

