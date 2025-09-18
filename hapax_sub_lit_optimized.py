# hapax_sub_lit_fast.py
"""
Fast replacement for hapax_sub_lit.py
------------------------------------
• Reads the corpus once and keeps a global token list
• Computes hapax-legomena ratio & bigram-diversity on-the-fly
• Drops peak RAM from ~6-7× sample size to ~1.3× sample size
"""

import random
import numpy as np
from collections import Counter
from pathlib import Path
from tqdm import tqdm  

# ------------------------------------------------------------------ helpers
def hapax_ratio(tokens):
    """hapax-legomena / total tokens"""
    cnt = Counter(tokens)
    hapax = sum(1 for c in cnt.values() if c == 1)
    return hapax / len(tokens) if tokens else 0.0

def bigram_diversity(tokens):
    """
    unique-bigrams / total-bigrams  (×100)
    computed in one pass without building an intermediate list
    """
    if len(tokens) < 2:
        return 0.0
    uniq = set()
    prev = tokens[0]
    for tok in tokens[1:]:
        uniq.add((prev, tok))
        prev = tok
    return (len(uniq) / (len(tokens) - 1)) * 100.0

def subsample_tokens(tokens, proportion):
    """Return a *new* random-order subsample of `tokens`."""
    k = max(1, int(len(tokens) * proportion))
    # Using indices avoids copying the big list twice
    idx = random.sample(range(len(tokens)), k)
    return [tokens[i] for i in idx]

# ------------------------------------------------------------------ main
def process_corpus(
    input_file="combined_newspapers.txt",
    output_file="subsampling_results_merged_hapax.txt",
    proportions=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    runs=10,
):
    if not Path(input_file).exists():
        raise FileNotFoundError(input_file)

    print("Loading & tokenising corpus once …")
    tokens = Path(input_file).read_text("utf-8", "replace").split()
    total_words = len(tokens)
    print(f"  → {total_words:,} tokens\n")

    results_txt = []

    #  2. Add tqdm to the outer loop for proportions
    for p in tqdm(proportions, desc="Processing Proportions"):
        hapax_vals, bigram_vals = [], []

        #  3. Add a nested tqdm for the inner loop of runs
        # `leave=False` removes the inner bar after it completes, keeping the output clean.
        for _ in tqdm(range(runs), desc=f"  → Runs for {p*100:.0f}%", leave=False):
            sample = subsample_tokens(tokens, p)
            hapax_vals.append(hapax_ratio(sample))
            bigram_vals.append(bigram_diversity(sample))
            # free immediately
            del sample

        line = (
            f"Subsample {p:.2f} ({int(p*100)}% of corpus):\n"
            f"  Mean Hapax Ratio      : {np.mean(hapax_vals):.5f}  "
            f"(±{np.std(hapax_vals):.5f})\n"
            f"  Mean Bigram Diversity: {np.mean(bigram_vals):.2f}% "
            f"(±{np.std(bigram_vals):.2f}%)\n"
            + "-" * 80 + "\n"
        )
        # We print after the inner loop is done, so the bars don't interfere
        results_txt.append(line)

    # Print all results at the end for a clean log
    print("\n" + "".join(results_txt))
    
    Path(output_file).write_text("".join(results_txt), "utf-8")
    print(f"Saved report → {output_file}")

# ------------------------------------------------------------------
if __name__ == "__main__":
    process_corpus()