import matplotlib.pyplot as plt
import statistics
import os

def contains_bangla(word):
    bangla_chars = "অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ািীুূৃেৈোৌংঃঁ্"
    return any(char in bangla_chars for char in word)

def load_tokens(filepath, bangla_only=True):
    tokens = []
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            words = line.strip().split()
            if bangla_only:
                words = [w for w in words if contains_bangla(w)]
            tokens.extend(words)
    return tokens

def compute_ttr_chunks(tokens, chunk_size):
    ttrs = []
    for i in range(0, len(tokens), chunk_size):
        chunk = tokens[i:i+chunk_size]
        if len(chunk) < chunk_size:
            break
        ttr = len(set(chunk)) / len(chunk)
        ttrs.append(ttr)
    return ttrs

def evaluate_corpora(corpus_paths, labels, chunk_sizes):
    results = {size: {} for size in chunk_sizes}
    for label, path in zip(labels, corpus_paths):
        tokens = load_tokens(path)
        for size in chunk_sizes:
            ttr_list = compute_ttr_chunks(tokens, size)
            avg = statistics.mean(ttr_list)
            std = statistics.stdev(ttr_list) if len(ttr_list) > 1 else 0
            results[size][label] = (avg, std)

    return results

# ==== CONFIG ====
corpus_paths = [
    "bangla_vacaspati_singlefile.txt",  # replace with your file paths
    "bn.tok.txt",
    "bn.txt",
    "bn_dedup.txt"
]
corpus_labels = ["Literature", "Newspaper", "Social", "Social_deduplicated"]
chunk_sizes = [10000000]

# ==== RUN ====
results = evaluate_corpora(corpus_paths, corpus_labels, chunk_sizes)

# ==== DISPLAY ====
import pandas as pd
for size in chunk_sizes:
    print(f"\n--- TTR Results for Chunk Size: {size} ---")
    for label in corpus_labels:
        avg, std = results[size][label]
        print(f"{label}: Avg TTR = {avg:.4f}, Std = {std:.4f}")

# ==== PLOT ====
for size in chunk_sizes:
    avg_values = [results[size][label][0] for label in corpus_labels]
    std_values = [results[size][label][1] for label in corpus_labels]

    plt.figure(figsize=(18, 12))
    plt.bar(corpus_labels, avg_values, yerr=std_values, capsize=20)
    plt.title(f"TTR Comparison Across Corpora (Chunk Size: {size})")
    plt.ylabel("Average TTR")
    plt.xlabel("Corpus")
    plt.ylim(0, max(avg_values) + 0.05)
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig(f"ttr_comparison_{size}.png")
    plt.close()

