import random
import math
import numpy as np
import nltk
from collections import defaultdict
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
import csv

nltk.download('punkt', quiet=True)

# ─── CONFIG ─────────────────────────────────────────────────────────────────────
CORPUS_PATH = "/data/home/bangla/all/gutenberg_perplexity/split_data_newspaper/sample_5.txt"   # Replace with your 5M sentence file
KFOLDS      = 10
NGRAM_RANGE = [1, 2, 3, 4, 5]
# ────────────────────────────────────────────────────────────────────────────────

def load_sentences(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def build_ngram_model(tokens, n):
    model = defaultdict(lambda: defaultdict(int))
    for ng in ngrams(tokens, n):
        prefix, word = ng[:-1], ng[-1]
        model[prefix][word] += 1
    for prefix, counter in model.items():
        total = float(sum(counter.values()))
        for w in counter:
            counter[w] /= total
    return model

def perplexity(model, tokens, n):
    ngs = list(ngrams(tokens, n))
    if not ngs:
        return float('inf')
    log_sum = 0.0
    for ng in ngs:
        prefix, word = ng[:-1], ng[-1]
        p = model[prefix].get(word, 1e-6)
        log_sum += -math.log(p)
    return math.exp(log_sum / len(ngs))

def kfold_split(data, k):
    random.shuffle(data)
    fold_size = len(data) // k
    folds = [data[i * fold_size:(i + 1) * fold_size] for i in range(k)]
    return folds

def main():
    sentences = load_sentences(CORPUS_PATH)
    total = len(sentences)
    assert total >= 4_000_000, "Need exactly or at least 5 million sentences."

    sentences = sentences[:4_000_000]  # Restrict to 5M if larger
    print(f"✅ Loaded {len(sentences):,} sentences.")

    folds = kfold_split(sentences, KFOLDS)
    results = {n: [] for n in NGRAM_RANGE}

    for fold_idx in range(KFOLDS):
        print(f"\n📂 Fold {fold_idx+1}/{KFOLDS}")
        test_sents = folds[fold_idx]
        train_sents = [s for i, f in enumerate(folds) if i != fold_idx for s in f]

        train_tokens = [tok for sent in train_sents for tok in word_tokenize(sent)]
        test_tokens  = [tok for sent in test_sents  for tok in word_tokenize(sent)]

        for n in NGRAM_RANGE:
            model = build_ngram_model(train_tokens, n)
            ppl = perplexity(model, test_tokens, n)
            results[n].append(ppl)
            print(f"   → {n}-gram PPL = {ppl:.2f}")

    # Summary
    print("\n📊 Summary: Perplexity (mean ± std)")
    for n in NGRAM_RANGE:
        mean_p = np.mean(results[n])
        std_p = np.std(results[n], ddof=1)
        print(f"{n}-gram → {mean_p:.2f} ± {std_p:.2f}")

    # Save CSV
    out_csv = "perplexity_10fold_1_5_newspaper.csv"
    with open(out_csv, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["n_gram", "mean_perplexity", "stddev_perplexity"])
        for n in NGRAM_RANGE:
            mean_p = np.mean(results[n])
            std_p = np.std(results[n], ddof=1)
            writer.writerow([n, f"{mean_p:.2f}", f"{std_p:.2f}"])
    print(f"\n✅ Results saved to: {out_csv}")

if __name__ == "__main__":
    main()

