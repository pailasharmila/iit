import matplotlib.pyplot as plt
from collections import Counter
from nltk.util import ngrams
import random

# ---------- Helper functions ----------

def collect_ngram_counts(sentences, n):
    counts = Counter()
    for sent in sentences:
        tokens = tokenize_bangla(sent)
        for ng in ngrams(tokens, n, pad_left=True, pad_right=True, left_pad_symbol="<s>", right_pad_symbol="</s>"):
            counts[ng] += 1
    return counts

def evaluate_backoff(test_sentences, train_ngram_counts, n):
    total_tokens = 0
    exact_match = 0
    backoff_to_lower = 0
    backoff_to_lower2 = 0
    backoff_to_unigram = 0

    for sent in test_sentences:
        tokens = tokenize_bangla(sent)
        padded = ["<s>"]*(n-1) + tokens + ["</s>"]
        for i in range(n-1, len(padded)):
            total_tokens += 1
            found = False
            for backoff in range(n, 1, -1):
                context = tuple(padded[i-backoff+1:i+1])
                if train_ngram_counts.get(context, 0) > 0:
                    found = True
                    if backoff == n:
                        exact_match += 1
                    elif backoff == n-1:
                        backoff_to_lower += 1
                    elif backoff == n-2:
                        backoff_to_lower2 += 1
                    break
            if not found:
                backoff_to_unigram += 1

    return {
        "total_tokens": total_tokens,
        "exact_match": exact_match,
        "backoff_to_(n-1)": backoff_to_lower,
        "backoff_to_(n-2)": backoff_to_lower2,
        "backoff_to_unigram": backoff_to_unigram
    }

def compute_perplexity(results):
    exact = results["exact_match"]
    total = results["total_tokens"]
    return total / exact if exact > 0 else float('inf')

def tokenize_bangla(sentence):
    # Bangla tokenization (simple whitespace-based)
    return sentence.strip().split()

# ---------- Load data ----------
# Replace with your actual Bangla corpora paths
with open("bn.tok.txt", "r", encoding="utf-8") as f:
    news_sentences = [line.strip() for line in f if line.strip()]

with open("bangla_vacaspati_singlefile.txt", "r", encoding="utf-8") as f:
    lit_sentences = [line.strip() for line in f if line.strip()]

# ---------- Preprocessing ----------
random.seed(42)
random.shuffle(news_sentences)
random.shuffle(lit_sentences)

news_train = news_sentences[:int(0.9 * len(news_sentences))]
news_test  = news_sentences[int(0.9 * len(news_sentences)):]

lit_train = lit_sentences[:int(0.9 * len(lit_sentences))]
lit_test  = lit_sentences[int(0.9 * len(lit_sentences)):]

# ---------- Experiment Settings ----------
add_ratios = [0.1, 0.2, 0.5, 1.0]

results_news_target = {"3gram": [], "4gram": []}
results_lit_target = {"3gram": [], "4gram": []}

# ---------- 1. Add Literary onto Newspaper ----------
print("\nAdding Literary onto News...")

for ratio in add_ratios:
    added_size = int(ratio * len(lit_train))
    augmented_train = news_train + lit_train[:added_size]

    train_3gram = collect_ngram_counts(augmented_train, n=3)
    eval3 = evaluate_backoff(news_test, train_3gram, n=3)
    ppl3 = compute_perplexity(eval3)

    train_4gram = collect_ngram_counts(augmented_train, n=4)
    eval4 = evaluate_backoff(news_test, train_4gram, n=4)
    ppl4 = compute_perplexity(eval4)

    results_news_target["3gram"].append((ppl3, eval3))
    results_news_target["4gram"].append((ppl4, eval4))

# ---------- 2. Add Newspaper onto Literary ----------
print("\nAdding News onto Literature...")

for ratio in add_ratios:
    added_size = int(ratio * len(news_train))
    augmented_train = lit_train + news_train[:added_size]

    train_3gram = collect_ngram_counts(augmented_train, n=3)
    eval3 = evaluate_backoff(lit_test, train_3gram, n=3)
    ppl3 = compute_perplexity(eval3)

    train_4gram = collect_ngram_counts(augmented_train, n=4)
    eval4 = evaluate_backoff(lit_test, train_4gram, n=4)
    ppl4 = compute_perplexity(eval4)

    results_lit_target["3gram"].append((ppl3, eval3))
    results_lit_target["4gram"].append((ppl4, eval4))

# ---------- Plot Results ----------
def plot_results(results, target_name):
    for ngram in ["3gram", "4gram"]:
        perplexities = [ppl for ppl, _ in results[ngram]]
        exact_match_rate = [100 * evals["exact_match"] / evals["total_tokens"] for _, evals in results[ngram]]

        plt.figure(figsize=(10,5))
        plt.plot([r*100 for r in add_ratios], perplexities, marker='o', label="Approximate Perplexity")
        plt.plot([r*100 for r in add_ratios], exact_match_rate, marker='x', label="Exact Match %")
        plt.xlabel("Percentage of Additional Data (%)")
        plt.ylabel("Score")
        plt.title(f"{ngram.upper()} Model on {target_name}: Perplexity & Exact Match vs Additional Data")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{target_name.lower()}_{ngram}_ppl_exactmatch.png", dpi=150)
        plt.show()

plot_results(results_news_target, "News Test Set")
plot_results(results_lit_target, "Literature Test Set")

