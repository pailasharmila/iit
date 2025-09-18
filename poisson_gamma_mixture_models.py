import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from collections import Counter
from nltk.tokenize import word_tokenize

# Function to load corpus
def load_corpus(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()

# Function to compute word frequencies
def compute_word_frequencies(text):
    tokens = word_tokenize(text)
    word_counts = Counter(tokens)
    return word_counts

# Function to extract different fractions of a corpus
def get_corpus_splits(full_text, fractions):
    sentences = full_text.split("\n")  # Split into sentences
    return {f: " ".join(sentences[: int(len(sentences) * f)]) for f in fractions}

# Function to fit a Poisson-Gamma Mixture Model
def fit_poisson_gamma_model(word_counts):
    frequencies = list(word_counts.values())

    # Estimate parameters
    alpha = (np.mean(frequencies) ** 2) / np.var(frequencies)
    beta = np.mean(frequencies) / np.var(frequencies)

    # Generate Poisson-Gamma distribution (Negative Binomial Approximation)
    x = np.arange(0, max(frequencies) + 1)
    poisson_gamma_pmf = stats.nbinom.pmf(x, alpha, beta / (1 + beta))

    return x, poisson_gamma_pmf, alpha, beta

# File paths (update as needed)
literary_path = "bangla_vacaspati_singlefile.txt"
news_path = "bn.tok.txt"

# Load full corpora
literary_text = load_corpus(literary_path)
news_text = load_corpus(news_path)

# Define corpus fractions (including full corpus `1`)
fractions = [1/5, 1/4, 1/3, 1/2, 2/3, 3/4, 4/5, 9/10, 1]

# Get different-sized corpora for both literary and newspaper texts
literary_splits = get_corpus_splits(literary_text, fractions)
news_splits = get_corpus_splits(news_text, fractions)

# Store Poisson-Gamma distribution results
poisson_gamma_results = {}

# Compute Poisson-Gamma model for each fraction for both corpora
for fraction in fractions:
    literary_word_counts = compute_word_frequencies(literary_splits[fraction])
    news_word_counts = compute_word_frequencies(news_splits[fraction])

    x_lit, poisson_gamma_lit, alpha_lit, beta_lit = fit_poisson_gamma_model(literary_word_counts)
    x_news, poisson_gamma_news, alpha_news, beta_news = fit_poisson_gamma_model(news_word_counts)

    poisson_gamma_results[f"Fraction {fraction}"] = {
        "Literary Alpha": alpha_lit,
        "Literary Beta": beta_lit,
        "News Alpha": alpha_news,
        "News Beta": beta_news
    }

    print(f"Poisson-Gamma Model for Fraction {fraction}:")
    print(f"  Literary Corpus α = {alpha_lit:.4f}, β = {beta_lit:.4f}")
    print(f"  Newspaper Corpus α = {alpha_news:.4f}, β = {beta_news:.4f}")

# Save results in a text file
output_path = "poisson_gamma_distribution_results.txt"
with open(output_path, "w", encoding="utf-8") as file:
    for fraction, data in poisson_gamma_results.items():
        file.write(f"{fraction}: Literary α = {data['Literary Alpha']:.4f}, β = {data['Literary Beta']:.4f}, "
                   f"News α = {data['News Alpha']:.4f}, β = {data['News Beta']:.4f}\n")

# Plot Poisson-Gamma Model Trends
fractions_str = [str(f) for f in fractions]
literary_alphas = [poisson_gamma_results[f"Fraction {f}"]["Literary Alpha"] for f in fractions]
news_alphas = [poisson_gamma_results[f"Fraction {f}"]["News Alpha"] for f in fractions]

plt.figure(figsize=(8, 6))
plt.plot(fractions_str, literary_alphas, marker='o', linestyle='-', label="Literary Corpus (α)", color="blue")
plt.plot(fractions_str, news_alphas, marker='o', linestyle='-', label="Newspaper Corpus (α)", color="green")
plt.xlabel("Corpus Fraction")
plt.ylabel("Poisson-Gamma α (Rare Word Variability)")
plt.title("Poisson-Gamma Model Trend for Literary and Newspaper Corpora")
plt.legend()

# Save the plot
plot_path = "poisson_gamma_trend.png"
plt.savefig(plot_path)
plt.close()

print(f"Poisson-Gamma distribution results saved at: {output_path}")
print(f"Poisson-Gamma model trend plot saved at: {plot_path}")

