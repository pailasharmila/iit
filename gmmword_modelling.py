import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.mixture import GaussianMixture
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA

# Step 1: Merge corpora and normalize punctuation spacing
def normalize_bangla_punctuation(text):
    # Add space before Bangla punctuations
    puncts = ['।', ',', '!', '?', ':', ';', ')', ']', '}', '"', "'"]
    for p in puncts:
        text = text.replace(p, ' ' + p)
    return text

def merge_corpora(literary_path, newspaper_path, merged_path):
    with open('bangla_vacaspati_singlefile.txt', 'r', encoding='utf-8') as f1, \
         open('bn.tok.txt', 'r', encoding='utf-8') as f2, \
         open('merged_corpus.txt', 'w', encoding='utf-8') as fout:
        for line in f1:
            fout.write(normalize_bangla_punctuation(line.strip()) + "\n")
        fout.write("\n")
        for line in f2:
            fout.write(normalize_bangla_punctuation(line.strip()) + "\n")
    print(f"[✓] Merged corpus saved to: {merged_path}")

# Step 2: Rare Word Modeling (whitespace tokenization)
def rare_word_modeling(merged_path):
    with open(merged_path, 'r', encoding='utf-8') as f:
        text = f.read().lower()
    tokens = text.split()
    total_tokens = len(tokens)
    counter = Counter(tokens)
    sorted_items = counter.most_common()

    ranks = np.log1p(np.arange(1, len(sorted_items)+1))
    freqs = np.array([item[1] for item in sorted_items])
    norm_freqs = freqs / np.sum(freqs)

    X = np.column_stack((ranks, norm_freqs))
    gmm = GaussianMixture(n_components=3, random_state=42)
    labels = gmm.fit_predict(X)

    plt.figure(figsize=(8, 5))
    plt.scatter(ranks, norm_freqs, c=labels, cmap='viridis', s=10)
    plt.title("Rare Word Clustering (Bangla Zipf + GMM)")
    plt.xlabel("Log(Rank)")
    plt.ylabel("Normalized Frequency")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Step 3: Topic Modeling using TF-IDF
def topic_modeling(merged_path):
    with open(merged_path, 'r', encoding='utf-8') as f:
        docs = [line.strip() for line in f if line.strip()]
    vectorizer = TfidfVectorizer(max_features=2000, token_pattern=r"(?u)\b\w+\b")  # allow Bangla
    X = vectorizer.fit_transform(docs).toarray()

    gmm = GaussianMixture(n_components=5, random_state=42)
    labels = gmm.fit_predict(X)

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(X)

    plt.figure(figsize=(8, 5))
    plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap='Spectral', s=10)
    plt.title("Bangla Topic Clustering (TF-IDF + GMM)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Run all
if __name__ == "__main__":
    literary_file = "bangla_vacaspati_singlefile.txt"
    newspaper_file = "bn.tok.txt"
    merged_file = "merged_corpus.txt"

    merge_corpora(literary_file, newspaper_file, merged_file)
    rare_word_modeling(merged_file)
    topic_modeling(merged_file)

