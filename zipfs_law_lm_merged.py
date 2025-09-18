import numpy as np
import pandas as pd
from collections import Counter
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

# Load the corpora
def load_corpus(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()
    return text

# File paths
#literary_path = '/data/home/bangla/all/bangla_vacaspati_singlefile.txt'
#news_path = '/data/home/bangla/all/bn.tok.txt'
merged_path = '/data/home/bangla/all/combined_corpus_25.txt'

#literary_text = load_corpus(literary_path)
#news_text = load_corpus(news_path)
merged_text = load_corpus(merged_path)

# Tokenize the text
def tokenize(text):
    return word_tokenize(text)

#literary_tokens = tokenize(literary_text)
#news_tokens = tokenize(news_text)
merged_tokens = tokenize(merged_text)
def compute_word_frequencies(tokens):
    return Counter(tokens)

#literary_freqs = compute_word_frequencies(literary_tokens)
#news_freqs = compute_word_frequencies(news_tokens)
merged_freqs = compute_word_frequencies(merged_tokens)
from nltk.util import ngrams
from collections import defaultdict
import math

# Build n-gram model
def build_ngram_model(tokens, n):
    ngram_model = defaultdict(lambda: defaultdict(lambda: 0))
    for ngram in ngrams(tokens, n):
        prefix = ngram[:-1]
        token = ngram[-1]
        ngram_model[prefix][token] += 1
    
    for prefix in ngram_model:
        total_count = float(sum(ngram_model[prefix].values()))
        for token in ngram_model[prefix]:
            ngram_model[prefix][token] /= total_count
    
    return ngram_model

# Calculate perplexity
def calculate_perplexity(ngram_model, tokens, n):
    ngrams_tokens = list(ngrams(tokens, n))
    perplexity = 0
    N = len(ngrams_tokens)
    
    for ngram in ngrams_tokens:
        prefix = ngram[:-1]
        token = ngram[-1]
        probability = ngram_model[prefix].get(token, 1e-6)
        perplexity += -math.log(probability)
    
    perplexity = math.exp(perplexity / N)
    return perplexity

# Build and evaluate models
n = 3
#literary_ngram_model = build_ngram_model(literary_tokens, n)
#news_ngram_model = build_ngram_model(news_tokens, n)
merged_ngram_model = build_ngram_model(merged_tokens, n)

#literary_perplexity = calculate_perplexity(literary_ngram_model, literary_tokens, n)
#news_perplexity = calculate_perplexity(news_ngram_model, news_tokens, n)
merged_perplexity = calculate_perplexity(merged_ngram_model, merged_tokens, n)

#print(f"Literary Perplexity: {literary_perplexity}")
#print(f"News Perplexity: {news_perplexity}")
print(f"Merged Perplexity_combined_corpus_20_newspaper: {merged_perplexity}")

