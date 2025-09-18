import numpy as np
import pandas as pd
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from collections import Counter

def load_corpus(file_path):
    """Load corpus from a text file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text

def preprocess_text(text):
    """Basic preprocessing: lowercase, remove punctuation, split into words."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    return words

def create_distribution(corpus, sampling_type="uniform"):
    """
    Create word probability distribution from corpus.
    
    Parameters:
    -----------
    corpus : list
        List of words from the corpus
    sampling_type : str
        "uniform" - Sample words uniformly from corpus
        "gaussian" - Sample words with higher probability in the middle of corpus
        
    Returns:
    --------
    dict : Word probability distribution
    """
    if sampling_type == "uniform":
        # Uniform distribution - all words have equal probability of being sampled
        word_counts = Counter(corpus)
        total_words = len(corpus)
        distribution = {word: count/total_words for word, count in word_counts.items()}
    
    elif sampling_type == "gaussian":
        # Gaussian distribution - words in the middle of the corpus have higher probability
        total_words = len(corpus)
        # Create Gaussian weights centered in the middle of the corpus
        x = np.arange(total_words)
        mean = total_words / 2
        std_dev = total_words / 6  # Adjustable parameter 
        weights = np.exp(-0.5 * ((x - mean) / std_dev) ** 2)
        weights = weights / weights.sum()  # Normalize weights
        
        # Apply weights to word counts
        weighted_counts = Counter()
        for i, word in enumerate(corpus):
            weighted_counts[word] += weights[i]
        
        # Normalize to get distribution
        total_weight = sum(weighted_counts.values())
        distribution = {word: count/total_weight for word, count in weighted_counts.items()}
    
    else:
        raise ValueError("Sampling type must be 'uniform' or 'gaussian'")
    
    return distribution

def calculate_jsd(dist1, dist2):
    """Calculate Jensen-Shannon Divergence between two distributions."""
    # Get the union of all words from both distributions
    all_words = sorted(set(dist1.keys()) | set(dist2.keys()))
    
    # Create probability vectors
    p = np.array([dist1.get(word, 0) for word in all_words])
    q = np.array([dist2.get(word, 0) for word in all_words])
    
    # Normalize if needed
    if np.sum(p) != 1.0:
        p = p / np.sum(p)
    if np.sum(q) != 1.0:
        q = q / np.sum(q)
    
    # Calculate JSD
    jsd = jensenshannon(p, q, base=2)
    return jsd

def compare_distributions(newspaper_path, literature_path):
    """Compare different distribution combinations and calculate JSD."""
    # Load corpora
    newspaper_text = load_corpus(newspaper_path)
    literature_text = load_corpus(literature_path)
    
    # Preprocess
    newspaper_words = preprocess_text(newspaper_text)
    literature_words = preprocess_text(literature_text)
    
    # Create distributions
    newspaper_uniform = create_distribution(newspaper_words, "uniform")
    newspaper_gaussian = create_distribution(newspaper_words, "gaussian")
    literature_uniform = create_distribution(literature_words, "uniform")
    literature_gaussian = create_distribution(literature_words, "gaussian")
    
    # Calculate JSD for all combinations
    results = {
        "uniform_newspaper vs gaussian_newspaper": calculate_jsd(newspaper_uniform, newspaper_gaussian),
        "uniform_literature vs gaussian_literature": calculate_jsd(literature_uniform, literature_gaussian),
        "uniform_newspaper vs uniform_literature": calculate_jsd(newspaper_uniform, literature_uniform),
        "gaussian_newspaper vs gaussian_literature": calculate_jsd(newspaper_gaussian, literature_gaussian),
        "uniform_newspaper vs gaussian_literature": calculate_jsd(newspaper_uniform, literature_gaussian),
        "gaussian_newspaper vs uniform_literature": calculate_jsd(newspaper_gaussian, literature_uniform)
    }
    
    return results

def visualize_results(results):
    """Visualize JSD results."""
    df = pd.DataFrame(list(results.items()), columns=['Comparison', 'JSD'])
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Comparison', y='JSD', data=df)
    plt.xticks(rotation=45, ha='right')
    plt.title('Jensen-Shannon Divergence Between Different Text Distributions')
    plt.tight_layout()
    plt.savefig('jsd_results.png')
    plt.show()

# Main execution
if __name__ == "__main__":
    # Replace with your actual corpus file paths
    newspaper_corpus_path = "bn.tok.txt"
    literature_corpus_path = "bn_dedup.txt"
    
    # Calculate JSD differences
    jsd_results = compare_distributions(newspaper_corpus_path, literature_corpus_path)
    
    # Display results
    print("Jensen-Shannon Divergence Results:")
    for comparison, jsd in jsd_results.items():
        print(f"{comparison}: {jsd:.6f}")
    
    # Visualize
    visualize_results(jsd_results)
