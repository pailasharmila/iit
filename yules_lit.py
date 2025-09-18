from collections import Counter

def yules_k_from_file(file_path: str) -> float:
    """
    Compute Yule's K for a text corpus in Bangla (or any language) using whitespace tokenization.
    
    Args:
        file_path (str): Path to the text file containing the corpus.
    
    Returns:
        float: Yule's K measure.
    """
    # Read the entire corpus
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Tokenize on whitespace
    tokens = text.split()
    N = len(tokens)
    if N == 0:
        return 0.0
    
    # Count token frequencies
    freq_counts = Counter(tokens)
    
    # Build V_i: how many types occur exactly i times
    V = Counter(freq_counts.values())
    
    # Compute sum of i^2 * V_i
    sum_i2_Vi = sum(i * i * Vi for i, Vi in V.items())
    
    # Yule's K formula
    K = 1e4 * (sum_i2_Vi - N) / (N * N)
    return K

# Example usage:
corpus_path = 'bangla_vacaspati_singlefile.txt'
k_value = yules_k_from_file(corpus_path)
print(f"Yule's K for corpus '{corpus_path}': {k_value:.2f}")

