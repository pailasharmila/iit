import math
import random
from collections import Counter
from tqdm import tqdm

# ---------- 1. Entropy + Redundancy function ----------
def entropy_and_redundancy(tokens, n, description=""): # 1. ADD A DESCRIPTION PARAMETER
    """
    Compute n-gram entropy and redundancy for a list of tokens.
    """
    if n == 1:
        ngrams = tokens
    else:
        ngrams = list(zip(*[tokens[i:] for i in range(n)]))

    # 2. WRAP THE NGRAMS LIST WITH TQDM BEFORE COUNTING
    # The 'leave=False' argument makes the inner progress bar disappear after completion.
    freq = Counter(tqdm(ngrams, desc=description, leave=False))
    
    total = sum(freq.values())
    # entropy
    H = -sum((c / total) * math.log2(c / total) for c in freq.values())
    # maximum entropy
    H_max = math.log2(len(freq)) if len(freq) > 1 else 0.0
    # redundancy
    R = (1 - H / H_max) if H_max > 0 else 0.0
    return H, R

# ---------- 2. Load tokens by whitespace ----------
def load_tokens(path):
    """
    Load tokens from a file, splitting by whitespace.
    """
    toks = []
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            toks.extend(line.strip().split())
    return toks

# ---------- 3. Main experiment ----------
if __name__ == "__main__":
    random.seed(42)

    base_path  = "combined_newspapers copy.txt"
    other_path = "combined_newspapers copy.txt"

    print("Loading tokens...")
    base_tokens  = load_tokens(base_path)
    other_tokens = load_tokens(other_path)
    N_other = len(other_tokens)
    print("Token loading complete.")

    fractions = [i/10 for i in range(1, 11)]

    print("\nFraction\tN_total\tngram\tEntropy\tRedundancy")
    for frac in tqdm(fractions, desc="Processing Fractions"):
        sample_size = int(N_other * frac)
        sample = random.sample(other_tokens, sample_size)
        combined = base_tokens + sample
        N_total = len(combined)
        for n in (1, 2, 3):
            # 3. CREATE A DYNAMIC DESCRIPTION FOR THE INNER BAR
            desc = f"  Calculating {n}-grams"
            H, R = entropy_and_redundancy(combined, n, description=desc)
            print(f"{frac:.1f}\t{N_total}\t{n}-gram\t{H:.4f}\t{R:.4f}")