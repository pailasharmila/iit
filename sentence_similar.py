import re
import csv
import random
import time
import argparse
from collections import defaultdict
from tqdm import tqdm  # Import tqdm

def preprocess_text(text):
    """
    Preprocess text by adding spaces before punctuation and splitting into sentences.
    """
    # Add space before punctuation
    text = re.sub(r'([.!?,;:])', r'\1 ', text)
    
    # Split into sentences
    sentences = re.split(r'[.!?]+\s+', text)
    
    # Remove empty sentences and strip whitespace
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return sentences

def get_sentence_pattern(sentence):
    """
    Convert a sentence to a pattern of words for comparison.
    Returns a tuple of (words, length)
    """
    # Split by whitespace and filter out empty tokens
    words = [token for token in sentence.split() if token]
    return words, len(words)

def word_edit_distance(words1, words2):
    """
    Calculate how many words differ between two sentences of the same length.
    Words must be in the same positions.
    """
    if len(words1) != len(words2):
        return float('inf')  # Different lengths can't be compared
    
    # Count differing words in the same positions
    diff_count = sum(w1 != w2 for w1, w2 in zip(words1, words2))
    return diff_count

def find_similar_sentences(sentences, max_word_diff=3):
    """
    Find pairs of sentences with word difference <= max_word_diff.
    Only consider sentences of the same length with directly substituted words.
    """
    # Group sentences by length for efficient comparison
    sentences_by_length = defaultdict(list)
    for i, sentence in enumerate(sentences):
        words, length = get_sentence_pattern(sentence)
        sentences_by_length[length].append((i, words, sentence))
    
    similar_pairs = []
    
    # Compare sentences only within the same length groups
    for length, sentence_group in sentences_by_length.items():
        # Skip if only one sentence with this length
        if len(sentence_group) < 2:
            continue
            
        # ⭐ ADD TQDM HERE: This is the most computationally intensive part.
        # It will create a new progress bar for each group of sentences with the same length.
        # `leave=False` makes the bar disappear after it's done to keep the output clean.
        for i in tqdm(range(len(sentence_group) - 1), 
                      desc=f"Comparing {len(sentence_group)} sentences of length {length}", 
                      leave=False):
            idx1, words1, sentence1 = sentence_group[i]
            
            for j in range(i + 1, len(sentence_group)):
                idx2, words2, sentence2 = sentence_group[j]
                
                word_diff = word_edit_distance(words1, words2)
                
                if word_diff <= max_word_diff and word_diff > 0:  # Ensure sentences are different
                    similar_pairs.append({
                        'sentence1': sentence1,
                        'sentence2': sentence2,
                        'sentence1_idx': idx1,
                        'sentence2_idx': idx2,
                        'word_count': length,
                        'word_difference': word_diff
                    })
    
    return similar_pairs

def save_to_csv(similar_pairs, filename='similar_sentences.csv'):
    """
    Save the similar sentence pairs to a CSV file.
    """
    if not similar_pairs:
        print("No similar sentence pairs found to save.")
        return
    
    with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['sentence1', 'sentence2', 'word_count', 'word_difference']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for pair in similar_pairs:
            writer.writerow({
                'sentence1': pair['sentence1'],
                'sentence2': pair['sentence2'],
                'word_count': pair['word_count'],
                'word_difference': pair['word_difference']
            })
    
    print(f"Saved {len(similar_pairs)} similar sentence pairs to {filename}")

def process_corpus_in_fractions(corpus_file, max_word_diff=3, fractions=[0.1, 0.2, 0.5], 
                             sentence_counts=[100000, 200000, 500000, 1000000]):
    """
    Process the corpus in different fractions and sentence counts.
    """
    print(f"Reading corpus from {corpus_file}...")
    with open(corpus_file, 'r', encoding='utf-8') as f:
        text = f.read()
    
    sentences = preprocess_text(text)
    total_sentences = len(sentences)
    print(f"Total sentences in corpus: {total_sentences}")
    
    results = {}
    
    # Process based on fractions of the corpus
    for fraction in fractions:
        n_sentences = int(total_sentences * fraction)
        if n_sentences == 0:
            continue
            
        sample = random.sample(sentences, min(n_sentences, total_sentences))
        print(f"\nProcessing {fraction:.1f} fraction of corpus ({len(sample)} sentences)...")
        
        start_time = time.time()
        similar_pairs = find_similar_sentences(sample, max_word_diff)
        elapsed_time = time.time() - start_time
        
        output_file = f"similar_sentences_frac_{fraction:.1f}.csv"
        save_to_csv(similar_pairs, output_file)
        
        results[f"fraction_{fraction:.1f}"] = {
            "similar_pairs": len(similar_pairs),
            "total_sentences": len(sample),
            "time_seconds": elapsed_time
        }
        print(f"Found {len(similar_pairs)} similar pairs in {elapsed_time:.2f} seconds")
    
    # Process based on specified sentence counts
    for count in sentence_counts:
        if count > total_sentences:
            print(f"\nSkipping {count} sentences (exceeds corpus size)")
            continue
            
        sample = random.sample(sentences, count)
        print(f"\nProcessing {count} sentences...")
        
        start_time = time.time()
        similar_pairs = find_similar_sentences(sample, max_word_diff)
        elapsed_time = time.time() - start_time
        
        output_file = f"similar_sentences_count_{count}.csv"
        save_to_csv(similar_pairs, output_file)
        
        results[f"count_{count}"] = {
            "similar_pairs": len(similar_pairs),
            "total_sentences": count,
            "time_seconds": elapsed_time
        }
        print(f"Found {len(similar_pairs)} similar pairs in {elapsed_time:.2f} seconds")
    
    # Print summary
    print("\n===== SUMMARY =====")
    print(f"Max word difference: {max_word_diff}")
    for key, data in results.items():
        print(f"\n{key}:")
        print(f"  Sentences processed: {data['total_sentences']}")
        print(f"  Similar pairs found: {data['similar_pairs']}")
        print(f"  Processing time: {data['time_seconds']:.2f} seconds")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Find similar sentences in a corpus')
    parser.add_argument('corpus_file', help='Path to the text corpus file')
    parser.add_argument('--max-diff', type=int, default=3, help='Maximum word difference (default: 3)')
    parser.add_argument('--fractions', type=float, nargs='+', default=[0.1, 0.2, 0.5], 
                        help='Fractions of corpus to process (default: 0.1 0.2 0.5)')
    parser.add_argument('--sentence-counts', type=int, nargs='+', 
                        default=[100000, 200000, 500000, 1000000], 
                        help='Specific sentence counts to process')
    
    args = parser.parse_args()
    
    process_corpus_in_fractions(
        args.corpus_file, 
        max_word_diff=args.max_diff,
        fractions=args.fractions,
        sentence_counts=args.sentence_counts
    )