import sys
import re
import collections
import numpy as np
from typing import Dict, List, Set, Tuple
import unicodedata

class BanglaRareWordModeler:
    def __init__(self, min_count: int = 5, unk_token: str = "<UNK>"):
        """
        Initialize the rare word modeler for Bangla text
        
        Args:
            min_count: Minimum frequency for a word to not be considered rare
            unk_token: Token to use for unknown/rare words
        """
        self.min_count = min_count
        self.unk_token = unk_token
        self.word_counts = collections.Counter()
        self.vocab = set()
        self.rare_words = set()
        
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text based on whitespace with special handling for punctuation
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        # Define Bangla punctuation and other punctuation
        punctuation = "।,;.!?\"'()[]{}:—-"
        
        # Add space before punctuation
        for punct in punctuation:
            text = text.replace(punct, f" {punct}")
            
        # Split by whitespace
        tokens = text.split()
        
        # Filter out empty tokens
        tokens = [token for token in tokens if token.strip()]
        
        return tokens
        
    def build_vocab(self, corpus_file: str, encoding: str = 'utf-8'):
        """
        Build vocabulary from corpus file
        
        Args:
            corpus_file: Path to corpus file
            encoding: File encoding (default: utf-8)
        """
        try:
            with open(corpus_file, 'r', encoding=encoding) as f:
                for line in f:
                    # Clean and normalize the text
                    line = unicodedata.normalize('NFC', line.strip())
                    if not line:
                        continue
                    
                    # Tokenize the line
                    tokens = self.tokenize(line)
                    
                    # Update word counts
                    self.word_counts.update(tokens)
            
            # Build vocabulary including only words that appear at least min_count times
            self.vocab = {word for word, count in self.word_counts.items() if count >= self.min_count}
            
            # Identify rare words
            self.rare_words = {word for word, count in self.word_counts.items() if count < self.min_count}
            
            print(f"Vocabulary size: {len(self.vocab)}")
            print(f"Number of rare words: {len(self.rare_words)}")
            
        except Exception as e:
            print(f"Error building vocabulary: {e}", file=sys.stderr)
            raise
    
    def replace_rare_words(self, text: str) -> str:
        """
        Replace rare words in text with UNK token
        
        Args:
            text: Input text
            
        Returns:
            Text with rare words replaced
        """
        tokens = self.tokenize(text)
        replaced_tokens = [token if token in self.vocab else self.unk_token for token in tokens]
        return ' '.join(replaced_tokens)
    
    def get_word_frequency(self, word: str) -> int:
        """
        Get frequency of a word in the corpus
        
        Args:
            word: Word to check
            
        Returns:
            Frequency count of the word
        """
        return self.word_counts.get(word, 0)
    
    def save_vocab(self, output_file: str, encoding: str = 'utf-8'):
        """
        Save vocabulary to file with frequencies
        
        Args:
            output_file: Path to output file
            encoding: File encoding (default: utf-8)
        """
        try:
            with open(output_file, 'w', encoding=encoding) as f:
                for word, count in self.word_counts.most_common():
                    f.write(f"{word}\t{count}\n")
            print(f"Vocabulary saved to {output_file}")
        except Exception as e:
            print(f"Error saving vocabulary: {e}", file=sys.stderr)
            raise
    
    def load_vocab(self, vocab_file: str, encoding: str = 'utf-8'):
        """
        Load vocabulary from file
        
        Args:
            vocab_file: Path to vocabulary file
            encoding: File encoding (default: utf-8)
        """
        try:
            self.word_counts.clear()
            with open(vocab_file, 'r', encoding=encoding) as f:
                for line in f:
                    if not line.strip():
                        continue
                    parts = line.strip().split('\t')
                    if len(parts) == 2:
                        word, count = parts
                        self.word_counts[word] = int(count)
            
            # Rebuild vocabulary
            self.vocab = {word for word, count in self.word_counts.items() if count >= self.min_count}
            self.rare_words = {word for word, count in self.word_counts.items() if count < self.min_count}
            
            print(f"Loaded vocabulary of size {len(self.vocab)}")
            print(f"Number of rare words: {len(self.rare_words)}")
            
        except Exception as e:
            print(f"Error loading vocabulary: {e}", file=sys.stderr)
            raise
    
    def get_rare_word_stats(self):
        """
        Get statistics about rare words in the corpus
        
        Returns:
            Dictionary with various statistics
        """
        total_words = sum(self.word_counts.values())
        rare_word_occurrences = sum(self.word_counts[word] for word in self.rare_words)
        
        stats = {
            "total_unique_words": len(self.word_counts),
            "total_word_occurrences": total_words,
            "common_unique_words": len(self.vocab),
            "rare_unique_words": len(self.rare_words),
            "rare_word_occurrences": rare_word_occurrences,
            "rare_word_percentage": (rare_word_occurrences / total_words * 100) if total_words > 0 else 0,
            "percentage_of_vocabulary_rare": (len(self.rare_words) / len(self.word_counts) * 100) if len(self.word_counts) > 0 else 0
        }
        
        return stats

# Example usage with a.txt as input
def main():
    # Create model
    model = BanglaRareWordModeler(min_count=3)
    
    # Use a.txt as corpus file
    input_file = "bangla_vacaspati_singlefile.txt"
    
    try:
        # Build vocabulary from the file
        print(f"Building vocabulary from {input_file}...")
        model.build_vocab(input_file)
        
        # Get and display statistics
        stats = model.get_rare_word_stats()
        print("\nRare Word Statistics:")
        for key, value in stats.items():
            if "percentage" in key:
                print(f"{key}: {value:.2f}%")
            else:
                print(f"{key}: {value}")
        
        # Display some example rare words (up to 10)
        print("\nExample rare words:")
        rare_examples = list(model.rare_words)[:min(10, len(model.rare_words))]
        for word in rare_examples:
            count = model.get_word_frequency(word)
            print(f"'{word}' occurs {count} time(s)")
        
        # Save the vocabulary to a file
        model.save_vocab("bangla_vocabulary.txt")
        
        # Process a sample text with rare word replacement
        sample_text = "আমি বাংলায় কথা বলি।"
        print(f"\nSample text: {sample_text}")
        replaced_text = model.replace_rare_words(sample_text)
        print(f"After replacing rare words: {replaced_text}")
        
    except FileNotFoundError:
        print(f"Error: The file '{input_file}' was not found. Please ensure the file exists.")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
