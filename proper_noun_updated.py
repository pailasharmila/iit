import nltk
import re
from nltk.tokenize import word_tokenize
from nltk.tag import DefaultTagger, UnigramTagger, BigramTagger
from nltk.corpus import indian

# Download necessary NLTK resources
nltk.download('indian')
nltk.download('punkt')

# Function to preprocess text
def preprocess_text(text):
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = re.sub(r'[^\u0980-\u09FF\s]', '', text)  # Keep only Bengali characters
    return text

# Function to load the entire corpus from a text file
def load_corpus(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return preprocess_text(file.read())

# Load Bengali POS tagger
train_data = indian.tagged_sents("bangla.pos")
default_tagger = DefaultTagger('NN')  # Default noun tagger
unigram_tagger = UnigramTagger(train_data, backoff=default_tagger)
bigram_tagger = BigramTagger(train_data, backoff=unigram_tagger)

# Function to count proper nouns in a corpus using NLTK POS tagging
def count_proper_nouns(text):
    words = word_tokenize(text)  # Tokenize words
    tagged_words = bigram_tagger.tag(words)  # POS tagging
    proper_noun_count = sum(1 for word, pos in tagged_words if pos == 'NNP')  # Count proper nouns
    return proper_noun_count

# Provide the file path to your Bengali corpus
corpus_path = "bn.tok.txt"  # Change this to the actual file path
corpus_text = load_corpus(corpus_path)

# Count proper nouns in the corpus
proper_noun_count = count_proper_nouns(corpus_text)

# Print the result
print(f"\nTotal Proper Noun Count in the Corpus: {proper_noun_count}")

