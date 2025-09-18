import nltk
from gensim import corpora, models
from gensim.models import CoherenceModel
import string

# Bangla stopwords (can be expanded)
bangla_stopwords = set([
    "এবং", "তবে", "কিন্তু", "যদি", "তাই", "এই", "ওই", "আমি", "তুমি", "সে", "তিনি", 
    "ছিল", "আছে", "হয়", "না", "কি", "কে", "তা", "তো", "হয়েছে", "যায়", "করা"
])

def preprocess_line(line):
    words = line.strip().split()
    return [word for word in words if word not in bangla_stopwords and len(word) > 1]

def lda_on_full_corpus(file_path, num_topics=10, passes=5):
    print("Reading and preprocessing corpus...")
    with open(file_path, 'r', encoding='utf-8') as f:
        texts = [preprocess_line(line) for line in f if line.strip()]
    
    print("Creating dictionary and corpus...")
    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.9)
    
    corpus = [dictionary.doc2bow(text) for text in texts]

    print(f"Training LDA model on {len(corpus)} documents and {len(dictionary)} tokens...")
    lda_model = models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=passes,
        random_state=42
    )

    print("\nTop words per topic:")
    for i, topic in lda_model.print_topics(num_words=10):
        print(f"Topic {i + 1}: {topic}")

    # Coherence score
    coherence_model = CoherenceModel(model=lda_model, texts=texts, dictionary=dictionary, coherence='c_v')
    coherence = coherence_model.get_coherence()
    print(f"\nLDA Coherence Score (c_v): {coherence:.4f}")

    return lda_model

# Run with your corpus
lda_on_full_corpus("bn.tok.txt", num_topics=10, passes=10)

