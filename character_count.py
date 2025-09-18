import os
def avg_character_length(corpus):
    """Compute the average number of characters per word."""
    with open(corpus, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Tokenization using whitespace
    words = text.split()
    
    # Compute total characters and average length
    total_chars = sum(len(word) for word in words)
    avg_length = total_chars / len(words) if words else 0
    
    #print(f'Total words: {len(words)}')
    #print(f'Total characters: {total_chars}')
    #print(f'Average character length: {avg_length:.2f}')
    
    return avg_length

vacaspati='combined_newspapers copy.txt'
newspaper='bn.tok.txt'
merged='bangla_entire_corpus.txt'

print("Literary:", avg_character_length(vacaspati))
# print("Newspaper:", avg_character_length(newspaper))
# print("Merged:", avg_character_length(merged))


