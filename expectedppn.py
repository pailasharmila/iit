import scipy.stats as stats
import matplotlib.pyplot as plt

# Given data
literary_proper_nouns = 2_914_864
literary_total_words = 102_900_420

newspaper_proper_nouns = 5_492_634
newspaper_total_words = 844_114_505

# Compute observed proper noun ratio in literary corpus
literary_proper_noun_ratio = literary_proper_nouns / literary_total_words

# Expected proper noun count for literary corpus at newspaper corpus size (extrapolation)
expected_literary_proper_nouns_at_news_size = literary_proper_noun_ratio * newspaper_total_words

# Perform a binomial test (One-sided)
p_value_binomial = stats.binom_test(
    x=literary_proper_nouns,  # Observed count of proper nouns in literary corpus
    n=literary_total_words,  # Total words in literary corpus
    p=newspaper_proper_nouns / newspaper_total_words,  # Expected probability from newspaper corpus
    alternative="less"  # Test if literary corpus has significantly fewer proper nouns
)

# Print binomial test results
print("\n🔹 Binomial Test for Proper Noun Count Difference:")
print(f"Observed Proper Noun Ratio (Literary): {literary_proper_noun_ratio:.4f}")
print(f"Expected Proper Noun Ratio (Newspaper): {newspaper_proper_nouns / newspaper_total_words:.4f}")
print(f"P-Value (Binomial Test): {p_value_binomial:.5f}")

if p_value_binomial < 0.05:
    print("✅ We reject the null hypothesis: Literary corpus has  notsignificantly fewer proper nouns than the newspaper corpus.")
else:
    print("❌ We fail to reject the null hypothesis: Nstrong evidence that literary corpus has fewer proper nouns.")

# Plot expected proper noun count at newspaper corpus size
plt.figure(figsize=(8, 6))
plt.bar(["Literary Corpus (Actual)", "Newspaper Corpus (Actual)", "Expected Literary (Scaled)"],
        [literary_proper_nouns, newspaper_proper_nouns, expected_literary_proper_nouns_at_news_size],
        color=["blue", "green", "red"])
plt.xlabel("Corpus Type")
plt.ylabel("Number of Unique Words")
plt.title("Unique Word count Comparison")

# Save plot
plot_path = "uniqueword_comparison.png"
plt.savefig(plot_path)
plt.close()

print(f"\nPlot saved at: {plot_path}")

