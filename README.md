# Movie Review Sentiment Analysis with Bag-of-Words & Naive Bayes

Classifying **2,000 movie reviews** as positive or negative with a classic NLP pipeline: text cleaning, **Bag-of-Words** vectorization and a **Multinomial Naive Bayes** classifier.

**Result:** 82% accuracy with single words, and **84% with bigrams** (5-fold cross-validation).

## Approach
1. **Text cleaning:** a `preprocessing` function that strips whitespace, lowercases, and removes digits and punctuation. It then tokenizes the text and lemmatizes each word with NLTK's `WordNetLemmatizer`.
2. **Stop words are kept on purpose:** words like *"not"* carry sentiment. Removing them would turn *"do not like"* into *"like"*.
3. **Label encoding:** `neg` / `pos` → 0 / 1 with `LabelEncoder`.
4. **Bag-of-Words model:** `CountVectorizer` (unigrams) + `MultinomialNB`, evaluated with `cross_validate`.
5. **N-gram model:** the same pipeline with **bigrams** (`ngram_range=(2, 2)`), which capture word order and negation.

## Results (5-fold CV accuracy)

| Model | Accuracy |
|---|---|
| Unigrams + Multinomial NB | 0.82 |
| **Bigrams + Multinomial NB** | **0.84** |

## Tech
Python · NLTK (tokenization, WordNet lemmatizer) · scikit-learn (CountVectorizer, MultinomialNB, cross_validate) · pandas

## Files
- `02-Movie-reviews.ipynb` – full pipeline

Built during the Workintech Data Science & Machine Learning program.
