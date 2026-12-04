# Mental Health Text Classification (NLP)

Classifying short free-text statements into seven mental-health categories with a classical NLP pipeline: TF-IDF over word and character n-grams, then a linear SVM.

The final model reaches **79.5% accuracy** and **0.747 macro-F1** on a held-out test set of 10,069 statements, against **74.3% / 0.693** for the earlier preprocessed-text baseline on the same split.

## Results

Test set: 10,069 statements (20% stratified hold-out, seed 42), scored once at the end.

| Model | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|
| **v2** — raw text, word 1-2 gram + char 2-5 gram TF-IDF, LinearSVC `C=0.3` | **0.7952** | **0.7474** | 0.7918 |
| v1 baseline — cleaned text (stop words removed, lemmatized), word TF-IDF, Logistic Regression `C=5` | 0.7426 | 0.6929 | — |

Per class, v2 on the test set:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Anxiety | 0.824 | 0.820 | 0.822 | 717 |
| Bipolar | 0.872 | 0.780 | 0.824 | 500 |
| Depression | 0.745 | 0.742 | 0.743 | 3,012 |
| Normal | 0.888 | 0.963 | 0.924 | 3,080 |
| Personality disorder | 0.774 | 0.539 | 0.636 | 178 |
| Stress | 0.663 | 0.502 | 0.571 | 458 |
| Suicidal | 0.717 | 0.707 | 0.712 | 2,124 |
| **Macro average** | 0.783 | 0.722 | 0.747 | 10,069 |

## Approach

1. **Data** — 50,345 statements after dropping missing values and removing duplicate texts, split 80/20, stratified by label, seed 42: 40,276 train / 10,069 test.
2. **Text representation** — two TF-IDF blocks unioned: word 1-2 grams (`min_df=2`, sublinear TF) and character `char_wb` 2-5 grams (`min_df=3`, up to 400k features). Punctuation tokens `!` and `?` are kept.
3. **Model** — `LinearSVC`. Candidates: `C` in {0.1, 0.3, 0.6} x `class_weight` in {none, balanced}.
4. **Model choice** — a 15% validation slice is carved out of the **training** set only (about 6,000 rows, stratified, seed 1). The best setting by validation accuracy is `C=0.3`, `class_weight=None` (validation accuracy 0.8045, macro-F1 0.7661). The model is then refit on the full training set.
5. **One test score** — the test set is used once, at the end, and the fitted pipeline is saved with joblib and checked to reproduce its own test predictions.

## Why v2 beats v1

v1 removed stop words and lemmatized the text before vectorizing. In short emotional statements that strips exactly the words that carry the signal ("not", "never", "can't"), and it throws away character-level cues that survive misspellings and slang. v2 keeps the raw text and lets character n-grams carry that information. Same data, same split, same test set.

The saved pipeline takes raw text at inference time, with no preprocessing step:

```python
loaded.predict(["i can't sleep and my heart keeps racing, i am so worried"])
# ['Anxiety']
```

## Data

Kaggle, *Sentiment Analysis for Mental Health* (Suchintika Sarkar), loaded in the notebook from a public Hugging Face mirror. Columns used: `statement` (text) and `status` (label), seven classes.

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk joblib
```

Open `nlp_mental_health_v2.ipynb` and run all cells. The notebook downloads the dataset itself; no local data file is needed.

## Files

- `nlp_mental_health_v2.ipynb` — the full pipeline: loading, deduplication, split, TF-IDF + LinearSVC, validation search, final test evaluation, confusion matrix, model export.

## Limits

- Educational project, **not a clinical tool**. Labels come from a public dataset of unverified origin, and the classes are broad.
- A single split gives one estimate of performance; cross-validation would show how stable it is.
- No transformer baseline (e.g. a fine-tuned BERT) is included. That is the obvious next step, and it would likely beat TF-IDF + linear SVM at this data size.
- The weakest classes are Stress (F1 0.571) and Personality disorder (F1 0.636), both small and overlapping with Depression and Anxiety in the source labels.

## About

Abdulrahman Sayed Khalaf — final-year Computer Science & AI student, Minia National University.
