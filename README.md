# Fake News Detection using Word2Vec and Semantic Classification

## Overview

This project builds a **Semantic Classification model** to automatically detect whether a news article is **true or fake**. It uses **Word2Vec embeddings** to capture semantic meaning from text and trains supervised ML models — Logistic Regression, Decision Tree, and Random Forest — to classify news at scale.

---

## Business Problem

The spread of misinformation in the digital age poses a significant risk to public trust and informed decision-making. With millions of articles published daily, manually fact-checking every piece of content is impractical. This project addresses that gap by providing an automated, semantics-aware fake news detector.

---

## Dataset

| File | Description | Count |
|------|-------------|-------|
| `True.csv` | Verified true news articles | 21,417 |
| `Fake.csv` | Fake/misleading news articles | 23,502 |

Each file contains three columns: `title`, `text`, `date`.  
After preprocessing, both are merged into a single dataset of **~44,898 records**.

---

## Project Pipeline

```
1. Data Preparation
   ├── Label encoding  (True=1, Fake=0)
   ├── Merge DataFrames
   ├── Handle null values
   └── Combine title + text into news_text

2. Text Preprocessing
   ├── Lowercasing
   ├── Remove text in square brackets
   ├── Remove punctuation
   ├── Remove words containing numbers
   ├── POS tagging (spaCy)
   └── Lemmatization — keep only Nouns (NN / NNS)

3. Train / Validation Split
   └── 70% train | 30% validation  (stratified, random_state=42)

4. Exploratory Data Analysis (EDA)
   ├── Character length histograms (cleaned vs lemmatized)
   ├── Word Clouds — top 40 words (True & Fake separately)
   └── Top 10 Unigrams, Bigrams, Trigrams (True & Fake)

5. Feature Extraction
   └── Pre-trained Word2Vec (Google News 300-dim vectors)
       → Document vector = mean of all word vectors

6. Model Training & Evaluation
   ├── Logistic Regression
   ├── Decision Tree
   └── Random Forest
```

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data handling | `pandas`, `numpy` |
| NLP & Text | `nltk`, `spaCy` (`en_core_web_sm`), `re`, `string` |
| Word Embeddings | `gensim` — `word2vec-google-news-300` |
| ML Models | `scikit-learn` |
| Visualization | `matplotlib`, `seaborn`, `plotly`, `wordcloud` |

---

## Model Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** | **0.9327** | **0.9214** | **0.9390** | **0.9301** |
| Random Forest | 0.9293 | 0.9325 | 0.9181 | 0.9253 |
| Decision Tree | 0.8550 | 0.8584 | 0.8335 | 0.8458 |

**Best Model: Logistic Regression** — highest F1-score with the best balance of precision and recall.

---

## Key Findings

- **True news** used richer, entity-specific vocabulary (countries, officials, policies).
- **Fake news** relied on repetitive, vague, and sensational language.
- Word2Vec semantic embeddings significantly outperformed simple bag-of-words approaches.
- POS-filtered lemmatization reduced noise and improved embedding quality.
- F1-score was the primary evaluation metric to account for class imbalance.

---

## How to Run

1. **Install dependencies**
   ```bash
   pip install numpy==1.26.4 pandas==2.2.2 nltk==3.9.1 spacy==3.7.5
   pip install scipy==1.12 wordcloud==1.9.4 gensim
   python -m spacy download en_core_web_sm
   ```

2. **Place datasets** — put `True.csv` and `Fake.csv` in your working directory and update the file paths in the notebook.

3. **Run the notebook** — open `Fake_News_Detection_Deepa.ipynb` in Jupyter and execute cells in order.

4. **Saved cleaned data** — the notebook saves `clean_df.csv` after preprocessing to avoid rerunning the expensive spaCy lemmatization step.

---

## Project Structure

```
├── Fake_News_Detection_Deepa.ipynb   # Main notebook
├── True.csv                           # True news dataset
├── Fake.csv                           # Fake news dataset
├── clean_df.csv                       # Preprocessed output (auto-generated)
└── README.md                          # This file
```

---

## Author

Deepa — NLP / Machine Learning Assignment  
Semantic Classification with Word2Vec
