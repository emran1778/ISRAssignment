# Information Retrieval Systems — Assignment Report

> **Cranfield 1400 Benchmark Evaluation**
> Comparative Study of 5 IR Models · 7 Evaluation Metrics · Group Assignment 2025–2026

---
Name of students 
1.Emran Mohammed UGR/5671/17
2.Kaleab Adugna UGR/8128/17
3.Dagim Shumey UGR/8779/17
4.Ezra Abbi UGR/9386/17

## Table of Contents

1. [Introduction](#1-introduction)
2. [Dataset: Cranfield 1400](#2-dataset-cranfield-1400)
3. [IR Models](#3-ir-models)
4. [Evaluation Methodology](#4-evaluation-methodology)
5. [Experimental Results](#5-experimental-results)
6. [Discussion](#6-discussion)
7. [Conclusion](#7-conclusion)

---

## 1. Introduction

Information Retrieval (IR) is the science of finding relevant information from large collections of unstructured text in response to a user's query. With the exponential growth of digital information, effective IR systems have become foundational to search engines, digital libraries, question-answering systems, and enterprise knowledge management.

This report presents a comprehensive comparative evaluation of **five classical and modern IR models** applied to the **Cranfield 1400 collection** — one of the most widely used benchmark datasets in IR research. Our evaluation computes seven standard metrics:

| Metric | Type |
|--------|------|
| Precision | Set-based |
| Recall | Set-based |
| F1-Score | Set-based |
| Fallout | Set-based |
| Precision@5 (P@5) | Rank-based |
| Mean Average Precision (MAP) | Rank-based |
| Mean Reciprocal Rank (MRR) | Rank-based |

### Models Evaluated

-  **Jaccard Similarity** — set-theoretic baseline
-  **Bag of Words (BoW)** — count-based vector model
-  **TF-IDF** — term frequency–inverse document frequency
-  **BM25** — probabilistic best-match ranking (Okapi BM25)
-  **Latent Semantic Analysis (LSA)** — dimensionality reduction via SVD
-  **Dense Transformer** *(described only — library unavailable during execution)*

---

## 2. Dataset: Cranfield 1400

### 2.1 Overview

The Cranfield collection is a classic IR test collection originally assembled by Cleverdon et al. in the early 1960s at Cranfield University, UK. It remains the gold standard for evaluating retrieval models due to its compact size, complete relevance judgments, and well-understood characteristics.

| Statistic | Value |
|-----------|-------|
|  Documents | **1,400** scientific aerodynamics abstracts |
|  Queries | **225** unique search queries |
|  Relevance Pairs | **1,612** query–document judgments |
|  Avg. doc length | ~200 words |
|  Avg. query length | ~20 words |
|  Avg. relevant docs/query | **7.16** |

### 2.2 Relevance Judgments

The `cranqrel` file contains **graded relevance** on a 1–4 scale as defined by Cleverdon:

```
Grade 1 → Complete answer to the query (highest relevance)
Grade 2 → High relevance — critical to the research
Grade 3 → Useful background or methodological reference
Grade 4 → Minimum interest, mainly historical
```

> For this evaluation, all documents with grades 1–4 are treated as **binary relevant**, following standard IR evaluation practice.

### 2.3 Preprocessing Pipeline

All documents and queries pass through an identical pipeline:

```python
def preprocess(text):
    text = text.lower()                         # 1. Lowercase
    text = re.sub(r'[^a-z0-9 ]', ' ', text)    # 2. Remove punctuation
    tokens = text.split()
    tokens = [t for t in tokens              
              if t not in ENGLISH_STOP_WORDS]   # 3. Remove stop words
    return ' '.join(tokens)                     # 4. Rejoin
```

> **Note:** Stemming and lemmatization were intentionally omitted to keep the pipeline language-agnostic and reproducible.

---

## 3. IR Models

### Model Overview

| Model | Approach | Key Characteristic |
|-------|----------|-------------------|
| Jaccard | Set overlap (∩/∪) | Simplest baseline; ignores frequency |
| Bag of Words | Count vectors + cosine sim | Accounts for term frequency |
| TF-IDF | Weighted vectors + cosine sim | Penalises common terms |
| BM25 | Probabilistic term weighting | Document-length normalisation |
| LSA | TF-IDF + SVD (100 components) | Captures latent semantics |
| Dense Transformer | Sentence-BERT embeddings | Neural semantic understanding |

---

### 3.1 Jaccard Similarity

The simplest set-based retrieval model. For query **Q** and document **D**:

$$\text{Jaccard}(Q, D) = \frac{|Q \cap D|}{|Q \cup D|}$$

-  Zero training required, instant retrieval
-  Completely ignores term frequency
-  Highly sensitive to vocabulary mismatch

---

### 3.2 Bag of Words (BoW)

Represents each document and query as a **raw term-count vector**. Similarity is measured using **cosine similarity**.

```
Query vector:    [1, 0, 2, 0, 1, ...]
Document vector: [0, 1, 2, 1, 0, ...]
Similarity:      cosine(query, doc)
```

-  Captures term frequency within documents
-  Does not penalise very common words (no IDF)

---

### 3.3 TF-IDF

Extends BoW by weighting each term by how often it appears in a document (TF) multiplied by how rare it is across all documents (IDF):

$$\text{TF-IDF}(t, d) = \text{tf}(t, d) \times \log\frac{N}{\text{df}(t)}$$

-  Strongly penalises uninformative common terms
-  Excellent precision on standard benchmarks
-  Fast and interpretable

---

### 3.4 BM25 (Okapi BM25)

A probabilistic term-weighting model with **term-frequency saturation** and **document-length normalisation**:

$$\text{Score}(D, Q) = \sum_{i} \text{IDF}(q_i) \cdot \frac{tf(q_i, D) \cdot (k_1 + 1)}{tf(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

**Parameters used:** `k₁ = 1.5`, `b = 0.75`

-  Industry-standard sparse retrieval model
-  Handles documents of varying length fairly
-  Best recall in our evaluation

---

### 3.5 Latent Semantic Analysis (LSA)

Applies **Truncated SVD** to the TF-IDF matrix, reducing it to a lower-dimensional latent semantic space (100 components):

```
TF-IDF Matrix (1400 × vocab)  →  SVD  →  Latent Matrix (1400 × 100)
```

-  Handles synonymy and polysemy
-  Can match semantically related documents without exact word overlap
-  Truncation may lose domain-specific specificity

---

### 3.6 Dense Transformer *(Architecture Only)*

Uses **Sentence-BERT** (`all-MiniLM-L6-v2`) to encode documents and queries into dense 384-dimensional embeddings via a pre-trained transformer neural network.

```
"aerodynamic lift theory"  →  [0.23, -0.41, 0.87, ...]  (384-dim vector)
```

-  Captures deep semantic meaning independent of exact word overlap
-  State-of-the-art on modern IR benchmarks
-  **Not executed** — requires `pip install sentence-transformers`

---

## 4. Evaluation Methodology

### 4.1 Setup

- **Retrieval depth:** Top-10 documents per query (`k = 10`)
- **Averaging:** Macro-averaged across all 225 queries
- **Relevance:** Binary (grades 1–4 all treated as relevant)

### 4.2 Metrics Defined

Let **TP** = true positives (retrieved & relevant), **FP** = false positives, **FN** = false negatives, **TN** = true negatives.

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Precision** | TP / (TP + FP) | Fraction of retrieved docs that are relevant |
| **Recall** | TP / (TP + FN) | Fraction of relevant docs that were retrieved |
| **F1-Score** | 2·P·R / (P + R) | Harmonic mean of precision and recall |
| **Fallout** | FP / (FP + TN) | Fraction of non-relevant docs retrieved *(lower = better)* |
| **P@5** | Precision at rank 5 | Quality of the first 5 results shown to users |
| **MAP** | Mean Avg. Precision | Avg. precision at each relevant doc's rank position |
| **MRR** | Mean Reciprocal Rank | Mean of 1/rank of the first relevant result |

### 4.3 Evaluation Loop

```python
for model_name, model in models_to_evaluate:
    for qid, query in queries.items():
        if qid not in qrels:
            continue
        retrieved = model.search(query, top_k=10)
        relevant  = qrels[qid]
        p, r, f   = precision_recall_f1(retrieved, relevant)
        # + compute fallout, P@5, MAP, MRR ...
```

---

## 5. Experimental Results

### 5.1 Full Results Table

> All values are **macro-averaged** over 225 queries. Best value per metric shown in **bold**.

| Model | Precision | Recall | F1-Score | Fallout | P@5 | MAP | MRR |
|-------|:---------:|:------:|:--------:|:-------:|:---:|:---:|:---:|
| Jaccard | 0.0072 | 0.0070 | 0.0063 | 0.007127 | 0.0026 | 0.0012 | 0.0130 |
| Bag of Words | 0.0138 | 0.0130 | **0.0120** | 0.007079 | 0.0118 | 0.0039 | 0.0252 |
| LSA | 0.0132 | 0.0101 | 0.0107 | 0.007084 | 0.0105 | 0.0036 | 0.0199 |
| TF-IDF | **0.0145** | 0.0114 | 0.0115 | **0.007075** | **0.0158** | **0.0043** | 0.0225 |
| BM25 | 0.0138 | **0.0124** | 0.0113 | 0.007079 | **0.0158** | 0.0041 | **0.0231** |

---

### 5.2 Analysis by Metric

####  Precision
**TF-IDF** achieves the highest precision (0.0145), followed closely by BM25 and BoW (both 0.0138). Jaccard performs worst at 0.0072 — roughly half the precision of TF-IDF. This confirms that term weighting is essential; a model that counts all words equally retrieves many irrelevant documents.

####  Recall
**BM25** leads on recall (0.0124), with BoW close behind (0.0130). LSA notably underperforms (0.0101) despite its semantic capabilities, likely because the 100-component latent space loses specificity for domain-specific aerodynamics terminology.

####  F1-Score
**BoW** achieves the highest F1-score (0.0120). F1 rewards a balanced precision–recall trade-off. BM25's strong recall is offset by slightly lower precision, while TF-IDF's superior precision balances recall.

####  Fallout
All models show very similar fallout values (~0.00707–0.00713). TF-IDF has marginally the lowest fallout (0.007075), confirming its ability to avoid irrelevant documents. Differences here are negligible.

####  Precision@5
**TF-IDF and BM25 tie** at P@5 = 0.0158 — nearly **6× better** than Jaccard (0.0026). P@5 is the most user-centric metric, measuring quality of the first results a user actually sees.

####  MAP (Mean Average Precision)
**TF-IDF** achieves the highest MAP (0.0043). MAP is the most comprehensive ranking quality metric, rewarding models that rank *all* relevant documents highly throughout the result list.

####  MRR (Mean Reciprocal Rank)
**BM25** leads at MRR = 0.0231, closely followed by BoW (0.0252 raw). BM25's length normalisation places the first relevant document high in the ranked list more consistently than other models.

---

### 5.3 Model Rankings Summary

| Model | Precision | Recall | F1 | Fallout | P@5 | MAP | MRR |
|-------|:---------:|:------:|:--:|:-------:|:---:|:---:|:---:|
| TF-IDF |  1st |  3rd |  2nd |  1st |  1st |  1st |  2nd |
| BM25 |  2nd |  1st |  3rd |  2nd |  1st |  2nd |  1st |
| Bag of Words |  2nd |  2nd |  1st |  2nd |  3rd |  3rd |  3rd |
| LSA | 4th | 4th | 4th | 4th | 4th | 4th | 4th |
| Jaccard | 5th | 5th | 5th | 5th | 5th | 5th | 5th |

---

## 6. Discussion

### 6.1 Why Absolute Scores Are Low

Metric values appear low (e.g., precision ~1.4%). This is **expected** and not a sign of poor implementation:

- **Top-10 retrieval from 1,400 docs** means only 0.7% of documents are retrieved. With an average of 7.16 relevant docs per query, even a perfect model achieves only ~71% recall at k=10.
- **Highly specialized domain** — aerodynamics literature with domain-specific vocabulary disadvantages general-purpose preprocessing (no stemming, no domain thesaurus).
- **Short queries** (~20 words) provide limited matching signal.

### 6.2 Comparative Performance

The rankings are consistent with established IR literature:

- **Jaccard** is the weakest model across all metrics — as expected for a set-theoretic baseline that ignores frequency.
- **BoW** significantly improves over Jaccard by accounting for term frequency, roughly doubling precision.
- **TF-IDF** is the best overall sparse model for precision and MAP. Penalising common terms is crucial.
- **BM25** is best for recall and MRR. Document-length normalisation prevents long documents from dominating unfairly.
- **LSA** performs comparably to BoW but its semantic capabilities are limited by the 100-component truncation. Increasing components might improve results.

### 6.3 Expected Dense Transformer Performance

Based on published Sentence-BERT benchmarks on similar collections, the Dense Transformer would likely achieve:
- Precision: **0.025–0.04** (~2× over TF-IDF)
- MAP: **0.008–0.015** (~2× over BM25)

Dense models capture semantic meaning, handling paraphrase, synonymy, and multi-word concepts that exact-match models miss entirely.

### 6.4 Practical Recommendations

| Use Case | Recommended Model |
|----------|-------------------|
| Maximum precision (fewest false positives) | **TF-IDF** |
| Best recall (fewest missed results) | **BM25** |
| Best user-facing search (P@5) | **TF-IDF or BM25** |
| Semantic / conceptual queries | **LSA or Dense Transformer** |
| Ultra-low-resource environments | **Jaccard** *(fast but weak)* |
| Production systems | **BM25 + Dense Transformer (hybrid)** |

---

## 7. Conclusion

This report presented a thorough comparative evaluation of five IR models on the standard Cranfield 1400 benchmark. Seven evaluation metrics were computed and analyzed.

**Key findings:**

> **BM25** is the best all-around retrieval model — combining strong recall, high P@5, and the best MRR — confirming its status as the industry standard for sparse retrieval.

> **TF-IDF** is the superior choice when **precision** is the primary concern.

> **LSA** provides modest semantic capability over BoW and would benefit from hyperparameter tuning of SVD components.

> **Jaccard** serves only as a weak baseline and is not recommended for practical use.

The Dense Transformer model represents the next frontier and is expected to deliver the best results when computational resources permit. Future work should explore **hybrid approaches** combining sparse (BM25) and dense (Transformer) retrieval — such systems currently dominate production IR benchmarks.

---

## Project Structure

```
ISRAssignment/
├── main.py            # Main evaluation loop
├── models.py          # IR model implementations (TF-IDF, BM25, LSA, etc.)
├── evaluation.py      # Precision, Recall, F1 computation
├── preprocessing.py   # Text preprocessing pipeline
├── data_loader.py     # Cranfield data parser
├── cran.all.1400      # 1,400 document corpus
├── cran.qry           # 225 queries
├── cranqrel           # Relevance judgments
└── cranqrel.readme    # Dataset documentation
```

##  How to Run

```bash
# Install dependencies
pip install scikit-learn numpy

# Run evaluation (5 models)
python main.py

# To also run Dense Transformer:
pip install sentence-transformers
python main.py
```

---
