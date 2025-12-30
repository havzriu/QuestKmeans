# Quest-K: Enhancing Sparse Attention with Clustering

This repository contains the experimental code for the course project: **"Research on Query-Aware Sparsity Algorithms"**.

## Introduction
Standard **Quest** algorithms use Min-Max approximations to represent Key pages, which suffers from **signal dilution** in high-noise environments. 
We propose **Quest-K**, a variant that utilizes **K-Means clustering** to capture the geometric distribution of tokens within a page, significantly improving retrieval accuracy for critical information ("Needle in a Haystack").

## Experiment: Needle In A Haystack
We conducted a white-box attention score analysis using the `TinyLlama-1.1B` model.
- **Task:** Passkey Retrieval (Needle hidden in 1000+ tokens of noise).
- **Metric:** Attention Rank of the target page (Lower is better).

## Results
As shown below, Quest-K successfully identifies the target page (Rank #4), whereas the original Quest fails due to max-pooling noise.

![Result Chart](result_chart.png)

## 🛠️ Usage
```bash
pip install torch transformers scikit-learn matplotlib
python quest_needle_test.py
```