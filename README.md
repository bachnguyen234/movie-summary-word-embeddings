# Movie Summary Analysis with Word Embeddings

This project uses **pretrained Word2Vec embeddings** to represent movie plot summaries as numerical vectors and explore semantic relationships between movies.

Using the CMU Movie Summary Corpus, the analysis combines document-level word embeddings, unsupervised clustering, and cosine similarity to investigate whether movies with similar genres, release years, or other characteristics also exhibit similar textual representations.

## Analysis

The project includes:

- Loading and exploring a pretrained Word2Vec model using Gensim
- Validating word embeddings through analogy and similarity tasks
- Tokenizing and processing movie plot summaries
- Constructing document-level embeddings from individual word vectors
- Clustering movie summaries using K-Means
- Exploring relationships between clusters and movie genres
- Computing document-to-document cosine similarity
- Ranking movies by textual similarity
- Investigating factors associated with clustering and similarity patterns

## Methods

**Natural Language Processing**
- Word2Vec
- Word embeddings
- Tokenization
- Part-of-speech tagging
- Document embeddings

**Machine Learning**
- K-Means clustering
- Unsupervised learning

**Similarity Analysis**
- Cosine similarity
- Ranked nearest-neighbor analysis

## Dataset

The project uses a preprocessed subset of the **CMU Movie Summary Corpus**, containing movie plot summaries and associated metadata such as genre, release year, runtime, and box office information.

## Tools

- Python
- pandas
- NumPy
- scikit-learn
- Gensim
- spaCy
- Jupyter Notebook

## Repository Structure

```text
├── movie_summary_word_embeddings.ipynb                         # Analysis notebook
├── movieSummariesSampleTop10Genres.csv
├── plotSummarySampleTop10Genres.txt
└── README.md
```
## Context

This project was completed as coursework for DA 351: Advanced Descriptive Methods at Denison University.
