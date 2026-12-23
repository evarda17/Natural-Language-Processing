# Text Classification: Naive Bayes to Word Embeddings

Graduate NLP coursework (Tufts): classifying disaster-related messages as **aid requests** or **not**, comparing a model built from scratch, classic word-count features and word embeddings.

## The task

The data is the "Triage" set: text messages, tweets and news snippets about disasters, translated and labeled by crowd workers. Each document is labeled **AID** (asks for or reports a need for food, water, shelter, help) or **NOT**. The goal is to see which text representation and model generalize best to unseen messages.

## Results

Accuracy on the training set and the held-out development (dev) set, from the final comparison in the Word2Vec notebook:

| Model | Train | Dev |
|---|---|---|
| Naive Bayes (built from scratch) | 0.845 | 0.731 |
| Logistic regression, unigram counts | 0.800 | 0.741 |
| Logistic regression, unigram + bigram counts | 0.979 | 0.763 |
| Logistic regression, TF-IDF | 0.935 | 0.758 |
| Logistic regression, pre-trained word2vec | 0.762 | 0.759 |
| **Logistic regression, word2vec trained on this data** | 0.771 | **0.773** |

**What it shows:**
- Word embeddings generalize best. Their train and dev scores are almost the same, while the bigram and TF-IDF models score much higher on training data than on new data, a sign of overfitting.
- Word2vec trained on the disaster messages themselves did slightly better on dev than general-purpose pre-trained embeddings.

## What's inside

| Folder | What it does |
|---|---|
| [Text Classification with Naive Bayes](Text%20Classification%20with%20Naive%20Bayes) | Naive Bayes implemented from scratch (training and inference), following Jurafsky & Martin, Ch. 4 |
| [Text Classification with Logistic Regression](Text%20Classification%20with%20Logistic%20Regression) | Logistic regression written from scratch (sigmoid, cross-entropy loss, gradient descent) on count and TF-IDF features |
| [Text Classification with Word2Vec](Text%20Classification%20with%20Word2Vec) | Sentence vectors from pre-trained embeddings (gensim) and from word2vec trained on the dataset, plus the final model comparison |
| [Python Networking Basics Project](Python%20Networking%20Basics%20Project) | An earlier exercise: making HTTP requests and handling responses with `urllib` |
| `util.py` | Loads the dataset into train / dev splits |

## Run it

```bash
git clone https://github.com/evarda17/Natural-Language-Processing.git
cd Natural-Language-Processing
pip install -r requirements.txt
jupyter notebook
```

The notebooks keep their outputs, so you can read the results without running anything. To re-run them, you'll need the course's Triage data in `data/triage` (and `data/english.stop`); it isn't included in this repository.

**Tools:** Python, NumPy, pandas, scikit-learn, gensim, NLTK, Matplotlib.
