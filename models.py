from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Existing Models
class TFIDFModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    def fit(self, docs):
        self.doc_ids = list(docs.keys())
        corpus = list(docs.values())
        self.X = self.vectorizer.fit_transform(corpus)

    def search(self, query, top_k=10):
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.X)[0]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [self.doc_ids[i] for i in ranked]


class BM25Model:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b

    def fit(self, docs):
        self.docs = list(docs.values())
        self.doc_ids = list(docs.keys())
        self.N = len(self.docs)
        self.avgdl = sum(len(d.split()) for d in self.docs) / self.N

        self.df = {}
        for doc in self.docs:
            words = set(doc.split())
            for w in words:
                self.df[w] = self.df.get(w, 0) + 1

    def score(self, query, doc):
        score = 0
        words = doc.split()
        doc_len = len(words)
        for q in query.split():
            if q not in self.df:
                continue
            df = self.df[q]
            idf = np.log((self.N - df + 0.5) / (df + 0.5) + 1)
            tf = words.count(q)
            denom = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    def search(self, query, top_k=10):
        scores = [self.score(query, doc) for doc in self.docs]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [self.doc_ids[i] for i in ranked]


# --- NEW MODELS ---

class JaccardModel:
    """Basic baseline: Measures overlap of unique words (Intersection over Union)"""
    def __init__(self):
        self.docs = []
        self.doc_ids = []

    def fit(self, docs):
        self.doc_ids = list(docs.keys())
        # Convert documents to sets of lowercase words
        self.docs = [set(doc.lower().split()) for doc in docs.values()]

    def search(self, query, top_k=10):
        q_set = set(query.lower().split())
        scores = []
        for doc_set in self.docs:
            intersection = len(q_set.intersection(doc_set))
            union = len(q_set.union(doc_set))
            score = intersection / union if union > 0 else 0
            scores.append(score)
            
        ranked = np.argsort(scores)[::-1][:top_k]
        return [self.doc_ids[i] for i in ranked]


class BagOfWordsModel:
    """Pure word-count model (CountVectorizer) without IDF penalties."""
    def __init__(self):
        self.vectorizer = CountVectorizer()

    def fit(self, docs):
        self.doc_ids = list(docs.keys())
        corpus = list(docs.values())
        self.X = self.vectorizer.fit_transform(corpus)

    def search(self, query, top_k=10):
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.X)[0]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [self.doc_ids[i] for i in ranked]


class LSAModel:
    """
    Latent Semantic Analysis (LSA). 
    Uses SVD to reduce dimensionality, allowing it to match synonyms and concepts 
    rather than relying strictly on exact word matches.
    """
    def __init__(self, n_components=100):
        self.vectorizer = TfidfVectorizer()
        self.n_components = n_components
        self.svd = None

    def fit(self, docs):
        self.doc_ids = list(docs.keys())
        corpus = list(docs.values())
        X_tfidf = self.vectorizer.fit_transform(corpus)
        
        # SVD components must be strictly less than the number of features/docs
        n_features = X_tfidf.shape[1]
        n_docs = X_tfidf.shape[0]
        actual_components = min(self.n_components, n_features - 1, n_docs - 1)
        actual_components = max(1, actual_components) # Fallback if corpus is tiny
        
        self.svd = TruncatedSVD(n_components=actual_components)
        self.X = self.svd.fit_transform(X_tfidf)

    def search(self, query, top_k=10):
        q_tfidf = self.vectorizer.transform([query])
        q_vec = self.svd.transform(q_tfidf)
        scores = cosine_similarity(q_vec, self.X)[0]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [self.doc_ids[i] for i in ranked]


class DenseTransformerModel:
    """
    State-of-the-art Semantic Search using pre-trained neural networks.
    Requires: `pip install sentence-transformers`
    """
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        # Importing here so the rest of the code works even if this library isn't installed
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def fit(self, docs):
        self.doc_ids = list(docs.keys())
        corpus = list(docs.values())
        # Converts text into a dense mathematical vector (embeddings)
        self.X = self.model.encode(corpus)

    def search(self, query, top_k=10):
        q_vec = self.model.encode([query])
        # SentenceTransformer returns arrays, but cosine_similarity expects 2D
        scores = cosine_similarity(q_vec, self.X)[0] 
        ranked = np.argsort(scores)[::-1][:top_k]
        return [self.doc_ids[i] for i in ranked]