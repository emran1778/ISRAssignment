from data_loader import load_cranfield_docs, load_queries, load_qrels
from preprocessing import preprocess
from models import (
    TFIDFModel, 
    BM25Model, 
    JaccardModel, 
    BagOfWordsModel, 
    LSAModel, 
    DenseTransformerModel
)
from evaluation import precision_recall_f1


def main():
    print("Loading data...")
    docs = load_cranfield_docs('cran.all.1400')
    queries = load_queries('cran.qry')
    qrels = load_qrels('cranqrel')

    print("Preprocessing data...")
    docs = {k: preprocess(v) for k, v in docs.items()}
    queries = {k: preprocess(v) for k, v in queries.items()}

    print("Initializing and fitting models...")
    
    # Initialize models
    tfidf = TFIDFModel()
    bm25 = BM25Model()
    jaccard = JaccardModel()
    bow = BagOfWordsModel()
    lsa = LSAModel(n_components=100) # 100 components is a good baseline for Cranfield
    
    # Fit models
    tfidf.fit(docs)
    bm25.fit(docs)
    jaccard.fit(docs)
    bow.fit(docs)
    lsa.fit(docs)

    # Compile the list of models to evaluate
    models_to_evaluate = [
        ('Jaccard', jaccard),
        ('BagOfWords', bow),
        ('LSA', lsa),
        ('TFIDF', tfidf),
        ('BM25', bm25)
    ]

    # Try to load the Dense model (requires sentence-transformers)
    try:
        print("Initializing Dense Transformer Model (this may take a moment to download weights)...")
        dense = DenseTransformerModel()
        dense.fit(docs)
        models_to_evaluate.append(('DenseTransformer', dense))
    except ImportError:
        print("\n[!] Skipping DenseTransformerModel.")
        print("    To run it, install the required library: pip install sentence-transformers\n")

    print("Starting evaluation...\n" + "-"*30)

    # Evaluation loop
    for model_name, model in models_to_evaluate:
        p_total, r_total, f_total = 0, 0, 0
        count = 0

        for qid, query in queries.items():
            if qid not in qrels:
                continue

            retrieved = model.search(query)
            relevant = qrels[qid]

            p, r, f = precision_recall_f1(retrieved, relevant)
            p_total += p
            r_total += r
            f_total += f
            count += 1

        print(f"Model: {model_name}")
        print(f"  Precision: {p_total / count:.4f}")
        print(f"  Recall:    {r_total / count:.4f}")
        print(f"  F1-Score:  {f_total / count:.4f}")
        print("-" * 30)


if __name__ == '__main__':
    main()