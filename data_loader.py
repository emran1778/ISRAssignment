import os
import re


def load_cranfield_docs(path):
    docs = {}
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    parts = content.split('.I ')[1:]
    for part in parts:
        lines = part.strip().splitlines()
        doc_id = int(lines[0])
        text = ' '.join(lines[1:])
        docs[doc_id] = text
    return docs


def load_queries(path):
    queries = {}
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    parts = content.split('.I ')[1:]
    for part in parts:
        lines = part.strip().splitlines()
        qid = int(lines[0])
        text = ' '.join(lines[1:])
        queries[qid] = text
    return queries


def load_qrels(path):
    qrels = {}
    with open(path, 'r') as f:
        for line in f:
            parts = line.split()

            # Handle both 3-column and 4-column formats safely
            if len(parts) == 3:
                qid, doc_id, rel = map(int, parts)
            elif len(parts) == 4:
                qid, _, doc_id, rel = map(int, parts)
            else:
                continue  # skip malformed lines

            if rel > 0:
                qrels.setdefault(qid, set()).add(doc_id)

    return qrels