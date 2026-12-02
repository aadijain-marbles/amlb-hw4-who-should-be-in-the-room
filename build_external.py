"""build_external.py: step 2 of building external.parquet (run after fetch_edgar.py).

Embeds each company's business-description text (from its dated SEC filing,
see fetch_edgar.py) with approved pretrained models, loaded at the pinned
revision and run locally. The text is all the model sees: it is never asked
what it knows about a company. Output: external.parquet with, per stock,
the filing metadata, SIC code, the text used and the embedding vectors.
"""
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    # name: (repo, revision, passage prefix)
    "bge": ("BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7", ""),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", ""),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "7dbbc90392e2f80f3d3c277d6e90027e55de9125", ""),
}
CHUNK_WORDS = 200
N_WORDS = 2000


def chunks(text):
    w = (text or "").split()[:N_WORDS]
    return [" ".join(w[i:i + CHUNK_WORDS]) for i in range(0, max(len(w), 1), CHUNK_WORDS)] or [""]


def main():
    torch.manual_seed(0)
    raw = pd.read_parquet(os.path.join(HERE, "cache", "edgar_raw.parquet"))
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"))
    raw = comp[["stock_id"]].merge(raw, on="stock_id", how="left")
    # no usable filing text -> fall back to the company name from companies.csv
    name = dict(zip(comp.stock_id, comp.company_name))
    raw["text"] = [t if isinstance(t, str) and len(t.split()) > 50 else name[s] for s, t in zip(raw.stock_id, raw.text)]
    out = raw[["stock_id", "sec_cik", "form", "filing_date", "accession", "sic", "section_rule", "text"]].copy()
    out["sic"] = pd.to_numeric(out["sic"], errors="coerce").fillna(-1).astype(int)
    for key, (repo, rev, prefix) in MODELS.items():
        cache = os.path.join(HERE, "cache", f"emb_{key}.npy")
        if os.path.exists(cache):
            out[f"emb_{key}"] = list(np.load(cache))
            print(key, "from cache", flush=True)
            continue
        model = SentenceTransformer(repo, revision=rev, device="cpu")
        model.max_seq_length = 512
        embs = []
        for t in out["text"]:
            e = model.encode([prefix + c for c in chunks(t)], normalize_embeddings=True, batch_size=16)
            m = e.mean(0)
            embs.append(m / np.linalg.norm(m))
        E = np.vstack(embs).astype(np.float32)
        np.save(cache, E)
        out[f"emb_{key}"] = list(E)
        print(key, E.shape, flush=True)
    out.to_parquet(os.path.join(HERE, "external.parquet"), index=False)
    print("wrote external.parquet", os.path.getsize(os.path.join(HERE, "external.parquet")) / 1e6, "MB")


if __name__ == "__main__":
    main()
