# HW4: Who Should Be in the Room — 16-d embeddings for investors and stocks

Put the four supplied course files in `data/` (`holdings.csv`, `filings.csv`, `companies.csv`, `manager_info.csv`), then:

```
python make_vectors.py                          # -> stocks.csv, managers.csv (offline, deterministic)
python check_tables.py stocks.csv managers.csv  # course format check
```

Needs Python 3.10+, numpy, pandas, pyarrow and torch (CPU).

| File | Role |
|---|---|
| `make_vectors.py` | builds both tables from `data/` + `external.parquet` |
| `external.parquet` | the one external data file: per stock, the dated SEC filing used, its SIC code, the business text and its embeddings (MiniLM, mpnet, bge) |
| `fetch_edgar.py` | step 1 of building `external.parquet` (downloads from EDGAR; needs `SEC_USER_AGENT`) |
| `build_external.py` | step 2: embeds the text with approved models at pinned revisions, run locally |
| `validate.py` | historical replays of Tests 1–3 used to make every design choice |
| `design.md`, `answers.md` | write-ups |
