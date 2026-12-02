"""fetch_edgar.py: step 1 of building external.parquet (needs internet; run once).

For every company in data/companies.csv it picks ONE dated SEC filing that was
public before the relevant cutoff and records its SIC code, filing metadata and
the business-description text:

  * established stocks : the latest annual report (10-K / 20-F / 40-F) filed
                         on or before 2025-06-30 (public before every simulated
                         decision date used in validation, and before 2026-03-02)
  * 2025H2 / 2026 IPOs : the last registration statement (S-1, F-1, S-11 and
                         their amendments; Form 10 for spin-offs) filed strictly
                         BEFORE the listing date

The SIC code is read from the header of that same filing, so it is dated.
Output: cache/edgar_raw.parquet (one row per stock). Raw downloads are cached in
cache/ so re-runs do not hit EDGAR again.

SEC fair-access rules: User-Agent with name + email, < 10 requests / second.
"""
import hashlib
import json
import os
import re
import sys
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)
UA = os.environ.get("SEC_USER_AGENT")
OFFLINE = not UA  # without a User-Agent, only the local cache is used (no requests are sent)
HDR = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}
ANNUAL_CUTOFF = "2025-06-30"
ANNUAL_FORMS = ["10-K", "20-F", "40-F", "10-K405", "10-KT"]
REG_FORMS = ["S-1", "F-1", "S-11", "S-1/A", "F-1/A", "S-11/A", "10-12B", "10-12B/A", "1-A", "1-A/A", "F-4", "S-4"]

_last = [0.0]


def get(url, binary=False):
    key = hashlib.md5(url.encode()).hexdigest()[:20] + os.path.splitext(url.split("?")[0])[1][:6]
    path = os.path.join(CACHE, key)
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
        return data if binary else data.decode("utf-8", errors="replace")
    if OFFLINE:
        raise RuntimeError(f"not cached and offline (set SEC_USER_AGENT to download): {url}")
    for attempt in range(5):
        wait = 0.15 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        r = requests.get(url, headers=HDR, timeout=60)
        if r.status_code == 200:
            with open(path, "wb") as f:
                f.write(r.content)
            return r.content if binary else r.content.decode("utf-8", errors="replace")
        if r.status_code == 404:
            return None
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed {url}: {r.status_code}")


def filings_table(cik):
    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"))
    frames = [pd.DataFrame(sub["filings"]["recent"])]
    for extra in sub["filings"].get("files", []):
        frames.append(pd.DataFrame(json.loads(get("https://data.sec.gov/submissions/" + extra["name"]))))
    df = pd.concat(frames, ignore_index=True)
    return sub, df


def choose_filing(df, status, listing_date):
    if status == "established":
        cand = df[df.form.isin(ANNUAL_FORMS) & (df.filingDate <= ANNUAL_CUTOFF)]
        if len(cand):
            return cand.sort_values("filingDate").iloc[-1]
        return None
    cand = df[df.form.isin(REG_FORMS) & (df.filingDate < listing_date)].copy()
    if not len(cand):
        cand = df[(df.filingDate < listing_date) & df.form.str.match(r"^(S-|F-|10-12|1-A|424B)")].copy()
    if not len(cand):
        return None
    # rank by form preference, then latest; amendments that are tiny (exhibit-only) are skipped later
    pref = {f: i for i, f in enumerate(REG_FORMS)}
    cand["pref"] = cand.form.map(lambda f: 0 if "/A" not in f else 1)
    cand["sz"] = cand["size"].astype(float)
    # latest filing among those at least half the size of the biggest one (full prospectus, not exhibit-only)
    big = cand[cand.sz >= 0.5 * cand.sz.max()]
    return big.sort_values("filingDate").iloc[-1]


def header_sic(cik, acc):
    nodash = acc.replace("-", "")
    idx = get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nodash}/{acc}-index.htm")
    if not idx:
        return None, None, None
    m = re.search(r"SIC</acronym>:\s*<b>\s*(\d+)", idx) or re.search(r"SIC=(\d{4})", idx)
    st = re.search(r"State of Incorp\.?:\s*<strong>\s*([A-Z0-9]{2})", idx)
    biz = re.search(r"Business Address.*?<span class=\"mailerAddress\">.*?</span>\s*<span class=\"mailerAddress\">(.*?)</span>", idx, re.S)
    return (m.group(1) if m else None), (st.group(1) if st else None), (re.sub(r"\s+", " ", biz.group(1)).strip() if biz else None)


def html_to_text(html):
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "ix:header", "head"]):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.decompose()
    txt = soup.get_text(" ")
    txt = re.sub(r"\xa0", " ", txt)
    return re.sub(r"\s+", " ", txt)


SECTION_PATTERNS = {
    "annual": [r"item\s*1\s*[\.:\-–—]?\s*(?:and\s*2\.?\s*)?b\s?usiness(?:\s*and\s*properties)?", r"item\s*4\.?\s*information on the company", r"description of the business", r"business overview"],
    "reg": [r"prospectus summary", r"offering circular summary", r"information statement summary", r"\bsummary\b", r"\boverview\b", r"\bbusiness\b"],
}


def prose_score(s):
    # prose has many sentence ends and lowercase words; tables of contents do not
    return len(re.findall(r"[a-z]{3}\. [A-Z]", s))


def is_toc(w):
    # tables of contents: page numbers standing alone, or the next item heading right away
    return len(re.findall(r"\s\d{1,3}(?=\s)", w)) >= 3 or re.search(r"item\s*1a", w.lower()[:300]) is not None


def extract_section(text, kind, n_words=2500):
    low = text.lower()
    for pat in SECTION_PATTERNS[kind]:
        for m in re.finditer(pat, low):
            window = text[m.end(): m.end() + 3000]
            if not is_toc(window[:400]) and prose_score(window) >= 6:
                words = text[m.end():].split()
                return " ".join(words[:n_words]), pat
    words = text.split()
    start = len(words) // 20
    return " ".join(words[start:start + n_words]), "fallback"


def main():
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype={"sec_cik": str})
    rows = []
    for _, c in comp.iterrows():
        rec = {"stock_id": c.stock_id, "sec_cik": c.sec_cik}
        try:
            sub, df = filings_table(c.sec_cik)
            rec["edgar_name"] = sub.get("name")
            f = choose_filing(df, c.status, c.listing_date if isinstance(c.listing_date, str) else None)
            if f is None:
                print("NO FILING", c.stock_id, c.company_name)
                rows.append(rec)
                continue
            acc = f.accessionNumber
            rec.update(form=f.form, filing_date=f.filingDate, accession=acc, primary_doc=f.primaryDocument)
            rec["sic"], rec["state_inc"], rec["biz_address"] = header_sic(c.sec_cik, acc)
            url = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc.replace('-', '')}/{f.primaryDocument}"
            raw = get(url, binary=True)
            text = html_to_text(raw) if raw else ""
            kind = "annual" if c.status == "established" else "reg"
            sec, how = extract_section(text, kind)
            rec.update(doc_words=len(text.split()), section_rule=how, text=sec)
            print(c.stock_id, c.ticker, f.form, f.filingDate, rec["sic"], how, len(sec.split()), flush=True)
        except Exception as e:  # keep going, report at the end
            print("ERROR", c.stock_id, c.company_name, repr(e), flush=True)
            rec["error"] = repr(e)
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_parquet(os.path.join(CACHE, "edgar_raw.parquet"), index=False)
    print(out[["form", "section_rule"]].value_counts(dropna=False))


if __name__ == "__main__":
    main()
