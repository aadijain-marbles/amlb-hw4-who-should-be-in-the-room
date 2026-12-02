# Design

## Data and cutoffs

**Holdings.** I use 13F rows with `filing_date` ≤ 2026-03-02, which is all four 2025 quarters. An investor's latest report counts 1 and a stock last reported q quarters earlier counts 0.75^q, so a recently dropped position is weak evidence, not none.

**External data (`external.parquet`).** I take one dated SEC filing per company:
- established stocks: the latest 10-K/20-F/40-F filed by 2025-06-30, before every simulated decision date;
- listings: the last S-1/F-1 (or amendment) filed strictly before the listing date.

From each I keep the SIC code in the EDGAR header and about 2,000 words of the business section or prospectus summary (`fetch_edgar.py`). `build_external.py` embeds the text locally with approved models at pinned revisions (MiniLM, mpnet, bge). The models only encode filing text; they are never asked about a company. S138's download failed, so it uses its name and has no SIC code.

**Features.** I use text-embedding PCA, one-hot SIC (division, major group, group) and an IPO flag. The PCA and the SIC category list are fitted only on filings public at the decision date, so historical tests see no future text.

## Vectors: 16 = 1 + 8 + 7

Each block is unit-length and weighted, so the cosine is roughly a weighted sum of block cosines.

**d1, IPO axis.** Listings score 1 and established stocks 0. Each investor scores its standardised log(1 + listings held). Appetite for new issues is the strongest single signal: on its own it gives a Test 1 AUC of 0.86 on the late replay below. Because every listing has the same d1, it cancels exactly in Test 2.

**d2–d9, two-tower cosine model.** Investor vectors are free. A stock's vector is features·W, plus a free residual if it has holdings history. I fit `logit P(hold) = 8·cos(u_i, v_j) + c` by cross-entropy (Adam, float64, L2 penalties) with no bias terms, so everything has to sit in the cosine the bank uses. A second loss scores the features-only vectors. That trains the cold-start path, which is exactly what the 2026 listings use.

**d10–d16, text profile.** A stock gets its first 7 text-PCA components. An investor gets the holding-weighted mean of its stocks' components. This content block needs no co-holding history, which helps match new listings to portfolios.

An investor with no holdings gets the mean investor direction, so no vector is zero.

**Why this split.** The IPO axis needs one number. For the profile block I tried 4, 7 and 10 dimensions, and 7 balanced Tests 1 and 2. The model keeps the other 8.

## Testing

Each replay uses only information public at its decision date. I re-implemented the three tests as specified: at least 3 holders among filers, Test 2 pairs formed within a fold.
- **late** (decision 2025-11-14): Q4-2025 IPOs scored at year-end, with Q3 IPOs as training data (6 listings).
- **cv** (same date): Q3 IPOs at 2025-09-30, a third of their holdings hidden in turn (16).
- **cv26** (decision 2026-03-02): 2025H2 IPOs at year-end, a third hidden in turn (21).
- **early** (decision 2025-08-14): all 2025H2 IPOs with none in training (22), used for Test 2.
- **T3** (decision 2025-08-14): new positions from June to December 2025.

| Model | T1 late/cv/cv26 | T2 late/cv/cv26/early | T3 |
|---|---|---|---|
| SVD + ridge | .85/.88/.83 | .76/.81/.73/.74 | .60 |
| Two-tower only | .88/.85/.82 | .76/.70/.64/.66 | .64 |
| + IPO axis | .89/.87/.84 | .72/.67/.64/.69 | .64 |
| + profile, no IPO axis | .88/.87/.84 | .80/.73/.70/.68 | .64 |
| **Final** | **.90/.90/.86** | **.79/.76/.71/.74** | **.64** |

The final model is best on every Test 1 replay and ties on Test 3. On Test 2 it is level with SVD (0.751 vs 0.758 average) while beating SVD by about 0.04 on Tests 1 and 3.

**Other choices made by testing:**
- SIC alone gave a good Test 1 but a weak Test 2 (0.55 on the late replay).
- MiniLM beat mpnet and bge on Test 2 (0.75, 0.73, 0.72).
- Removing each document type's mean embedding stopped helping once the profile block was added.
- Decay 0.75 beat 0 and 0.25 on Test 3.
- Upweighting IPO columns hurt.

Most gaps are 0.01–0.03, roughly the noise of replays with 6–22 listings. So I stopped tuning early and kept only changes that helped several replays.

## Risks

Some 2026 listings are unusually large (SpaceX, Cerebras), and their buyers may differ from 2025's. First-quarter ownership mixes conviction with allocation luck. The IPO axis assumes appetite persists, which held through 2025.

`make_vectors.py` rebuilds both tables offline and deterministically. `validate.py` reproduces every number here.
