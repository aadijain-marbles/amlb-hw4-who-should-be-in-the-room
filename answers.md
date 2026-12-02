GitHub: <repository link>
Commit: <commit hash>

# Answers

**1. AUC and ranks.** AUC is the share of (holder, non-holder) pairs in which the holder has the higher cosine. Only the order of the scores matters, so any increasing transformation of the cosines leaves AUC unchanged. A non-rank alternative is the Brier score or log-loss after mapping cosine to a probability. It shows whether the scores are calibrated, and so whether "call everyone above 0.3" means anything. It can mislead because the mapping must itself be fitted, and because base rates differ across listings, so a model can look better simply by matching each listing's base rate.

**2. Objective.** Over investors i and stocks j with history, y_ij = 0.75^(quarters since last reported), else 0:
min Σ_ij BCE(y_ij, 8·cos(u_i, f_jW + r_j) + c) + Σ_ij BCE(y_ij, 8·cos(u_i, f_jW) + c) + λ(‖U‖² + ‖W‖² + ‖R‖²).
This gives d2–d9. Construction rules add d1 (IPO appetite times an IPO flag) and d10–d16 (text components; investors take holding-averages). A missing holding is a full-weight negative, so "uninterested" is not distinguished from "never considered" or "not allocated". Sixteen dimensions (only 8 learned) blur niche tastes, such as value versus growth within one sector, or preferences on size and style.

**3. Identical stock vectors.** Yes. Test 1 ranks investors for one listing, and with a common stock vector v the ranking is cos(u_i, v), a generic "who buys new listings" order. In my data, IPO appetite alone gives AUC 0.86. Test 2 would score exactly 0.5: cos(i,A) + cos(j,B) = cos(i,v) + cos(j,v) = cos(i,B) + cos(j,A), so every comparison ties. A high Test 1 score can therefore reflect investor activity, not matching. Only Test 2, or Test 1 within a set of active investors, shows that the vectors know which company suits whom.

**4. Other uses.**
- **Follow-on offerings and block trades.** Established stocks have rich vectors, so the bank can rank non-holders likely to take stock. Before trusting this, I would want back-tests on past follow-ons comparing predicted participants with the 13F changes that followed.
- **Investor-relations targeting for listed companies.** A company can find funds that hold close peers but not itself, for roadshows. I would want to check whether targeted investors started positions more often than similar untargeted ones (an A/B comparison) and how long they held.

**5. Reported positions versus interest.**
- 13F shows long US equity positions at quarter-end only. An interested investor may have sold before quarter-end, hedged with unreported swaps or shorts, or held via non-13F vehicles.
- In IPOs especially, holdings reflect allocation: a keen investor may receive little or nothing, while index, client-mandated or pre-IPO crossover stakes appear without active interest.

An additional test: define the outcome as holding that persists, or grows, over two quarters. Better still, compare against bookbuilding order books (indications of interest), which record demand directly.

**6. Widespread adoption.** Once every bank uses the same public 13F data and similar models, the edge disappears. Advantage moves to private data such as order books, meetings and conversations. Banks would herd towards the same "high-appetite" investors, saturating their attention while overlooking unusual buyers. Shareholder bases would become more concentrated and allocations more predictable. Feedback loops follow: holdings that the models produced become the training data for the next round. Companies might tune prospectus language to land near popular investors. Investors, knowing how they are scored, might gain bargaining power or vary disclosed positions to avoid being typecast.
