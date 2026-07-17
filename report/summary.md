# Who our customers are, how they behave, and whether those two stories agree

*Generated 2026-07-17 — synthetic demo data, 2,000 customers.*

## The one-paragraph answer

We segmented customers two independent ways: by **who they are** (income, age, business type, company size, region) and by **what they do** (how often and how deeply they use the product). The two segmentations show a **strong association** (Cramér's V = 0.53; chi-square p < 0.001). Knowing a customer's demographic profile lets a simple model predict their behavior segment with 71% accuracy, versus 37% from always guessing the most common segment (+34% lift). Demographics are informative about behavior — but not deterministic, so behavior-based signals still add real information.

## Phase 1 — Demographic personas

Clustering the demographic table found **5 personas**. They are stable: refitting on random 80% subsamples reproduces the same grouping (mean ARI 0.97 on a 0-1 scale, where 1 = identical). Because this demo uses synthetic data with known ground truth, we can also confirm the pipeline recovered the embedded personas (recovery ARI 0.54).

| Persona | Customers | Median income | Median age | Typical business | Typical size |
|---|---|---|---|---|---|
| **mid-income medium healthcare** | 428 | $119,121 | 47 | healthcare | medium |
| **lower-income medium professional services** | 401 | $76,546 | 52 | professional services | medium |
| **mid-income small professional services** | 386 | $89,428 | 42 | professional services | small |
| **high-income large tech** | 405 | $154,180 | 38 | tech | large |
| **lower-income small retail** | 380 | $58,154 | 33 | retail | small |

![Demographic clusters](figures/demographic_clusters_pca.png)

## Phase 2 — Behavioral segments

Aggregating 90 days of usage events per customer (session frequency, breadth of feature adoption, session length, recency) and clustering found **4 behavioral segments** (stability ARI 1.00, ground-truth recovery ARI 1.00).

| Segment | Customers | Sessions/week | Features used | Avg session (min) | Days since login |
|---|---|---|---|---|---|
| **steady core users** | 736 | 3.8 | 5 | 25 | 7 |
| **dormant / churn-risk** | 423 | 0.2 | 2 | 8 | 73 |
| **power users** | 435 | 8.9 | 8 | 42 | 2 |
| **light-touch users** | 406 | 1.2 | 3 | 12 | 20 |

![Behavior profiles](figures/behavior_profiles.png)

## Phase 3 — Do the two stories agree?

Each cell below shows where a persona's customers land behaviorally (rows sum to 100%).

![Crosswalk heatmap](figures/crosswalk_heatmap.png)

Strongest pairings:

- **high-income large tech** → **power users** (69% of that persona, 280 customers vs. 88 expected if independent)
- **mid-income medium healthcare** → **steady core users** (68% of that persona, 291 customers vs. 158 expected if independent)
- **lower-income small retail** → **light-touch users** (65% of that persona, 246 customers vs. 77 expected if independent)
- **mid-income small professional services** → **steady core users** (62% of that persona, 239 customers vs. 142 expected if independent)
- **lower-income medium professional services** → **dormant / churn-risk** (62% of that persona, 247 customers vs. 85 expected if independent)

## What we recommend testing next

**Hypothesis for the survey/interview phase:** the association is strong but far from perfect — a meaningful share of each persona behaves *against type*. We hypothesize that the off-diagonal customers (e.g. members of a high-engagement persona who are dormant) differ on something we can't see in demographics or usage logs: role of the buyer vs. the end user, onboarding experience, or a champion leaving the company. Interviews should oversample these off-diagonal customers and probe why their usage doesn't match their profile — that's where the most actionable retention insight is likely to be.

## Methods appendix (one paragraph)

Demographics were encoded FAMD-style (z-scored continuous features; frequency-weighted one-hot categoricals) and reduced with PCA before k-means clustering. The number of clusters was chosen by a bootstrap stability screen (only k values whose clusters reliably re-emerge on resampling are eligible) with silhouette as the arbiter among them — silhouette alone over-splits on mixed categorical data. Usage events were aggregated to four per-customer features, log-scaled where skewed, and clustered the same way. Because the data is synthetic, we also verified recovery of the known ground-truth labels (adjusted Rand index). Association was tested with chi-square and bias-corrected Cramér's V, plus a cross-validated logistic regression predicting behavior segment from demographics.
