# persona-crosswalk

**A three-phase customer-segmentation demo:** cluster the demographics, cluster
the usage patterns *independently*, then crosswalk the two with a contingency
analysis to see where they actually align — versus where they don't.

A subscription B2B service wants to know who its customers are, how they behave,
and whether those two stories agree. This repo builds all three phases end to
end on synthetic data with embedded, controllable ground truth — so unlike a
real project, we can measure exactly how much of the true structure the
pipeline recovers, and dial the difficulty up or down.

---

## The story the analysis tells

### The question

If you segment customers by **who they are** (income, age, business type,
company size, region) and — completely separately — by **what they do**
(session frequency, feature adoption, session depth, recency), do you get the
same picture twice, two unrelated pictures, or something in between?

The answer matters commercially: new customers arrive with firmographics but no
usage history. If demographics predict behavior, you can target, onboard, and
forecast churn for a customer *before* their usage data exists. If they don't,
personas and behavioral segments have to be managed as separate lenses.

### Phase 1 — Who are our customers?

Clustering the demographic table alone (no usage data) finds **five personas**.
They are stable — refitting on random 80% subsamples reproduces the same
grouping (mean ARI 0.98) — and, because the data is synthetic, we can confirm
the pipeline recovered the embedded ground-truth personas (recovery ARI 0.54,
deliberately imperfect: the generator builds in realistic overlap).

| Persona | Customers | Median income | Median age | Typical business | Typical size |
|---|---|---|---|---|---|
| **high-income large tech** | 405 | $154,180 | 38 | tech | large |
| **mid-income medium healthcare** | 428 | $119,121 | 47 | healthcare | medium |
| **mid-income small professional services** | 386 | $89,428 | 42 | professional services | small |
| **lower-income medium professional services** | 401 | $76,546 | 52 | professional services | medium |
| **lower-income small retail** | 380 | $58,154 | 33 | retail | small |

![Demographic clusters in FAMD/PCA space](report/figures/demographic_clusters_pca.png)

### Phase 2 — What do they do?

Aggregating 90 days of usage events (~520k rows) to four per-customer features
and clustering — again independently, with no demographic input — finds **four
behavioral segments** with crisp business readings (stability ARI 1.00,
ground-truth recovery ARI 1.00; what customers *do* separates far more cleanly
than who they *are*, which is typical).

| Segment | Customers | Sessions/week | Features used | Avg session (min) | Days since login |
|---|---|---|---|---|---|
| **power users** | 435 | 8.9 | 8 | 42 | 2 |
| **steady core users** | 736 | 3.8 | 5 | 25 | 7 |
| **light-touch users** | 406 | 1.2 | 3 | 12 | 20 |
| **dormant / churn-risk** | 423 | 0.2 | 2 | 8 | 73 |

![Behavior segment profiles](report/figures/behavior_profiles.png)

### Phase 3 — Where the two stories align, and where they don't

Joining the two independent segmentations produces the crosswalk: each cell
shows where a persona's customers land behaviorally (rows sum to 100%).

![Crosswalk heatmap](report/figures/crosswalk_heatmap.png)

**Where they align.** The association is strong and statistically solid
(bias-corrected Cramér's V = 0.53; chi-square p < 0.001). Every persona has a
clear dominant behavior:

- **high-income large tech** → **power users** (69%; 280 customers vs. 88 expected if independent)
- **mid-income medium healthcare** → **steady core users** (68%; 291 vs. 158 expected)
- **lower-income small retail** → **light-touch users** (65%; 246 vs. 77 expected)
- **mid-income small professional services** → **steady core users** (62%; 239 vs. 142 expected)
- **lower-income medium professional services** → **dormant / churn-risk** (62%; 247 vs. 85 expected)

And the practical test agrees: a simple logistic regression predicts a
customer's behavior segment from demographics alone at **71% cross-validated
accuracy versus a 37% majority-class baseline** — knowing who a customer is
roughly doubles your ability to predict how they'll use the product.

**Where they don't.** The association is far from deterministic: roughly a
third of customers behave *against type* — members of the high-engagement tech
persona who are dormant, small retailers who are power users. Demographics and
usage logs visibly fail to explain these off-diagonal customers.

### The hypothesis to test next

The off-diagonal customers are where the qualitative follow-up should dig. Our
hypothesis: they differ on something neither dataset can see — the buyer vs.
end-user distinction, onboarding experience, or an internal champion leaving.
Surveys and interviews should **oversample the off-diagonal cells** and probe
why usage doesn't match profile; that's where the most actionable retention
insight is likely to be.

Full plain-language write-up: [`report/summary.md`](report/summary.md).
The three notebooks in [`notebooks/`](notebooks/) tell the same story with
narrative and charts, phase by phase.

---

## Results at a glance (default settings)

| Phase | Result | Validation |
|---|---|---|
| 1 — demographic clustering | 5 personas | bootstrap stability ARI 0.98, ground-truth recovery ARI 0.54 |
| 2 — behavioral clustering | 4 segments | stability ARI 1.00, recovery ARI 1.00 |
| 3 — crosswalk | strong association | Cramér's V 0.53; classifier 71% vs 37% baseline |

## Reproduce everything

```bash
pip install -r requirements.txt

# 1. generate synthetic data (2000 customers, 5 true personas, moderate overlap)
python src/synthetic_data.py --n-customers 2000 --n-personas 5 --overlap 0.3 \
  --correlation-strength 0.7 --seed 42

# 2. phase 1: demographic clustering
python -m src.clustering --phase demographic --input data/raw/customers_demographic.csv \
  --k-range 3 8 --method kmeans --output data/processed/demographic_clustered.csv

# 3. phase 2: behavioral clustering
python -m src.clustering --phase behavioral --input data/raw/usage_events.csv \
  --k-range 3 8 --method kmeans --output data/processed/usage_clustered.csv

# 4. phase 3: crosswalk analysis
python -m src.crosswalk --demo data/processed/demographic_clustered.csv \
  --usage data/processed/usage_clustered.csv --output data/processed/crosswalk_table.csv

# 5. render the report (report/summary.md + figures)
python -m src.report --output report/summary.md

# tests
pytest tests/ -v
```

The notebooks call the same `src/` modules, so notebook and CLI results are
identical. Run them from the repo root or the `notebooks/` folder — they locate
the repo root themselves.

## Dialing the difficulty

Because no real client data is available, the two knobs that govern how hard
the problem is are explicit:

- `--overlap` (0–1): how much the demographic personas blur together.
  At `0` clustering recovers them almost perfectly (ARI ≈ 0.9); at the default
  `0.3` recovery is good-but-imperfect (ARI ≈ 0.54) — a realistic difficulty;
  at `0.5+` the personas are largely noise.
- `--correlation-strength` (0–1): probability that a customer's behavior
  segment follows the canonical mapping from their persona. Default `0.7`
  yields a strong-but-not-deterministic crosswalk (Cramér's V ≈ 0.5); lower it
  to demo the "weak association" scenario.

## What's where

```
src/synthetic_data.py   data generator with embedded ground truth
src/features.py         FAMD-style mixed-data encoding; usage aggregation
src/clustering.py       k selection (stability screen + silhouette), fitting, validation
src/crosswalk.py        contingency table, Cramér's V, predictive check
src/report.py           renders report/summary.md + figures
notebooks/              the three-phase analysis narrative
report/summary.md       final plain-language write-up
tests/                  unit tests for all analysis logic
```

## Methodological notes

- **Mixed-data encoding:** continuous features z-scored (income
  log-transformed), one-hot categories centered and weighted by
  1/√(frequency) — PCA on this matrix is equivalent to FAMD, no extra
  dependency needed.
- **k selection:** silhouette alone over-splits on encoded categorical data
  (each extra cut along a categorical variable nudges it up). We screen
  candidates by bootstrap stability (ARI across 30 resamples of 80% of the
  data) and let silhouette arbitrate among the stable ones, breaking near-ties
  toward finer segmentation.
- **Validation beyond silhouette:** every clustering is checked for bootstrap
  stability, and — since the data is synthetic — recovery of the hidden
  ground-truth labels (adjusted Rand index).
- **Crosswalk:** bias-corrected Cramér's V for association strength, plus a
  cross-validated logistic-regression check that demographics genuinely
  *predict* behavior segments out of sample.

---

## Appendix — project spec

The full project spec below is kept in `CLAUDE.md` locally (gitignored) and
reproduced here for reference.

<details>
<summary><strong>CLAUDE.md — full contents</strong></summary>

# persona-crosswalk

> Synthetic B2B SaaS demo: cluster demographic and behavioral customer data independently, then test whether the two segmentations align — the exact 3-phase structure of the client's job.

## What this is about

A subscription B2B service wants to know who its customers are (demographic clustering), how they behave (usage clustering), and whether the two stories agree (crosswalk + hypothesis). This demo builds all three phases end to end on a synthetic dataset that mimics their described fields, with explicit validation that clusters hold up beyond raw statistical separation, and a written summary a non-technical reader can follow.

## Scope

**In scope:**
- Synthetic data generator producing a demographic-enriched customer table and a separate usage-event table, with realistic embedded persona structure (so we know ground truth to check recovery)
- Phase 1: feature engineering + clustering on demographic data (mixed categorical/continuous)
- Phase 2: feature engineering + clustering on usage/behavioral data
- Phase 3: crosswalk analysis — contingency table, Cramér's V, and a simple classifier testing whether demographic profile predicts usage cluster
- Cluster validation beyond silhouette: bootstrap stability (ARI across resamples) and a check against known ground-truth persona labels in the synthetic data
- One markdown/PDF summary deck-style write-up in plain language

**Out of scope:**
- Real client data or PII of any kind
- Production API, dashboard, or database — this is an analysis pipeline, output is notebooks + a report
- Survey/interview design for the client's later validation phase
- Deep learning approaches — scope calls for interpretable clustering (k-means/hierarchical/GMM), not embeddings

## Tech stack

- **Python 3.11**
- **pandas, numpy** — data wrangling, mixed-type feature engineering
- **scikit-learn** — StandardScaler/OneHotEncoder, KMeans, AgglomerativeClustering, GaussianMixture, PCA, silhouette_score, adjusted_rand_score
- **scipy.stats** — chi2_contingency, Cramér's V calc
- **prince** (or manual implementation) — for FAMD/MCA-style dimensionality reduction on mixed data, since pure PCA doesn't handle categoricals well
- **matplotlib/seaborn** — cluster visualizations, contingency heatmaps
- **Faker + numpy.random** — synthetic data generation with embedded ground-truth persona structure
- **Jupyter notebooks** for the analysis narrative; plain Python modules for reusable logic

## Pipeline architecture

```
[synthetic_data.py]
   ├── generates customers_demographic.csv  (ground-truth persona label hidden)
   └── generates usage_events.csv           (ground-truth behavior label hidden)
        │
        ▼
[phase1_demographic_clustering.ipynb]
   feature engineering (encode categoricals, scale continuous)
   → dimensionality reduction (FAMD/PCA)
   → clustering (KMeans/GMM, k selected via silhouette + BIC)
   → validation (bootstrap ARI stability, recovery vs ground truth)
   → output: customers_demographic.csv + cluster_label column
        │
        ▼
[phase2_usage_clustering.ipynb]
   feature engineering (session frequency, feature-adoption vectors, engagement scores)
   → clustering (KMeans/hierarchical)
   → validation (same rigor as phase 1)
   → output: usage_events.csv aggregated to customer level + behavior_label column
        │
        ▼
[phase3_crosswalk.ipynb]
   join on customer_id
   → contingency table (demographic_cluster x behavior_cluster)
   → chi-square test + Cramér's V (association strength)
   → simple classifier: predict behavior_cluster from demographic features (accuracy vs baseline)
   → persona synthesis narrative
        │
        ▼
[report/summary.md]
   plain-language write-up: personas, behavioral segments, where they align,
   hypothesis for what to test in follow-up surveys/interviews
```

## Data model

**customers_demographic.csv**
| column | type | notes |
|---|---|---|
| customer_id | str | join key |
| household_income | float | continuous, log-normal distributed |
| age | int | continuous |
| business_type | categorical | e.g. retail, professional_services, healthcare, tech |
| company_size | categorical | small/medium/large |
| region | categorical | |
| _true_persona | categorical | hidden ground truth, dropped before clustering, used only for validation |

**usage_events.csv** (event-level, aggregated to customer level before clustering)
| column | type | notes |
|---|---|---|
| customer_id | str | join key |
| event_date | datetime | |
| feature_name | categorical | which product feature was used |
| session_id | str | |

Aggregated to:
| customer_id | sessions_per_week | features_adopted_count | avg_session_length | days_since_last_login | _true_behavior_segment (hidden) |

**Crosswalk output:**
| demographic_cluster | behavior_cluster | count | expected_count | pct_of_row |

## Module responsibilities

- `synthetic_data.py` — generates both CSVs with embedded, controllable persona structure (N clusters, separation strength, noise level) so recovery can be checked
- `features.py` — shared feature engineering helpers: categorical encoding, continuous scaling, usage aggregation
- `clustering.py` — reusable clustering + k-selection (silhouette sweep, BIC for GMM) + bootstrap stability check (repeated subsampling, ARI vs full-data labels)
- `crosswalk.py` — contingency table builder, Cramér's V, chi-square test, simple classifier (logistic regression or decision tree) for predictive check
- `report.py` — renders the final markdown/PDF summary from analysis outputs
- Notebooks (`phase1_*.ipynb`, `phase2_*.ipynb`, `phase3_*.ipynb`) — the analysis narrative, calling into the modules above, kept clean for a non-technical reader to skim the markdown cells

## Development roadmap

**Day 1 — Data + Phase 1**
- Build `synthetic_data.py` with configurable persona structure (aim for 4-5 true demographic personas, moderate class overlap to make it realistic, not trivially separable)
- Build `features.py` mixed-type encoding
- Run Phase 1 clustering: FAMD/PCA → KMeans/GMM, select k via silhouette, validate with bootstrap ARI and recovery against `_true_persona`
- Write persona labels/descriptions (e.g. "high-income, small-business, low-adoption-risk")

**Day 2 — Phase 2 + Phase 3**
- Generate usage events with embedded true behavior segments correlated but not identical to demographic personas (to make Phase 3 non-trivial)
- Aggregate to customer level, cluster, validate
- Build crosswalk: contingency table, Cramér's V, classifier test
- Interpret: which demographic-behavior pairs are strongly associated, which aren't

**Day 3 — Report + polish**
- Write `report/summary.md`: personas named and described in plain language, behavioral segments, crosswalk findings, one clear hypothesis for the client's survey/interview validation phase
- Visualizations: cluster scatter (PCA-reduced), contingency heatmap, persona profile bar charts
- Clean notebooks, add markdown narration, README with how to reproduce

## Proposed repo layout

```
persona-crosswalk/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── customers_demographic.csv
│   │   └── usage_events.csv
│   └── processed/
│       ├── demographic_clustered.csv
│       ├── usage_clustered.csv
│       └── crosswalk_table.csv
├── src/
│   ├── synthetic_data.py
│   ├── features.py
│   ├── clustering.py
│   ├── crosswalk.py
│   └── report.py
├── notebooks/
│   ├── phase1_demographic_clustering.ipynb
│   ├── phase2_usage_clustering.ipynb
│   └── phase3_crosswalk.ipynb
├── report/
│   ├── summary.md
│   └── figures/
└── tests/
    ├── test_features.py
    ├── test_clustering.py
    └── test_crosswalk.py
```

## Commands (CLI)

```bash
# generate synthetic data (default: 2000 customers, 5 true personas, moderate overlap)
python src/synthetic_data.py --n-customers 2000 --n-personas 5 --overlap 0.3 --seed 42

# run phase 1 clustering standalone (also runnable from notebook)
python -m src.clustering --phase demographic --input data/raw/customers_demographic.csv \
  --k-range 3 8 --method kmeans --output data/processed/demographic_clustered.csv

# run phase 2 clustering standalone
python -m src.clustering --phase behavioral --input data/raw/usage_events.csv \
  --k-range 3 8 --method kmeans --output data/processed/usage_clustered.csv

# run crosswalk analysis
python -m src.crosswalk --demo data/processed/demographic_clustered.csv \
  --usage data/processed/usage_clustered.csv --output data/processed/crosswalk_table.csv

# render final report
python -m src.report --output report/summary.md

# run tests
pytest tests/ -v
```

## Environment & secrets

No external services or API keys required — the dataset is fully synthetic and generated locally.

`.env.example`:
```
# not required for this demo; placeholder in case real client data
# is later swapped in via a DB connection
DATABASE_URL=
```

**Assumption stated explicitly:** since no real client data is available, cluster separation strength and the correlation between demographic personas and behavioral segments are both configurable via `--overlap` and a `--correlation-strength` flag in `synthetic_data.py`, so the demo can show both a "clean" case (clusters recover cleanly, strong crosswalk association) and a "messy" case (weak separation, weak crosswalk) — mirroring the real-world ambiguity the client will likely face.

</details>
