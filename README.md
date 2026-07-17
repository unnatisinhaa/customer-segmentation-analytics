# Customer Segmentation for Targeting & Retention

An end-to-end customer segmentation project on retail-banking data, built to translate raw
customer behaviour into **actionable targeting, cross-sell, and retention strategies**. The
pipeline uses an adapted **RFM (Recency–Frequency–Monetary)** framework combined with
**K-Means clustering** to split 45,000+ customers into distinct, business-interpretable segments.

> **Tech stack:** Python · pandas · scikit-learn · matplotlib · seaborn
> **Techniques:** RFM scoring · Feature engineering · K-Means clustering · Silhouette/Elbow model selection · Segment profiling

---

## 1. Business Problem

A retail lender wants to move away from one-size-fits-all campaigns and instead **target the
right customers with the right offer**. To do that, it needs to answer three questions:

1. Which customers are most **valuable** and most **responsive** — i.e. worth prioritising for cross-sell?
2. Which customers are being **over-contacted** with diminishing returns?
3. Which customers are **financially vulnerable** and should be excluded from upsell spend and
   handled with a protective (not sales) treatment?

This project answers all three by segmenting the customer base and profiling each segment on
value, engagement, and risk indicators.

---

## 2. Dataset

**UCI Bank Marketing Dataset** — 45,211 customers, 17 attributes.
Source: <https://archive.ics.uci.edu/dataset/222/bank+marketing> (Moro et al., 2014).

The dataset captures direct-marketing campaign contacts for a Portuguese bank, including
demographics (age, job, marital status), financials (account balance, housing/personal loans),
and campaign-contact history (`pdays`, `campaign`, `previous`, `poutcome`), plus the target
`y` (whether the client subscribed to a term deposit).

### RFM adaptation

The dataset has no transaction ledger, so the RFM dimensions were adapted from the available
campaign-contact fields — a standard, defensible substitution for behavioural segmentation on
this data:

| RFM dimension | Proxy used | Rationale |
|---|---|---|
| **Recency** | `pdays` (days since last contact) | How recently the customer was engaged |
| **Frequency** | `campaign` + `previous` (total contacts) | How often the customer has been reached |
| **Monetary** | `balance` (avg. yearly balance) | Customer's financial value to the bank |

---

## 3. Methodology

```
Load & clean ──► Feature engineering (RFM) ──► RFM quintile scoring
     │                                                │
     └──► Log-transform + standardize ──► K selection (Elbow + Silhouette)
                                                │
                                                ▼
                            K-Means (k=4) ──► Segment profiling ──► Business labels
```

1. **Cleaning** — de-duplicated records; recoded `pdays = -1` ("never contacted") to a large
   recency value; flagged negative balances as overdrafts and floored monetary value at 0.
2. **Feature engineering** — built `recency_days`, `frequency`, `monetary`, and an
   `overdraft_flag`; log-transformed the skewed frequency/monetary features before scaling.
3. **RFM scoring** — assigned 1–5 quintile scores per dimension for interpretability.
4. **Model selection** — swept `k = 2…8`, comparing **inertia (elbow)** and **silhouette
   score** to choose `k = 4` (kept intentionally business-interpretable).
5. **Profiling & labelling** — profiled each cluster on balance, contact frequency, subscription
   rate, and overdraft rate, then assigned plain-English business labels.

---

## 4. Results

**4 distinct behavioural segments** (silhouette score **0.48**), each with a clear action:

| Segment | % of base | Avg. balance | Response rate | Recommended action |
|---|---|---|---|---|
| 🟢 **High-Value Responsive** | 17.8% | €1,602 | **23%** | Priority cross-sell — highest ROI, engages at ~2× base rate |
| 🔵 **Core Mainstream** | 49.0% | €1,761 | 11% | Largest, minimally-contacted pool — target for new acquisition |
| 🟠 **Over-Contacted / Fatigued** | 15.8% | €1,521 | 7% | Avg. 7.4 contacts, below-base response — cut outreach frequency |
| 🔴 **At-Risk / Low-Balance** | 17.4% | ~€3 | 6% | 41% carry an overdraft — exclude from upsell, route to financial wellness |

*(Overall base subscription rate: 11.7%)*

### Model selection

| Elbow method | Silhouette score |
|---|---|
| ![Elbow plot](outputs/elbow_plot.png) | ![Silhouette plot](outputs/silhouette_plot.png) |

### Segments

The clusters occupy distinct regions of recency × balance space — confirming they are
behaviourally, not arbitrarily, distinct:

![Cluster scatter](outputs/cluster_scatter.png)

| Segment sizes | Response rate by segment |
|---|---|
| ![Segment sizes](outputs/segment_sizes.png) | ![Response rate](outputs/subscribe_rate_by_segment.png) |

---

## 5. Key Insights

- **The priority segment responds at ~2× the base rate** — concentrating cross-sell spend here
  materially improves campaign ROI versus untargeted outreach.
- **~16% of customers are being over-contacted** (7.4 contacts on average) yet respond *below*
  the base rate — a clear signal to reduce touchpoints and reallocate budget.
- **~17% of the base is financially vulnerable** (near-zero balance, 41% overdraft rate) —
  these customers should be protected, not upsold.

---

## 6. Repository Structure

```
customer-segmentation-analytics/
├── segmentation_analysis.py     # Full, reproducible pipeline
├── requirements.txt             # Python dependencies
├── data/
│   └── README.md                # How to download the dataset
├── outputs/                     # Generated charts + summary tables
│   ├── cluster_scatter.png
│   ├── elbow_plot.png
│   ├── silhouette_plot.png
│   ├── segment_sizes.png
│   ├── subscribe_rate_by_segment.png
│   ├── segment_profile.csv      # Per-segment profile table
│   └── summary.json             # Machine-readable run summary
└── README.md
```

---

## 7. How to Run

```bash
# 1. Clone and enter the repo
git clone https://github.com/unnatisinhaa/customer-segmentation-analytics.git
cd customer-segmentation-analytics

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset (see data/README.md) into data/bank-full.csv

# 4. Run the pipeline
python segmentation_analysis.py
```

The script regenerates every chart in `outputs/` and prints a JSON summary of all segments.

---

## 8. Limitations & Future Work

- RFM is **adapted** from campaign-contact fields, not true transaction data; on a real
  transaction ledger the same pipeline would use actual purchase recency/frequency/spend.
- `k = 4` was chosen for business interpretability; a higher `k` could surface finer sub-segments.
- **Next steps:** attach each segment to a recommended product (cross-sell mapping), add a
  propensity-to-subscribe model per segment, and wire the segment profiles into a live
  Power BI / Tableau dashboard for campaign teams.

---

## Author

**Unnati Sinha** · [LinkedIn](https://www.linkedin.com/in/unnati-sinha-873532330/) · [GitHub](https://github.com/unnatisinhaa)

*Data: UCI Machine Learning Repository — Bank Marketing (Moro, Cortez & Rita, 2014).*
