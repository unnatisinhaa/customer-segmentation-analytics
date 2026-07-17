"""
Customer Segmentation for Targeting & Retention
Dataset: UCI Bank Marketing (bank-full.csv, 45,211 customers)
Source: https://archive.ics.uci.edu/dataset/222/bank+marketing

Approach: Adapted RFM (Recency-Frequency-Monetary) segmentation.
The Bank Marketing dataset is not raw transaction-level data, so RFM
dimensions are proxied from the available campaign-contact fields, which is
a standard, defensible adaptation for behavioural segmentation on this dataset:

    Recency   -> pdays  (days since the customer was last contacted in a
                 previous campaign; 999 = never contacted -> capped/recoded)
    Frequency -> campaign + previous (total number of contacts made to the
                 customer, this campaign + all previous campaigns)
    Monetary  -> balance (average yearly account balance in EUR)

Output: cleaned dataset, RFM table, cluster assignments, segment profile
summary, and PNG charts used in the dashboard.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

# Deliberate report palette (matches the portfolio dashboard design system)
TEAL = "#0E7C7B"     # neutral accent / core segment
COPPER = "#C2751D"   # caution / fatigued
GREEN = "#3B9B6F"    # good / high-value responsive
RED = "#C0533F"      # risk / vulnerable
INK = "#1B1F27"
PAPER = "#F3F4F1"
GRID = "#D8DCE1"

SEGMENT_COLORS = {
    "High-Value Responsive (Priority Cross-Sell)": GREEN,
    "Core Mainstream (Untapped Potential)": TEAL,
    "Over-Contacted / Fatigued (Reduce Touchpoints)": COPPER,
    "At-Risk / Low-Balance (Financial Vulnerability)": RED,
}

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK,
})
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "bank-full.csv")
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load & clean
# ---------------------------------------------------------------
df = pd.read_csv(DATA, sep=";")
df.columns = [c.strip('"') for c in df.columns]
for c in df.select_dtypes(include="object").columns:
    df[c] = df[c].str.strip('"')

n_raw = len(df)

# Remove duplicate customer rows (dataset has no unique ID; treat identical
# rows across all fields as duplicate records)
df = df.drop_duplicates().reset_index(drop=True)
n_dedup = len(df)

# pdays = -1/999 means "never previously contacted" -> recode to a large
# recency value (i.e., "not recently engaged") rather than a negative number
df["recency_days"] = df["pdays"].replace(-1, 999)
df["recency_days"] = df["recency_days"].clip(upper=999)

# Frequency = total touches (this campaign + previous campaigns)
df["frequency"] = df["campaign"] + df["previous"]

# Monetary = account balance, floor negative balances at 0 for RFM scoring
# (negative balance = overdraft, kept separately as a risk flag)
df["overdraft_flag"] = (df["balance"] < 0).astype(int)
df["monetary"] = df["balance"].clip(lower=0)

rfm = df[["age", "job", "marital", "education", "housing", "loan",
          "recency_days", "frequency", "monetary", "overdraft_flag", "y"]].copy()

# ---------------------------------------------------------------
# 2. RFM scoring (quintiles) -- classic 1-5 scoring, 5 = best
# ---------------------------------------------------------------
rfm["R_score"] = pd.qcut(rfm["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]

# ---------------------------------------------------------------
# 3. K-means clustering on standardized R, F, M
# ---------------------------------------------------------------
X = rfm[["recency_days", "frequency", "monetary"]].copy()
# log-transform monetary/frequency to tame skew before scaling
X["frequency"] = np.log1p(X["frequency"])
X["monetary"] = np.log1p(X["monetary"])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow + silhouette to choose k
inertias, sil_scores = [], []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels, sample_size=10000, random_state=42))

best_k = list(K_range)[int(np.argmax(sil_scores))]

plt.figure(figsize=(7, 4.5))
plt.plot(list(K_range), inertias, marker="o", color=TEAL, linewidth=2, markersize=6)
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method for Optimal k")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "elbow_plot.png"), dpi=150)
plt.close()

plt.figure(figsize=(7, 4.5))
plt.plot(list(K_range), sil_scores, marker="o", color=COPPER, linewidth=2, markersize=6)
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette Score by k")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "silhouette_plot.png"), dpi=150)
plt.close()

# Final model
final_k = 4 if best_k < 3 else min(best_k, 5)  # keep segments business-interpretable (4-5)
kmeans = KMeans(n_clusters=final_k, random_state=42, n_init=10)
rfm["cluster"] = kmeans.fit_predict(X_scaled)
final_sil = silhouette_score(X_scaled, rfm["cluster"], sample_size=10000, random_state=42)

# ---------------------------------------------------------------
# 4. Segment profiling
# ---------------------------------------------------------------
profile = rfm.groupby("cluster").agg(
    customers=("cluster", "size"),
    avg_recency_days=("recency_days", "mean"),
    avg_frequency=("frequency", "mean"),
    avg_balance=("monetary", "mean"),
    subscribe_rate=("y", lambda s: (s == "yes").mean()),
    overdraft_rate=("overdraft_flag", "mean"),
    avg_age=("age", "mean"),
).round(2)
profile["pct_of_base"] = (profile["customers"] / len(rfm) * 100).round(1)
profile = profile.sort_values("avg_balance", ascending=False)

# Rank clusters by a simple composite value score to assign business labels
profile["value_rank"] = profile["avg_balance"].rank(ascending=False)

med_balance = profile["avg_balance"].median()
med_subscribe = profile["subscribe_rate"].median()
mean_frequency = profile["avg_frequency"].mean()

def label_segment(row):
    # Overdraft-heavy, near-zero balance -> financially vulnerable, not a
    # cross-sell target; needs a different (protective) treatment
    if row["overdraft_rate"] >= 0.20:
        return "At-Risk / Low-Balance (Financial Vulnerability)"
    # High contact frequency but below-median response -> diminishing
    # returns from repeated outreach
    if row["avg_frequency"] >= mean_frequency and row["subscribe_rate"] < med_subscribe:
        return "Over-Contacted / Fatigued (Reduce Touchpoints)"
    # Above-median balance and meaningfully above-median response -> best
    # ROI segment for active targeting
    if row["avg_balance"] >= med_balance and row["subscribe_rate"] >= med_subscribe * 1.3:
        return "High-Value Responsive (Priority Cross-Sell)"
    return "Core Mainstream (Untapped Potential)"

profile["segment_label"] = profile.apply(label_segment, axis=1)
profile.to_csv(os.path.join(OUT, "segment_profile.csv"))

# ---------------------------------------------------------------
# 5. Visualizations for dashboard (colored by business segment meaning,
#    not arbitrary cluster id, so the chart legend reads like a business
#    report rather than a generic ML plot)
# ---------------------------------------------------------------
cluster_to_label = profile["segment_label"].to_dict()
cluster_to_color = {c: SEGMENT_COLORS[lbl] for c, lbl in cluster_to_label.items()}

# Cluster scatter (Recency vs Monetary, sized by Frequency)
plt.figure(figsize=(7.8, 5.6))
for c in sorted(rfm["cluster"].unique()):
    sub = rfm[rfm["cluster"] == c]
    plt.scatter(sub["recency_days"], sub["monetary"], s=8, alpha=0.35,
                color=cluster_to_color[c], label=cluster_to_label[c])
plt.xlabel("Recency (days since last contact)")
plt.ylabel("Monetary (account balance, EUR)")
plt.yscale("symlog")
plt.title("Customer Segments: Recency vs Monetary Value")
plt.legend(markerscale=3, fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "cluster_scatter.png"), dpi=150)
plt.close()

# Segment size bar chart
plt.figure(figsize=(7.5, 4.6))
order = profile.index
bar_colors = [cluster_to_color[i] for i in order]
labels_short = [cluster_to_label[i].split(" (")[0] for i in order]
plt.bar(labels_short, profile["customers"], color=bar_colors)
plt.ylabel("Number of customers")
plt.title("Customer Count by Segment")
plt.xticks(rotation=12, ha="right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "segment_sizes.png"), dpi=150)
plt.close()

# Subscribe rate by segment (targeting priority)
plt.figure(figsize=(7.5, 4.6))
plt.bar(labels_short, profile["subscribe_rate"] * 100, color=bar_colors)
plt.axhline((rfm["y"] == "yes").mean() * 100, color=INK, linestyle="--", linewidth=1,
            label="Overall base rate")
plt.ylabel("Term deposit subscription rate (%)")
plt.title("Campaign Response Rate by Segment")
plt.xticks(rotation=12, ha="right", fontsize=9)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "subscribe_rate_by_segment.png"), dpi=150)
plt.close()

# ---------------------------------------------------------------
# 6. Save summary stats for the dashboard (JSON)
# ---------------------------------------------------------------
summary = {
    "n_raw_records": int(n_raw),
    "n_after_dedup": int(n_dedup),
    "n_customers": int(len(rfm)),
    "n_features_engineered": 6,
    "chosen_k": int(final_k),
    "silhouette_score": round(float(final_sil), 3),
    "overall_subscribe_rate": round(float((rfm["y"] == "yes").mean()) * 100, 2),
    "overall_overdraft_rate": round(float(rfm["overdraft_flag"].mean()) * 100, 2),
    "segments": json.loads(profile.reset_index().to_json(orient="records")),
}
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("\nDone. Outputs written to:", OUT)
