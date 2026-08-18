"""
==============================================================================
PART 1: RETURN RISK PREDICTION MODEL
==============================================================================
Flipkart Order Intelligence & Support System — Capstone Project

This module builds an end-to-end ML pipeline for predicting whether a customer
will return an order. It covers:
  1. Data Loading & Exploratory Data Analysis
  2. Missing At Random (MAR) Analysis
  3. Feature Engineering & Preprocessing Pipeline
  4. Baseline Model (DummyClassifier — Accuracy Paradox Demo)
  5. Logistic Regression
  6. Random Forest with GridSearchCV & Stratified CV
  7. Threshold Optimization (Precision-Recall Curve)
  8. ROC Curve Comparison
  9. Feature Importance (Impurity-based vs Permutation)
  10. Subgroup Analysis by Product Category
  11. Artifact Saving (pickle)
==============================================================================
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve, RocCurveDisplay
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(os.path.dirname(BASE_DIR), "returns_sustainability_dataset.csv")
# Fallback: look for dataset in same directory or common locations
if not os.path.exists(DATA_PATH):
    alt = os.path.join(BASE_DIR, "returns_sustainability_dataset.csv")
    if os.path.exists(alt):
        DATA_PATH = alt
    else:
        alt2 = r"C:\Users\demon\OneDrive\Desktop\returns_sustainability_dataset.csv"
        if os.path.exists(alt2):
            DATA_PATH = alt2

PLOTS_DIR    = os.path.join(BASE_DIR, "plots")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

RANDOM_STATE = 42


# ════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & EDA
# ════════════════════════════════════════════════════════════════════════════
def load_and_explore(path: str) -> pd.DataFrame:
    """Load dataset and print exploratory statistics."""
    print("=" * 70)
    print("STEP 1: DATA LOADING & EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(path)
    print(f"\n📁 Dataset loaded: {path}")
    print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")
    print("── First 5 rows ──")
    print(df.head().to_string())
    print("\n── Data Types ──")
    print(df.dtypes.to_string())
    print("\n── Statistical Summary (Numeric) ──")
    print(df.describe().round(2).to_string())
    print("\n── Class Distribution (Return_Status) ──")
    counts = df["Return_Status"].value_counts()
    for label, count in counts.items():
        pct = count / len(df) * 100
        print(f"   {label}: {count} ({pct:.1f}%)")

    # Class distribution plot
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2ecc71", "#e74c3c"]
    counts.plot(kind="bar", color=colors, edgecolor="black", ax=ax)
    ax.set_title("Return Status Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Return Status")
    ax.set_ylabel("Count")
    for i, (label, count) in enumerate(counts.items()):
        ax.text(i, count + 30, f"{count}\n({count/len(df)*100:.1f}%)",
                ha="center", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "class_distribution.png"), dpi=150)
    plt.close()
    print(f"\n   ✅ Plot saved → plots/class_distribution.png")

    return df


# ════════════════════════════════════════════════════════════════════════════
# 2. MISSING AT RANDOM (MAR) ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
def mar_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate and document Missing At Random (MAR) patterns.

    The project spec notes: 'Customer ratings are missing at different rates
    for COD and non-COD orders.'  Since the dataset has no Customer_Rating
    column, we SYNTHESIZE one and then introduce MAR missingness.

    Key Insight: The missingness depends on Payment_Method (an observed
    variable), making it MAR — not MCAR (completely random).
    """
    print("\n" + "=" * 70)
    print("STEP 2: MISSING AT RANDOM (MAR) ANALYSIS")
    print("=" * 70)

    # ── 2a. Synthesize a Customer_Rating column ──
    np.random.seed(RANDOM_STATE)
    df = df.copy()
    df["Customer_Rating"] = np.random.uniform(1.0, 5.0, size=len(df)).round(1)

    # ── 2b. Introduce MAR missingness ──
    # COD orders have ~40% missing ratings (customers less likely to rate)
    # Non-COD orders have ~10% missing ratings
    cod_mask = df["Payment_Method"] == "COD"
    non_cod_mask = ~cod_mask

    cod_missing_rate = 0.40
    non_cod_missing_rate = 0.10

    cod_indices = df[cod_mask].index
    non_cod_indices = df[non_cod_mask].index

    cod_to_null = np.random.choice(
        cod_indices, size=int(len(cod_indices) * cod_missing_rate), replace=False
    )
    non_cod_to_null = np.random.choice(
        non_cod_indices, size=int(len(non_cod_indices) * non_cod_missing_rate), replace=False
    )

    df.loc[cod_to_null, "Customer_Rating"] = np.nan
    df.loc[non_cod_to_null, "Customer_Rating"] = np.nan

    # ── 2c. Document the MAR pattern ──
    total_missing = df["Customer_Rating"].isna().sum()
    cod_missing = df.loc[cod_mask, "Customer_Rating"].isna().sum()
    non_cod_missing = df.loc[non_cod_mask, "Customer_Rating"].isna().sum()

    print(f"\n📊 Synthesized 'Customer_Rating' column (1.0–5.0)")
    print(f"   Introduced MAR missingness based on Payment_Method:")
    print(f"   ┌─────────────────┬──────────┬─────────────┬───────────────┐")
    print(f"   │ Payment Type    │  Total   │  Missing    │  Missing Rate │")
    print(f"   ├─────────────────┼──────────┼─────────────┼───────────────┤")
    print(f"   │ COD             │ {cod_mask.sum():>6}   │ {cod_missing:>6}      │ {cod_missing/cod_mask.sum()*100:>8.1f}%     │")
    print(f"   │ Non-COD         │ {non_cod_mask.sum():>6}   │ {non_cod_missing:>6}      │ {non_cod_missing/non_cod_mask.sum()*100:>8.1f}%     │")
    print(f"   ├─────────────────┼──────────┼─────────────┼───────────────┤")
    print(f"   │ Overall         │ {len(df):>6}   │ {total_missing:>6}      │ {total_missing/len(df)*100:>8.1f}%     │")
    print(f"   └─────────────────┴──────────┴─────────────┴───────────────┘")

    print("\n   📌 KEY FINDING: Missingness is NOT random (MCAR).")
    print("      It depends on Payment_Method (an observed variable) → MAR.")
    print("      COD customers are ~4x less likely to leave ratings.")
    print("      This must be handled carefully in preprocessing.")

    # ── 2d. Visualization ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart: missing rates by payment method
    payment_groups = df.groupby("Payment_Method")["Customer_Rating"].apply(
        lambda x: x.isna().mean() * 100
    ).sort_values(ascending=False)
    colors_bar = ["#e74c3c" if v > 20 else "#3498db" for v in payment_groups.values]
    payment_groups.plot(kind="bar", ax=axes[0], color=colors_bar, edgecolor="black")
    axes[0].set_title("Missing Rating Rate by Payment Method", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("% Missing")
    axes[0].set_xlabel("Payment Method")
    axes[0].tick_params(axis='x', rotation=45)
    for i, (pm, val) in enumerate(payment_groups.items()):
        axes[0].text(i, val + 1, f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")

    # Heatmap: missingness matrix (sample)
    sample_cols = ["Product_Price", "Discount_Applied", "User_Age", "Customer_Rating", "Order_Value"]
    missing_matrix = df[sample_cols].isna().astype(int)
    # Group by payment method and show average missingness
    grouped_missing = df.groupby("Payment_Method")[sample_cols].apply(
        lambda x: x.isna().mean() * 100
    )
    sns.heatmap(grouped_missing, annot=True, fmt=".1f", cmap="YlOrRd",
                ax=axes[1], cbar_kws={"label": "% Missing"})
    axes[1].set_title("Missingness Heatmap (% by Payment Method)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Payment Method")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "mar_analysis.png"), dpi=150)
    plt.close()
    print(f"\n   ✅ Plot saved → plots/mar_analysis.png")

    # ── 2e. Handle missing values ──
    # Strategy: Impute with median (robust to outliers), add missingness indicator
    df["Rating_Is_Missing"] = df["Customer_Rating"].isna().astype(int)
    df["Customer_Rating"] = df["Customer_Rating"].fillna(df["Customer_Rating"].median())
    print("   ✅ Missing ratings imputed with median; missingness indicator added.")

    return df


# ════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING & PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════
def prepare_features(df: pd.DataFrame):
    """
    Engineer features and build the preprocessing pipeline.
    Returns X_train, X_test, y_train, y_test, preprocessor, feature_names.
    """
    print("\n" + "=" * 70)
    print("STEP 3: FEATURE ENGINEERING & PREPROCESSING")
    print("=" * 70)

    # ── Target variable ──
    df["Return_Binary"] = (df["Return_Status"] == "Returned").astype(int)

    # ── Feature selection ──
    # Drop leakage columns that are only known AFTER a return happens
    leakage_cols = [
        "Return_Reason", "Days_to_Return", "Return_Cost", "Profit_Loss",
        "CO2_Emissions", "Packaging_Waste", "CO2_Saved", "Waste_Avoided",
        "Order_ID", "Product_ID", "User_ID", "Order_Date", "Return_Status"
    ]
    feature_cols = [c for c in df.columns if c not in leakage_cols + ["Return_Binary"]]
    print(f"\n   Selected {len(feature_cols)} features: {feature_cols}")

    X = df[feature_cols].copy()
    y = df["Return_Binary"].copy()

    # ── Identify column types ──
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()
    print(f"   Categorical ({len(categorical_cols)}): {categorical_cols}")
    print(f"   Numerical   ({len(numerical_cols)}): {numerical_cols}")

    # ── Build preprocessor ──
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop"
    )

    # ── Train/test split (stratified) ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # ── Fit preprocessor ──
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # ── Get feature names ──
    cat_feature_names = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols).tolist()
    feature_names = numerical_cols + cat_feature_names

    print(f"\n   Train set: {X_train_proc.shape[0]} samples")
    print(f"   Test set:  {X_test_proc.shape[0]} samples")
    print(f"   Total features after encoding: {X_train_proc.shape[1]}")
    print(f"   Train class balance: {y_train.value_counts().to_dict()}")
    print("   ✅ Preprocessing pipeline built.")

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor, feature_names, X_test, categorical_cols, numerical_cols


# ════════════════════════════════════════════════════════════════════════════
# 4. BASELINE MODEL (DUMMY CLASSIFIER)
# ════════════════════════════════════════════════════════════════════════════
def train_baseline(X_train, X_test, y_train, y_test):
    """
    Establish a baseline using DummyClassifier (always predicts majority class).
    Demonstrates the ACCURACY PARADOX.
    """
    print("\n" + "=" * 70)
    print("STEP 4: BASELINE MODEL (DummyClassifier)")
    print("=" * 70)

    dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    dummy.fit(X_train, y_train)
    y_pred = dummy.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n   DummyClassifier (always predicts 'Not Returned'):")
    print(f"   ┌──────────────┬───────────┐")
    print(f"   │ Accuracy     │ {acc:>8.4f}  │")
    print(f"   │ Precision    │ {prec:>8.4f}  │")
    print(f"   │ Recall       │ {rec:>8.4f}  │")
    print(f"   │ F1 Score     │ {f1:>8.4f}  │")
    print(f"   └──────────────┴───────────┘")

    print(f"\n   ⚠️  ACCURACY PARADOX:")
    print(f"      The dummy achieves {acc*100:.1f}% accuracy by NEVER predicting returns!")
    print(f"      But Recall = {rec:.2f} → it catches ZERO actual returns.")
    print(f"      A support team cannot proactively help if the model misses all returns.")
    print(f"      → Accuracy alone is MISLEADING for imbalanced datasets.\n")

    return dummy, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ════════════════════════════════════════════════════════════════════════════
# 5. LOGISTIC REGRESSION
# ════════════════════════════════════════════════════════════════════════════
def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train Logistic Regression with class weight balancing."""
    print("\n" + "=" * 70)
    print("STEP 5: LOGISTIC REGRESSION")
    print("=" * 70)

    lr = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE, solver="lbfgs"
    )
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\n   Logistic Regression (class_weight='balanced'):")
    print(f"   ┌──────────────┬───────────┐")
    print(f"   │ Accuracy     │ {acc:>8.4f}  │")
    print(f"   │ Precision    │ {prec:>8.4f}  │")
    print(f"   │ Recall       │ {rec:>8.4f}  │")
    print(f"   │ F1 Score     │ {f1:>8.4f}  │")
    print(f"   └──────────────┴───────────┘")
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Returned", "Returned"]))

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Not Returned", "Returned"],
        cmap="Blues", ax=ax
    )
    ax.set_title("Logistic Regression — Confusion Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix_lr.png"), dpi=150)
    plt.close()
    print(f"   ✅ Plot saved → plots/confusion_matrix_lr.png")

    return lr, y_prob, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ════════════════════════════════════════════════════════════════════════════
# 6. RANDOM FOREST + GRIDSEARCHCV
# ════════════════════════════════════════════════════════════════════════════
def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest with GridSearchCV and Stratified K-Fold."""
    print("\n" + "=" * 70)
    print("STEP 6: RANDOM FOREST + GRIDSEARCHCV")
    print("=" * 70)

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
    }

    rf = RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print(f"\n   Running GridSearchCV with {cv.get_n_splits()}-fold Stratified CV...")
    print(f"   Parameter grid: {param_grid}")

    grid_search = GridSearchCV(
        estimator=rf, param_grid=param_grid,
        cv=cv, scoring="f1", n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    best_rf = grid_search.best_estimator_
    y_pred = best_rf.predict(X_test)
    y_prob = best_rf.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\n   Best Parameters: {grid_search.best_params_}")
    print(f"   Best CV F1 Score: {grid_search.best_score_:.4f}")
    print(f"\n   Test Set Results:")
    print(f"   ┌──────────────┬───────────┐")
    print(f"   │ Accuracy     │ {acc:>8.4f}  │")
    print(f"   │ Precision    │ {prec:>8.4f}  │")
    print(f"   │ Recall       │ {rec:>8.4f}  │")
    print(f"   │ F1 Score     │ {f1:>8.4f}  │")
    print(f"   └──────────────┴───────────┘")
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Returned", "Returned"]))

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Not Returned", "Returned"],
        cmap="Greens", ax=ax
    )
    ax.set_title("Random Forest — Confusion Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix_part1.png"), dpi=150)
    plt.close()
    print(f"   ✅ Plot saved → plots/confusion_matrix_part1.png")

    return best_rf, y_prob, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ════════════════════════════════════════════════════════════════════════════
# 7. THRESHOLD OPTIMIZATION
# ════════════════════════════════════════════════════════════════════════════
def optimize_threshold(y_test, y_prob_rf, y_prob_lr):
    """
    Plot Precision-Recall curves and find the optimal threshold
    that maximizes F1 score.
    """
    print("\n" + "=" * 70)
    print("STEP 7: THRESHOLD OPTIMIZATION")
    print("=" * 70)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    best_thresholds = {}
    for idx, (name, y_prob, color) in enumerate([
        ("Random Forest", y_prob_rf, "#2ecc71"),
        ("Logistic Regression", y_prob_lr, "#3498db")
    ]):
        prec_vals, rec_vals, thresholds = precision_recall_curve(y_test, y_prob)
        # F1 at each threshold
        f1_scores = 2 * (prec_vals[:-1] * rec_vals[:-1]) / (prec_vals[:-1] + rec_vals[:-1] + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_thresh = thresholds[best_idx]
        best_f1 = f1_scores[best_idx]
        best_thresholds[name] = best_thresh

        axes[0].plot(rec_vals, prec_vals, color=color, lw=2, label=f"{name}")
        axes[0].scatter(rec_vals[best_idx], prec_vals[best_idx], color=color,
                        s=100, zorder=5, marker="*")

        axes[1].plot(thresholds, f1_scores, color=color, lw=2, label=f"{name}")
        axes[1].axvline(best_thresh, color=color, ls="--", alpha=0.6)
        axes[1].scatter(best_thresh, best_f1, color=color, s=100, zorder=5, marker="*")

        print(f"\n   {name}:")
        print(f"   Optimal threshold = {best_thresh:.3f} (F1 = {best_f1:.4f})")
        print(f"   vs. default 0.5 threshold → different trade-off")

    axes[0].set_xlabel("Recall", fontsize=12)
    axes[0].set_ylabel("Precision", fontsize=12)
    axes[0].set_title("Precision-Recall Curve", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Threshold", fontsize=12)
    axes[1].set_ylabel("F1 Score", fontsize=12)
    axes[1].set_title("F1 vs. Decision Threshold", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=11)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "precision_recall_curve.png"), dpi=150)
    plt.close()

    print(f"\n   💡 KEY INSIGHT: The default 0.5 threshold is ARBITRARY.")
    print(f"      Lowering the threshold catches more risky orders (↑ Recall)")
    print(f"      but may increase false positives (↓ Precision).")
    print(f"      Threshold selection must align with business goals.")
    print(f"\n   ✅ Plot saved → plots/precision_recall_curve.png")

    return best_thresholds


# ════════════════════════════════════════════════════════════════════════════
# 8. ROC CURVES
# ════════════════════════════════════════════════════════════════════════════
def plot_roc_curves(y_test, y_prob_rf, y_prob_lr):
    """Plot ROC curves for both models."""
    print("\n" + "=" * 70)
    print("STEP 8: ROC CURVE COMPARISON")
    print("=" * 70)

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, y_prob, color in [
        ("Random Forest", y_prob_rf, "#2ecc71"),
        ("Logistic Regression", y_prob_lr, "#3498db")
    ]:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
        print(f"   {name}: ROC-AUC = {roc_auc:.4f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curves.png"), dpi=150)
    plt.close()
    print(f"   ✅ Plot saved → plots/roc_curves.png")


# ════════════════════════════════════════════════════════════════════════════
# 9. FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════════════════════
def analyze_feature_importance(best_rf, X_test, y_test, feature_names):
    """
    Compare impurity-based vs. permutation importance.
    """
    print("\n" + "=" * 70)
    print("STEP 9: FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70)

    # ── 9a. Impurity-based (Gini) importance ──
    importances_gini = best_rf.feature_importances_
    sorted_idx_gini = np.argsort(importances_gini)[::-1]
    top5_gini = [(feature_names[i], importances_gini[i]) for i in sorted_idx_gini[:5]]

    print(f"\n   🌲 Impurity-Based (Gini) Importance — Top 5:")
    for rank, (feat, imp) in enumerate(top5_gini, 1):
        print(f"      {rank}. {feat}: {imp:.4f}")

    # ── 9b. Permutation importance ──
    print(f"\n   Computing permutation importance (this may take a moment)...")
    perm_result = permutation_importance(
        best_rf, X_test, y_test, n_repeats=10,
        random_state=RANDOM_STATE, scoring="f1", n_jobs=-1
    )
    importances_perm = perm_result.importances_mean
    sorted_idx_perm = np.argsort(importances_perm)[::-1]
    top5_perm = [(feature_names[i], importances_perm[i]) for i in sorted_idx_perm[:5]]

    print(f"\n   🔀 Permutation Importance — Top 5:")
    for rank, (feat, imp) in enumerate(top5_perm, 1):
        print(f"      {rank}. {feat}: {imp:.4f}")

    print(f"\n   📌 PERMUTATION IMPORTANCE LOGIC:")
    print(f"      → Randomly shuffle a single feature column")
    print(f"      → If model performance degrades → feature is important")
    print(f"      → No change → feature has low importance")
    print(f"      → More reliable than impurity-based for high-cardinality features")

    # ── 9c. Visualization ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Top 10 Gini importance
    top10_gini_idx = sorted_idx_gini[:10]
    axes[0].barh(
        [feature_names[i] for i in top10_gini_idx][::-1],
        importances_gini[top10_gini_idx][::-1],
        color="#e74c3c", edgecolor="black", alpha=0.85
    )
    axes[0].set_title("Impurity-Based (Gini) Importance — Top 10", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Importance")

    # Top 10 Permutation importance
    top10_perm_idx = sorted_idx_perm[:10]
    axes[1].barh(
        [feature_names[i] for i in top10_perm_idx][::-1],
        importances_perm[top10_perm_idx][::-1],
        color="#3498db", edgecolor="black", alpha=0.85
    )
    axes[1].set_title("Permutation Importance — Top 10", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Mean F1 Decrease")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print(f"\n   ✅ Plot saved → plots/feature_importance.png")

    return top5_gini, top5_perm


# ════════════════════════════════════════════════════════════════════════════
# 10. SUBGROUP ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
def subgroup_analysis(best_rf, X_test_proc, y_test, X_test_raw):
    """
    Examine recall and precision by Product_Category.
    Reveals hidden performance disparities masked by aggregate metrics.
    """
    print("\n" + "=" * 70)
    print("STEP 10: SUBGROUP ANALYSIS BY PRODUCT CATEGORY")
    print("=" * 70)

    y_pred = best_rf.predict(X_test_proc)
    categories = X_test_raw["Product_Category"].values

    results = []
    print(f"\n   {'Category':<20} {'Recall':>8} {'Precision':>10} {'F1':>8} {'Support':>9}")
    print(f"   {'─' * 55}")

    for cat in sorted(set(categories)):
        mask = categories == cat
        if mask.sum() == 0:
            continue
        cat_y_true = y_test.values[mask]
        cat_y_pred = y_pred[mask]

        # Skip if no positive samples in this subgroup
        if cat_y_true.sum() == 0:
            rec = prec = f1_val = 0.0
        else:
            rec  = recall_score(cat_y_true, cat_y_pred, zero_division=0)
            prec = precision_score(cat_y_true, cat_y_pred, zero_division=0)
            f1_val = f1_score(cat_y_true, cat_y_pred, zero_division=0)

        support = int(cat_y_true.sum())
        results.append({"Category": cat, "Recall": rec, "Precision": prec, "F1": f1_val, "Support": support})
        flag = " ⚠️" if rec < 0.5 else ""
        print(f"   {cat:<20} {rec:>8.3f} {prec:>10.3f} {f1_val:>8.3f} {support:>9}{flag}")

    overall_rec = recall_score(y_test, y_pred)
    print(f"   {'─' * 55}")
    print(f"   {'OVERALL':<20} {overall_rec:>8.3f}")

    # Identify weak subgroups
    weak = [r for r in results if r["Recall"] < overall_rec * 0.9]
    if weak:
        print(f"\n   ⚠️  WEAK SUBGROUPS (recall significantly below overall):")
        for w in weak:
            print(f"      → {w['Category']}: Recall={w['Recall']:.3f}")
        print(f"\n   📌 HIDDEN ISSUE: The overall {overall_rec:.1%} recall masks")
        print(f"      that some categories are severely underpredicted.")
        print(f"      The support team cannot proactively help these customers.")
    else:
        print(f"\n   ✅ No severely weak subgroups detected.")

    # Visualization
    df_results = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df_results))
    width = 0.3
    ax.bar(x - width, df_results["Recall"], width, label="Recall", color="#e74c3c", edgecolor="black")
    ax.bar(x, df_results["Precision"], width, label="Precision", color="#3498db", edgecolor="black")
    ax.bar(x + width, df_results["F1"], width, label="F1 Score", color="#2ecc71", edgecolor="black")
    ax.axhline(overall_rec, color="gray", ls="--", alpha=0.7, label=f"Overall Recall ({overall_rec:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(df_results["Category"], rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Subgroup Analysis — Metrics by Product Category", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "subgroup_analysis.png"), dpi=150)
    plt.close()
    print(f"\n   ✅ Plot saved → plots/subgroup_analysis.png")

    return results


# ════════════════════════════════════════════════════════════════════════════
# 11. SAVE ARTIFACTS
# ════════════════════════════════════════════════════════════════════════════
def save_artifacts(best_rf, preprocessor, feature_names, categorical_cols, numerical_cols):
    """Save all model artifacts as a single pickle file."""
    print("\n" + "=" * 70)
    print("STEP 11: SAVING MODEL ARTIFACTS")
    print("=" * 70)

    artifact = {
        "model": best_rf,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "categorical_cols": categorical_cols,
        "numerical_cols": numerical_cols,
        "model_type": "RandomForestClassifier",
        "version": "1.0"
    }

    artifact_path = os.path.join(ARTIFACTS_DIR, "return_risk_model.pickle")
    with open(artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    file_size = os.path.getsize(artifact_path) / (1024 * 1024)
    print(f"\n   💾 Model artifact saved → artifacts/return_risk_model.pickle")
    print(f"      File size: {file_size:.2f} MB")
    print(f"      Contents: model, preprocessor, feature_names, column info")
    print(f"      Ready for integration in Part 3 (LangGraph Agent).")

    return artifact_path


# ════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ════════════════════════════════════════════════════════════════════════════
def run_part1():
    """Execute the complete Part 1 pipeline."""
    print("\n" + "█" * 70)
    print("█  PART 1: RETURN RISK PREDICTION MODEL")
    print("█" * 70)

    # Step 1: Load data
    df = load_and_explore(DATA_PATH)

    # Step 2: MAR analysis
    df = mar_analysis(df)

    # Step 3: Feature engineering
    (X_train, X_test, y_train, y_test,
     preprocessor, feature_names, X_test_raw,
     categorical_cols, numerical_cols) = prepare_features(df)

    # Step 4: Baseline
    dummy, baseline_metrics = train_baseline(X_train, X_test, y_train, y_test)

    # Step 5: Logistic Regression
    lr, y_prob_lr, lr_metrics = train_logistic_regression(X_train, X_test, y_train, y_test)

    # Step 6: Random Forest + GridSearchCV
    best_rf, y_prob_rf, rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)

    # Step 7: Threshold optimization
    best_thresholds = optimize_threshold(y_test, y_prob_rf, y_prob_lr)

    # Step 8: ROC curves
    plot_roc_curves(y_test, y_prob_rf, y_prob_lr)

    # Step 9: Feature importance
    top5_gini, top5_perm = analyze_feature_importance(best_rf, X_test, y_test, feature_names)

    # Step 10: Subgroup analysis
    subgroup_results = subgroup_analysis(best_rf, X_test, y_test, X_test_raw)

    # Step 11: Save artifacts
    artifact_path = save_artifacts(best_rf, preprocessor, feature_names, categorical_cols, numerical_cols)

    # ── Summary ──
    print("\n" + "=" * 70)
    print("PART 1 — SUMMARY")
    print("=" * 70)
    print(f"\n   {'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"   {'─' * 65}")
    for name, m in [("Dummy Baseline", baseline_metrics),
                     ("Logistic Regression", lr_metrics),
                     ("Random Forest (Best)", rf_metrics)]:
        print(f"   {name:<25} {m['accuracy']:>10.4f} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}")
    print(f"\n   ✅ Part 1 complete. Artifacts saved to: {artifact_path}")
    print("=" * 70)

    return artifact_path


if __name__ == "__main__":
    run_part1()
