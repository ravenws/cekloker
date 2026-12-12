import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.core import (  # noqa: E402
    CAT_COLS,
    CAUTION_RECALL,
    NUM_COLS,
    RANDOM_STATE,
    choose_risk_thresholds,
    evaluate_predictions,
    get_risk_tier,
    group_train_test_split,
    make_groups,
    sme_fairness_audit,
    threshold_max_f1,
)

OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
SERVED_MODEL = "Logistic Regression"
LOGREG_C = 8.0
TRADEOFF_TARGETS = [0.95, 0.90, 0.85, 0.80, 0.75]


def build_preprocessor(char_ngrams: bool = False) -> ColumnTransformer:
    """Word TF-IDF (+ optional character n-grams), metadata flags and one-hot categories.

    Settings come from src/experiments.py (candidate G, picked on train-only group CV).
    The word block must stay first and be named "text": core.explain_linear_text reads
    the first len(vocabulary) coefficients as the per-word weights.
    """
    blocks = [
        (
            "text",
            TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            "combined_text",
        )
    ]
    if char_ngrams:
        blocks.append(
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), max_features=40000, min_df=3, sublinear_tf=True
                ),
                "combined_text",
            )
        )
    blocks += [("num", MinMaxScaler(), NUM_COLS), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)]
    return ColumnTransformer(blocks, sparse_threshold=0.3)


# Only the linear served model gets character n-grams; tree models and NB use the word block.
CHAR_NGRAM_MODELS = {"Logistic Regression"}


def make_pipeline(name: str, clf) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor(name in CHAR_NGRAM_MODELS)), ("classifier", clone(clf))])


def build_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=5000, class_weight="balanced", C=LOGREG_C, random_state=RANDOM_STATE
        ),
        "Multinomial NB": MultinomialNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
    }
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        print("lightgbm not installed: skipping LightGBM (pip install -r requirements-train.txt).")
    else:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.08,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    return models


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(OUTPUTS_DIR / "jobs_clean.csv", keep_default_na=False)
    for col in NUM_COLS + ["fraudulent"]:
        df[col] = df[col].astype(int)
    for col in CAT_COLS:
        df[col] = df[col].astype(str)
    return df


def out_of_fold_probs(clf, train_df: pd.DataFrame, name: str = SERVED_MODEL) -> tuple[np.ndarray, list[float]]:
    y = train_df["fraudulent"].values
    groups = make_groups(train_df)
    oof = np.zeros(len(train_df))
    fold_pr_auc = []
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, va_idx in cv.split(train_df, y, groups):
        pipe = make_pipeline(name, clf)
        pipe.fit(train_df.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict_proba(train_df.iloc[va_idx])[:, 1]
        fold_pr_auc.append(average_precision_score(y[va_idx], oof[va_idx]))
    return oof, fold_pr_auc


def save_confusion_matrix(y_true, y_prob, threshold: float, model_name: str, out_path: Path) -> None:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate (0)", "Fraudulent (1)"],
        yticklabels=["Legitimate (0)", "Fraudulent (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{model_name} @ threshold {threshold:.2f} (test set)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_top_features(lr_pipe: Pipeline, out_path: Path) -> None:
    pre = lr_pipe.named_steps["preprocessor"]
    coefs = lr_pipe.named_steps["classifier"].coef_[0]
    feat_df = pd.DataFrame({"Feature": pre.get_feature_names_out(), "Weight": coefs})
    # Character n-grams ("char__") are fragments like " fee" and read poorly; list words and metadata only.
    feat_df = feat_df[~feat_df["Feature"].str.startswith("char__")]
    feat_df["Clean_Feature"] = (
        feat_df["Feature"]
        .str.replace("text__", "", regex=False)
        .str.replace("num__", "meta: ", regex=False)
        .str.replace("cat__", "cat: ", regex=False)
    )
    top_red = feat_df.nlargest(20, "Weight").assign(Direction="Red Flag (Scam)")
    top_green = feat_df.nsmallest(20, "Weight").assign(Direction="Green Flag (Legit)")
    pd.concat([top_red, top_green], ignore_index=True)[["Clean_Feature", "Weight", "Direction"]].round(4).to_csv(
        out_path, index=False
    )


def tier_shares(y_true, scores, thresholds: dict) -> dict:
    tiers = np.array([get_risk_tier(s, thresholds) for s in scores])
    out = {}
    for label, name in [(0, "Legit"), (1, "Scam")]:
        for tier in ["Low Risk", "Caution", "High Risk"]:
            out[f"{name}_{tier.replace(' ', '_')}"] = round(float(np.mean(tiers[y_true == label] == tier)), 3)
    return out


def main() -> None:
    df = load_clean()
    train_df, test_df = group_train_test_split(df)
    y_train, y_test = train_df["fraudulent"].values, test_df["fraudulent"].values
    print(f"Train {len(train_df)} ({y_train.sum()} fraud) | Test {len(test_df)} ({y_test.sum()} fraud)")

    results, fitted, test_probs, oof_store = [], {}, {}, {}
    for name, clf in build_models().items():
        print(f"[{name}] {N_FOLDS}-fold group CV on train...")
        oof, fold_scores = out_of_fold_probs(clf, train_df, name)
        threshold = threshold_max_f1(y_train, oof)

        pipe = make_pipeline(name, clf)
        pipe.fit(train_df, y_train)
        prob = pipe.predict_proba(test_df)[:, 1]

        row = {
            "Model": name,
            "CV_PR_AUC_Mean": round(float(np.mean(fold_scores)), 4),
            "CV_PR_AUC_Std": round(float(np.std(fold_scores)), 4),
            **evaluate_predictions(name, y_test, prob, threshold),
        }
        print(f"  -> {row}")
        results.append(row)
        fitted[name], test_probs[name], oof_store[name] = pipe, prob, oof

    comp_path = OUTPUTS_DIR / "model_comparison.csv"
    comp_df = pd.DataFrame(results).sort_values("CV_PR_AUC_Mean", ascending=False).reset_index(drop=True)
    # Keep the recorded DistilBERT result even when the (git-ignored) weights are not on this machine.
    if comp_path.exists():
        prev_comp = pd.read_csv(comp_path)
        distilbert_rows = prev_comp[prev_comp["Model"] == "DistilBERT"]
        if not distilbert_rows.empty:
            comp_df = pd.concat([comp_df, distilbert_rows], ignore_index=True)
    comp_df.to_csv(comp_path, index=False)

    served = fitted[SERVED_MODEL]
    oof_served = oof_store[SERVED_MODEL]
    tradeoff = []
    for target in TRADEOFF_TARGETS:
        t = choose_risk_thresholds(y_train, oof_served, target)
        tradeoff.append(
            {"Caution_Target_Recall": target, "Caution_Threshold": t["caution"], **tier_shares(y_train, oof_served, t)}
        )
    pd.DataFrame(tradeoff).to_csv(OUTPUTS_DIR / "tier_tradeoff.csv", index=False)

    thresholds = choose_risk_thresholds(y_train, oof_served, CAUTION_RECALL)
    pd.DataFrame([{"Split": "Test", **tier_shares(y_test, test_probs[SERVED_MODEL], thresholds)}]).to_csv(
        OUTPUTS_DIR / "tier_distribution_test.csv", index=False
    )
    joblib.dump(served, MODELS_DIR / "served_model.joblib")

    save_top_features(served, OUTPUTS_DIR / "top_logreg_features.csv")
    save_confusion_matrix(
        y_test, test_probs[SERVED_MODEL], thresholds["high"], SERVED_MODEL, OUTPUTS_DIR / "confusion_matrix.png"
    )
    sme_fairness_audit(test_df, test_probs[SERVED_MODEL], thresholds["high"]).to_csv(
        OUTPUTS_DIR / "fairness_report.csv", index=False
    )

    metadata_path = MODELS_DIR / "metadata.json"
    risk_thresholds = {SERVED_MODEL: thresholds}
    distilbert_available = False
    if metadata_path.exists():
        prev_meta = json.loads(metadata_path.read_text())
        prev_distilbert_thresh = prev_meta.get("risk_thresholds", {}).get("DistilBERT")
        if prev_meta.get("distilbert_available") and prev_distilbert_thresh:
            # The app only offers DistilBERT if models/distilbert/ also exists at runtime.
            distilbert_available = True
            risk_thresholds["DistilBERT"] = prev_distilbert_thresh

    metadata = {
        "served_model": SERVED_MODEL,
        "risk_thresholds": risk_thresholds,
        "distilbert_available": distilbert_available,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "split": "StratifiedGroupKFold 80/20 (groups = company profile, else description)",
        "cv_folds": N_FOLDS,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "test_fraud": int(y_test.sum()),
        "fraud_rate": round(float(df["fraudulent"].mean()), 4),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Risk thresholds for {SERVED_MODEL}: {thresholds}")
    print("Saved served model, comparison, confusion matrix, fairness audit, metadata.")


if __name__ == "__main__":
    main()
