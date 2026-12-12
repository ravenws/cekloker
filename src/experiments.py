"""Model-selection experiments for the served model, on the TRAIN split only.

The test split is never touched here. Every candidate is scored with the same
repeated, employer-grouped 5-fold cross-validation, and the winner is picked by a
rule fixed before the run (see SELECTION RULE below). train_classical.py then
scores the chosen model on the test split once.

Usage:  python src/experiments.py            (writes outputs/experiments.csv)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from src.core import CAT_COLS, NUM_COLS, RANDOM_STATE, group_train_test_split, make_groups  # noqa: E402
from train_classical import OUTPUTS_DIR, load_clean  # noqa: E402

N_FOLDS = 5
REPEAT_SEEDS = [RANDOM_STATE, 7, 2024]  # 3 x 5 = 15 paired folds per candidate

# SELECTION RULE (fixed before running):
#   Among servable candidates (a single linear model whose first transformer is the
#   word TF-IDF, so explanations stay exact for the word part), pick the highest mean
#   PR-AUC over the 15 folds. It replaces the baseline only if it is at least
#   MIN_GAIN higher on average AND higher on at least MIN_WIN_SHARE of the paired
#   folds. Candidates within TIE_BAND of the leader count as tied; the tie goes to
#   the one with fewer feature blocks, then the smaller C.
BASELINE = "A. Baseline: word 1-2g (15k, EN stop words), C=8"
MIN_GAIN = 0.01
MIN_WIN_SHARE = 2 / 3
TIE_BAND = 0.005


def word_tfidf(max_features=15000, stop_words="english", min_df=1) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features, ngram_range=(1, 2), stop_words=stop_words, min_df=min_df, sublinear_tf=True
    )


def char_tfidf(max_features=40000) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=max_features, min_df=3, sublinear_tf=True
    )


def preprocessor(word: TfidfVectorizer, char: TfidfVectorizer | None = None) -> ColumnTransformer:
    blocks = [("text", word, "combined_text")]
    if char is not None:
        blocks.append(("char", char, "combined_text"))
    blocks += [("num", MinMaxScaler(), NUM_COLS), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)]
    return ColumnTransformer(blocks, sparse_threshold=0.3)


def logreg(c: float) -> LogisticRegression:
    return LogisticRegression(max_iter=5000, class_weight="balanced", C=c, random_state=RANDOM_STATE)


# name -> (pipeline factory, number of text blocks, C, servable)
CANDIDATES = {
    BASELINE: (lambda: Pipeline([("preprocessor", preprocessor(word_tfidf())), ("classifier", logreg(8))]), 1, 8, True),
    "B. Baseline, C=16": (
        lambda: Pipeline([("preprocessor", preprocessor(word_tfidf())), ("classifier", logreg(16))]),
        1,
        16,
        True,
    ),
    "C. Baseline, C=32": (
        lambda: Pipeline([("preprocessor", preprocessor(word_tfidf())), ("classifier", logreg(32))]),
        1,
        32,
        True,
    ),
    "D. Word 1-2g, no stop words, min_df=2, 60k, C=8": (
        lambda: Pipeline(
            [
                ("preprocessor", preprocessor(word_tfidf(max_features=60000, stop_words=None, min_df=2))),
                ("classifier", logreg(8)),
            ]
        ),
        1,
        8,
        True,
    ),
    "E. Baseline + char_wb 3-5g (40k), C=8": (
        lambda: Pipeline([("preprocessor", preprocessor(word_tfidf(), char_tfidf())), ("classifier", logreg(8))]),
        2,
        8,
        True,
    ),
    "F. Baseline + char_wb 3-5g (40k), C=16": (
        lambda: Pipeline([("preprocessor", preprocessor(word_tfidf(), char_tfidf())), ("classifier", logreg(16))]),
        2,
        16,
        True,
    ),
    "G. D + char_wb 3-5g (40k), C=8": (
        lambda: Pipeline(
            [
                (
                    "preprocessor",
                    preprocessor(word_tfidf(max_features=60000, stop_words=None, min_df=2), char_tfidf()),
                ),
                ("classifier", logreg(8)),
            ]
        ),
        2,
        8,
        True,
    ),
}


def lightgbm_pipe():
    from lightgbm import LGBMClassifier

    clf = LGBMClassifier(
        n_estimators=300, learning_rate=0.08, class_weight="balanced", random_state=RANDOM_STATE, verbose=-1, n_jobs=1
    )
    return Pipeline([("preprocessor", preprocessor(word_tfidf())), ("classifier", clf)])


def fold_splits(train_df: pd.DataFrame):
    y = train_df["fraudulent"].values
    groups = make_groups(train_df)
    splits = []
    for seed in REPEAT_SEEDS:
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for k, (tr, va) in enumerate(cv.split(train_df, y, groups)):
            splits.append((seed, k, tr, va))
    return splits


def fit_predict(factory, train_df, y, tr, va) -> np.ndarray:
    pipe = factory()
    pipe.fit(train_df.iloc[tr], y[tr])
    return pipe.predict_proba(train_df.iloc[va])[:, 1]


def main() -> None:
    train_df, _ = group_train_test_split(load_clean())
    y = train_df["fraudulent"].values
    splits = fold_splits(train_df)
    print(f"Train rows {len(train_df)} ({y.sum()} scams), {len(splits)} paired folds", flush=True)

    preds: dict[str, list[np.ndarray]] = {}
    factories = {name: spec[0] for name, spec in CANDIDATES.items()}
    try:
        lightgbm_pipe()
        factories["H. LightGBM (word 1-2g), comparison only"] = lightgbm_pipe
    except ImportError:
        print("lightgbm not installed: skipping the ensemble comparison.")

    for name, factory in factories.items():
        t0 = time.time()
        preds[name] = Parallel(n_jobs=-1)(delayed(fit_predict)(factory, train_df, y, tr, va) for _, _, tr, va in splits)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)

    if "H. LightGBM (word 1-2g), comparison only" in preds:
        lgb = preds.pop("H. LightGBM (word 1-2g), comparison only")
        # Rank-average of LR baseline and LightGBM, scored per fold.
        preds["H. Rank-average LR baseline + LightGBM, comparison only"] = [
            (rankdata(a) + rankdata(b)) / (2 * len(a)) for a, b in zip(preds[BASELINE], lgb, strict=True)
        ]

    scores = {
        name: np.array([average_precision_score(y[va], p) for (_, _, _, va), p in zip(splits, ps, strict=True)])
        for name, ps in preds.items()
    }
    base = scores[BASELINE]
    rows = []
    for name, s in scores.items():
        spec = CANDIDATES.get(name)
        delta = s - base
        rows.append(
            {
                "Candidate": name,
                "Servable": bool(spec and spec[3]),
                "CV_PR_AUC_Mean": round(float(s.mean()), 4),
                "CV_PR_AUC_Std": round(float(s.std()), 4),
                "Delta_vs_Baseline": round(float(delta.mean()), 4),
                "Folds_Better": f"{int((delta > 0).sum())}/{len(delta)}",
            }
        )
    table = pd.DataFrame(rows).sort_values("CV_PR_AUC_Mean", ascending=False).reset_index(drop=True)

    servable = table[table["Servable"]]
    leader = servable["CV_PR_AUC_Mean"].max()
    tied = servable[servable["CV_PR_AUC_Mean"] >= leader - TIE_BAND].copy()
    tied["blocks"] = tied["Candidate"].map(lambda n: CANDIDATES[n][1])
    tied["c"] = tied["Candidate"].map(lambda n: CANDIDATES[n][2])
    pick = tied.sort_values(["blocks", "c"]).iloc[0]["Candidate"]
    d = scores[pick] - base
    if pick != BASELINE and not (d.mean() >= MIN_GAIN and (d > 0).mean() >= MIN_WIN_SHARE):
        pick = BASELINE
    table["Selected"] = table["Candidate"] == pick

    table.to_csv(OUTPUTS_DIR / "experiments.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nSelected: {pick}")


if __name__ == "__main__":
    main()
