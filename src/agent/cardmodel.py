"""
The monitored card-default model, its healthy successor and its bad versions.

This is separate from the synthetic model behind /score, which is unchanged.
Every version is really trained or really mis-served, so the symptoms the agent
sees are the consequences of the fault rather than numbers typed in by hand.
"""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import FEATURES, REPAYS, add_utilisation, encode

SPLIT_SEED = 20261222
N_TRAIN, N_VALID = 12000, 3000


@dataclass
class ModelVersion:
    booster: lgb.Booster
    training_auc: float
    serving_order: list[int]           # column order used when serving
    release_order: list[int]           # column order used at release sign-off

    def _predict(self, df, order):
        return self.booster.predict(encode(df)[:, order], num_threads=1)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self._predict(df, self.serving_order)

    def signed_off_score(self, df: pd.DataFrame) -> np.ndarray:
        return self._predict(df, self.release_order)


def split(clients: pd.DataFrame):
    """Fixed split: model training, validation (and golden rows), scoring pool."""
    df = add_utilisation(clients.copy())
    df = df.sample(frac=1.0, random_state=SPLIT_SEED).reset_index(drop=True)
    scale = min(1.0, len(df) / 30000)     # lets tests run on the small sample
    a, b = int(N_TRAIN * scale), int((N_TRAIN + N_VALID) * scale)
    return df[:a], df[a:b].reset_index(drop=True), df[b:].reset_index(drop=True)


def _fit(train, seed, y=None, drop=()):
    x = encode(train)
    y = train["defaulted"].to_numpy() if y is None else y
    for name in drop:
        x[:, FEATURES.index(name)] = np.nan
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15,
              "min_data_in_leaf": 60, "feature_fraction": 0.8, "seed": seed,
              "verbosity": -1, "deterministic": True, "force_row_wise": True, "num_threads": 1}
    booster = lgb.train(params, lgb.Dataset(x, y), num_boost_round=120)
    order = list(range(len(FEATURES)))
    return ModelVersion(booster, float(roc_auc_score(y, booster.predict(x, num_threads=1))),
                        order, order)


def build_versions(clients: pd.DataFrame) -> dict[str, ModelVersion]:
    train, _, _ = split(clients)
    rng = np.random.default_rng(7)
    y = train["defaulted"].to_numpy()

    good = _fit(train, seed=1)
    versions = {"good": good, "benign_release": _fit(train, seed=2)}

    # Artifact mismatch: right model, bill and payment columns swapped in serving.
    order = list(range(len(FEATURES)))
    i, j = FEATURES.index("bill_amt_m1"), FEATURES.index("pay_amt_m1")
    k, m = FEATURES.index("credit_limit"), FEATURES.index("bill_amt_m2")
    order[i], order[j], order[k], order[m] = j, i, m, k
    versions["swapped_columns"] = ModelVersion(good.booster, good.training_auc, order, good.release_order)

    # Trained on corrupted labels: passes its own sign-off, ranks badly.
    flip = rng.random(len(y)) < 0.42
    versions["noisy_labels"] = _fit(train, seed=3, y=np.where(flip, 1 - y, y))

    # Trained without the repayment-status fields: passes sign-off, weaker ranking.
    versions["dropped_features"] = _fit(train, seed=4, drop=REPAYS)

    # Trained on a 50/50 rebalanced sample and never recalibrated.
    bads, goods = train[y == 1], train[y == 0]
    balanced = pd.concat([bads, goods.sample(len(bads), random_state=5)])
    versions["uncalibrated"] = _fit(balanced, seed=5)
    return versions
