"""Anomaly detectors: Isolation Forest (ML) and a z-score rule baseline.

Both are calibrated the same way: the alert threshold is set so that only
`false_alarm_rate` of NORMAL training minutes would be flagged. That makes
the comparison between them fair.
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from features import FEATURES


class BaseDetector:
    name = "base"

    def __init__(self, false_alarm_rate=0.005):
        self.false_alarm_rate = false_alarm_rate
        self.threshold = None
        self.mean_ = None
        self.std_ = None

    def _calibrate(self, train_scores):
        self.threshold = float(np.quantile(train_scores, 1 - self.false_alarm_rate))

    def _fit_stats(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-9

    def score(self, feats):
        raise NotImplementedError

    def predict(self, feats):
        """Boolean Series: True where the minute looks anomalous."""
        return pd.Series(self.score(feats) > self.threshold, index=feats.index)

    def zscores(self, feats):
        """How many standard deviations each feature is from normal."""
        return (feats[FEATURES] - self.mean_) / self.std_

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)  # only load model files you created yourself


class IsolationForestDetector(BaseDetector):
    name = "Isolation Forest"

    def __init__(self, false_alarm_rate=0.005, n_estimators=200, seed=42):
        super().__init__(false_alarm_rate)
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, feats):
        X = feats[FEATURES].to_numpy(dtype=float)
        self._fit_stats(X)
        self.scaler = StandardScaler().fit(X)
        self.model = IsolationForest(
            n_estimators=self.n_estimators, random_state=self.seed
        ).fit(self.scaler.transform(X))
        self._calibrate(self.score(feats))
        return self

    def score(self, feats):
        X = self.scaler.transform(feats[FEATURES].to_numpy(dtype=float))
        return -self.model.score_samples(X)  # higher = more anomalous


class ZScoreDetector(BaseDetector):
    """Rule-based baseline: flag a minute if ANY feature is far from its mean."""
    name = "Z-score rule"

    def fit(self, feats):
        self._fit_stats(feats[FEATURES].to_numpy(dtype=float))
        self._calibrate(self.score(feats))
        return self

    def score(self, feats):
        return self.zscores(feats).abs().max(axis=1).to_numpy()


class HybridDetector(BaseDetector):
    """Alert if EITHER the Isolation Forest or the z-score rule fires.

    The z-score rule is good at "one metric went wild" (an outage, slow
    responses); Isolation Forest is good at unusual COMBINATIONS of metrics.
    Each member gets half the false-alarm budget, so the hybrid's overall
    false-alarm rate stays comparable to a single detector.
    """
    name = "Hybrid (IF + z-score)"

    def fit(self, feats):
        half = self.false_alarm_rate / 2
        self.iforest = IsolationForestDetector(false_alarm_rate=half).fit(feats)
        self.zrule = ZScoreDetector(false_alarm_rate=half).fit(feats)
        self.mean_, self.std_ = self.zrule.mean_, self.zrule.std_
        return self

    def score(self, feats):
        # Largest "how far past my own threshold" ratio of the two members.
        a = self.iforest.score(feats) / self.iforest.threshold
        b = self.zrule.score(feats) / self.zrule.threshold
        return np.maximum(a, b)

    def predict(self, feats):
        return pd.Series(self.score(feats) > 1.0, index=feats.index)


DETECTORS = {
    "isolation_forest": IsolationForestDetector,
    "zscore": ZScoreDetector,
    "hybrid": HybridDetector,
}
