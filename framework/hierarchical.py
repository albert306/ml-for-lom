import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

QUALITATIVE_CLASSES = (1, 3) # Nominal and Ordinal
QUANTITATIVE_CLASSES = (4, 6, 8, 9, 10) # Interval, Extensive Ratio, Derived Ratio, Count and Absolute


class HierarchicalClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, top_estimator, qualitative_estimator, quantitative_estimator):
        self.top_estimator = top_estimator
        self.qualitative_estimator = qualitative_estimator
        self.quantitative_estimator = quantitative_estimator

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        qualitative_mask = np.isin(y, QUALITATIVE_CLASSES)
        quantitative_mask = ~qualitative_mask

        if qualitative_mask.all() or quantitative_mask.all():
            raise ValueError(
                "HierarchicalClassifier requires samples from both the qualitative and quantitative branches."
            )

        self.top_ = clone(self.top_estimator).fit(X, quantitative_mask.astype(int))
        self.qualitative_ = clone(self.qualitative_estimator).fit(
            X[qualitative_mask], y[qualitative_mask]
        )
        self.quantitative_ = clone(self.quantitative_estimator).fit(
            X[quantitative_mask], y[quantitative_mask]
        )
        return self

    def predict(self, X):
        qualitative_mask = np.asarray(self.top_.predict(X)) == 0
        quantitative_mask = ~qualitative_mask

        y_pred = np.empty(len(qualitative_mask), dtype=self.classes_.dtype)
        if qualitative_mask.any():
            y_pred[qualitative_mask] = self.qualitative_.predict(X[qualitative_mask])
        if quantitative_mask.any():
            y_pred[quantitative_mask] = self.quantitative_.predict(X[quantitative_mask])
        return y_pred
