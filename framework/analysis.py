import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.inspection import permutation_importance

from .dataset import Dataset

class AblationRunner:
    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0)
        self.groups = dataset.dataset["uci_id"]

    def run(self, pipeline):
        X, y = self.dataset.get_Xy()

        classes = self.dataset.classes

        individual_importances_sum = np.zeros(X.shape[1], dtype=float)

        importance_feature_groups = {
            "statistical": self.dataset.statistical_cols,
            "embeddings": self.dataset.embedding_cols,
            "ling_hint": self.dataset.ling_hint_cols
        }

        group_importances_sum = {group: 0.0 for group in importance_feature_groups}

        confusions_total = np.zeros((len(classes), len(classes)), dtype=int)

        for train_idx, test_idx in self.cv.split(X, y, groups=self.groups):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            cur_individual_importances = permutation_importance(
                pipeline, X_test, y_test,
                n_repeats=5,
                random_state=0,
                n_jobs=-1,
                scoring="f1_macro",
            ).importances_mean
            individual_importances_sum += cur_individual_importances

            cur_group_importances = self.grouped_permutation_importance(
                pipeline, X_test, y_test, 
                groups=importance_feature_groups, 
                n_repeats=5
            )
            for group_name, imp in cur_group_importances.items():
                group_importances_sum[group_name] += imp

            confusions_total += confusion_matrix(y_test, y_pred, labels=list(classes.keys()))

        n_splits = self.cv.get_n_splits()
        individual_importance_df = pd.DataFrame({
            "feature": X.columns,
            "importance_mean": individual_importances_sum / n_splits,
        }).sort_values("importance_mean", ascending=True)

        grouped_importance_df = pd.DataFrame({
            "feature": list(group_importances_sum.keys()),
            "importance_mean": [
                val / n_splits for val in group_importances_sum.values()
            ],
        }).sort_values("importance_mean", ascending=True)

        confusions_df = pd.DataFrame(confusions_total, index=classes.values(), columns=classes.values())

        return individual_importance_df, grouped_importance_df, confusions_df
    

    def grouped_permutation_importance(self, pipeline, X, y, groups, n_repeats=1):
        rng = np.random.RandomState(0)

        base_score = f1_score(y, pipeline.predict(X), average="macro")

        importances = {}

        for group_name, cols in groups.items():
            scores_drop = []

            for _ in range(n_repeats):
                X_perm = X.copy()

                perm_indices = rng.permutation(len(X_perm))
                X_perm[cols] = X.iloc[perm_indices][cols].values

                perm_score = f1_score(y, pipeline.predict(X_perm), average="macro", zero_division=0)
                scores_drop.append(base_score - perm_score)

            importances[group_name] = np.mean(scores_drop)

        return importances