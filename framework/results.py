import os
import json
import pandas as pd

from .options import Classifier

class ResultStore:
    def __init__(self):
        self.clf_order = [
            Classifier.LOG_REG.value,
            Classifier.KNN.value,
            Classifier.SVM.value,
            Classifier.MLP.value,
            Classifier.RF.value,
            Classifier.HISTGRADBOOST.value
        ]

        if os.path.exists("../results/experiment_results.csv"):
            self.results_df = pd.read_csv("../results/experiment_results.csv", converters={"hyperparameters": json.loads})
        else:
            self.results_df = pd.DataFrame(columns=["classifier", "hierarchical", "imputation", "feature_subset", "scaling", "n_optuna_trials", "hyperparameters"])
    
    def save(self):
        self.results_df.assign(
            hyperparameters=self.results_df["hyperparameters"].apply(json.dumps),
        ).to_csv("../results/experiment_results.csv", index=False)

    def add(self, run_record):
        if type(run_record) is dict:
            run_record = pd.DataFrame([run_record])

        self.results_df = pd.concat([self.results_df, run_record], ignore_index=True)
        self.results_df = self.results_df.drop_duplicates(
            subset=["classifier", "hierarchical", "imputation", "feature_subset", "scaling", "n_optuna_trials"], 
            keep="last"
        )

    def get_results(
            self,
            classifier=None,
            hierarchical=None,
            imputation=None,
            feature_subset=None,
            scaling=None,
            n_optuna_trials=None
        ) -> pd.DataFrame:

        df = self.results_df.copy()

        df["classifier"] = pd.Categorical(
            df["classifier"], categories=self.clf_order, ordered=True
        )

        if classifier is not None:
            df = df[df["classifier"] == classifier.value]
        if hierarchical is not None:
            df = df[df["hierarchical"] == hierarchical]
        if imputation is not None:
            df = df[df["imputation"] == imputation.value]
        if feature_subset is not None:
            df = df[df["feature_subset"] == feature_subset.value]
        if scaling is not None:
            df = df[df["scaling"] == scaling.value]
        if n_optuna_trials is not None:
            df = df[df["n_optuna_trials"] == n_optuna_trials]
        return df.sort_values(by="classifier")

    def best_entry(
            self,
            classifier,
            hierarchical=None,
            imputation=None,
            feature_subset=None,
            scaling=None,
            n_optuna_trials=None,
            metric="f1_macro_mean"
        ) -> pd.Series:

        df = self.get_results(
            classifier=classifier,
            hierarchical=hierarchical,
            imputation=imputation,
            feature_subset=feature_subset,
            scaling=scaling,
            n_optuna_trials=n_optuna_trials
        )

        return df.sort_values(metric, ascending=False).iloc[0]