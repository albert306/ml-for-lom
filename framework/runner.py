import numpy as np
import pandas as pd
import optuna
from optuna.trial import FixedTrial
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.metrics import make_scorer, f1_score

from .dataset import Dataset
from .pipeline import PipelineBuilder
from .options import *

class ExperimentRunner:
    def __init__(self, dataset: Dataset):
        self.dataset = dataset

        self.pipeline_builder = PipelineBuilder(
            statistical_cols=dataset.statistical_cols,
            embedding_cols=dataset.embedding_cols,
            ling_hint_cols=dataset.ling_hint_cols
        )

        self.cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0)
        self.cv_groups = self.dataset.dataset["uci_id"]

    def compute_metrics(self, pipeline):
        X, y = self.dataset.get_Xy()

        scoring = {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro"
        }
        for number, name in self.dataset.classes.items():
            scoring[f"f1_class_{name}"] = make_scorer(f1_score, average=None, labels=[number])

        scores = cross_validate(
            pipeline, X, y, 
            cv=self.cv, groups=self.cv_groups,
            scoring=scoring, n_jobs=-1
        )
        
        results = {}
        for metric in scoring.keys():
            results[f"{metric}_mean"] = float(scores[f"test_{metric}"].mean())
            results[f"{metric}_std"] = float(scores[f"test_{metric}"].std())

        return results

    
    def run_trial(self, config: ExperimentConfig):
        best_hyperparams = {}

        if config.n_optuna_trials > 0:
            def objective(trial):
                pipeline = self.pipeline_builder.build(config, trial=trial)
                try:
                    return self.compute_metrics(pipeline)["f1_macro_mean"]
                except ValueError:
                    return np.nan

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=config.n_optuna_trials)
            best_hyperparams = study.best_params
            best_pipeline = self.pipeline_builder.build(config, trial=FixedTrial(best_hyperparams))
        else:
            best_pipeline = self.pipeline_builder.build(config, trial=None)

        record = config.to_dict()
        record["hyperparameters"] = best_hyperparams
        record.update(self.compute_metrics(best_pipeline))
        return record
    
    def get_pipeline(self, config: ExperimentConfig, hyperparameters: dict):
        if hyperparameters:
            return self.pipeline_builder.build(config, FixedTrial(hyperparameters))
        else:
            return self.pipeline_builder.build(config)

    def predict_out_of_fold(self, config: ExperimentConfig, hyperparameters: dict):
        pipeline = self.get_pipeline(config, hyperparameters)
        X, y = self.dataset.get_Xy()

        y_pred = cross_val_predict(
            pipeline, X, y,
            cv=self.cv, groups=self.cv_groups,
            n_jobs=-1
        )
        y_true = y.to_numpy()

        return pd.DataFrame({
            "uci_id": self.dataset.dataset["uci_id"].values,
            "name": self.dataset.dataset["name"].values,
            "y_true": y_true,
            "y_pred": y_pred,
            "correct": y_true == y_pred
        })