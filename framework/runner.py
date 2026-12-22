import numpy as np
import pandas as pd
import optuna
from optuna.trial import FixedTrial
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.metrics import make_scorer, f1_score

from .dataset import Dataset
from .hierarchical import QUALITATIVE_CLASSES, QUANTITATIVE_CLASSES
from .pipeline import PipelineBuilder
from .options import *

def _gate_f1_macro(estimator, X, y):
    hierarchical = estimator.named_steps["classifier"]
    preprocessed_X = estimator[:-1].transform(X)
    y = np.asarray(y)

    true_gate = np.where(np.isin(y, QUALITATIVE_CLASSES), 0, 1)
    predicted_gate = hierarchical.top_.predict(preprocessed_X)

    return f1_score(
        true_gate,
        predicted_gate,
        labels=[0, 1],
        average="macro",
        zero_division=0,
    )


def _qualitative_f1_macro(estimator, X, y):
    hierarchical = estimator.named_steps["classifier"]
    preprocessed_X = estimator[:-1].transform(X)
    y = np.asarray(y)

    qualitative_samples = np.isin(y, QUALITATIVE_CLASSES)
    if not qualitative_samples.any():
        return np.nan

    predictions = hierarchical.qualitative_.predict(
        preprocessed_X[qualitative_samples]
    )

    return f1_score(
        y[qualitative_samples],
        predictions,
        labels=QUALITATIVE_CLASSES,
        average="macro",
        zero_division=0,
    )


def _quantitative_f1_macro(estimator, X, y):
    hierarchical = estimator.named_steps["classifier"]
    preprocessed_X = estimator[:-1].transform(X)
    y = np.asarray(y)

    quantitative_samples = np.isin(y, QUANTITATIVE_CLASSES)
    if not quantitative_samples.any():
        return np.nan

    predictions = hierarchical.quantitative_.predict(
        preprocessed_X[quantitative_samples]
    )

    return f1_score(
        y[quantitative_samples],
        predictions,
        labels=QUANTITATIVE_CLASSES,
        average="macro",
        zero_division=0,
    )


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

    def compute_metrics(self, pipeline, hierarchical=False):
        X, y = self.dataset.get_Xy()

        scoring = {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro"
        }
        for number, name in self.dataset.classes.items():
            scoring[f"f1_class_{name}"] = make_scorer(f1_score, average=None, labels=[number])

        if hierarchical:
            scoring["gate_f1_macro"] = _gate_f1_macro
            scoring["qualitative_f1_macro"] = _qualitative_f1_macro
            scoring["quantitative_f1_macro"] = _quantitative_f1_macro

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
        record.update(self.compute_metrics(best_pipeline, hierarchical=config.hierarchical))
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