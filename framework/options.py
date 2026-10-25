from enum import Enum
from dataclasses import dataclass

class Classifier(Enum):
    LOG_REG = "logistic_regression"
    KNN = "knn"
    SVM = "svm"
    MLP = "mlp"
    RF = "random_forest"
    HISTGRADBOOST = "hist_gradient_boosting"
    
class Imputation(Enum):
    NONE = "none"
    ZEROS = "zeros"
    MEAN = "mean"
    MEDIAN = "median"
    MOST_FREQUENT = "most_frequent"

class FeatureSubset(Enum):
    ONLY_STAT = "only_statistical"
    ONLY_LING_HINT = "only_ling_hint"
    ONLY_EMB = "only_embedding"
    FULL = "full"

class Scaling(Enum):
    NONE = "none"
    STANDARD = "standardized"
    MINMAX = "minmax"

@dataclass
class ExperimentConfig:
    classifier: Classifier
    imputation: Imputation
    feature_subset: FeatureSubset
    scaling: Scaling
    n_optuna_trials: int = 0
    hierarchical: bool = False

    def to_dict(self):
        return {
            "classifier": self.classifier.value,
            "hierarchical": self.hierarchical,
            "imputation": self.imputation.value,
            "feature_subset": self.feature_subset.value,
            "scaling": self.scaling.value,
            "n_optuna_trials": self.n_optuna_trials
        }