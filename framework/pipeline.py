from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline

from .options import *
from .models import get_clf_default_params, get_clf_with_params
from .hierarchical import HierarchicalClassifier


class PipelineBuilder:
    def __init__(self, statistical_cols, embedding_cols, ling_hint_cols):
        self.statistical_cols = statistical_cols
        self.embedding_cols = embedding_cols
        self.ling_hint_cols = ling_hint_cols

    def get_imputer(self, imputation: Imputation):
        if imputation == Imputation.ZEROS:
            return SimpleImputer(strategy="constant", fill_value=0).set_output(transform="pandas")
        elif imputation == Imputation.MEAN:
            return SimpleImputer(strategy="mean").set_output(transform="pandas")
        elif imputation == Imputation.MEDIAN:
            return SimpleImputer(strategy="median").set_output(transform="pandas")
        elif imputation == Imputation.MOST_FREQUENT:
            return SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
        else: # NONE
            return "passthrough"

    def get_feature_subset_transformer(self, feature_subset: FeatureSubset):
        if feature_subset == FeatureSubset.ONLY_STAT:
            return ColumnTransformer(
                transformers=[("keep_cols", "passthrough", self.statistical_cols)],
                remainder="drop"
            )
        elif feature_subset == FeatureSubset.ONLY_LING_HINT:
            return ColumnTransformer(
                transformers=[("keep_cols", "passthrough", self.ling_hint_cols)],
                remainder="drop"
            )
        elif feature_subset == FeatureSubset.ONLY_EMB:
            return ColumnTransformer(
                transformers=[("keep_cols", "passthrough", self.embedding_cols)],
                remainder="drop"
            )
        else: # FULL
            return "passthrough"

    def get_scaler(self, scaling: Scaling):
        if scaling == Scaling.STANDARD:
            return StandardScaler().set_output(transform="pandas")
        elif scaling == Scaling.MINMAX:
            return MinMaxScaler().set_output(transform="pandas")
        else: # NONE
            return "passthrough"

    def get_classifier(self, classifier: Classifier, trial=None, prefix: str = ""):
        if trial:
            return get_clf_with_params(classifier, trial, prefix=prefix)
        return get_clf_default_params(classifier)

    def build(self, config: ExperimentConfig, trial=None):
        if config.hierarchical:
            clf = HierarchicalClassifier(
                top_estimator=self.get_classifier(config.classifier, trial, prefix="top_"),
                qualitative_estimator=self.get_classifier(config.classifier, trial, prefix="qualitative_"),
                quantitative_estimator=self.get_classifier(config.classifier, trial, prefix="quantitative_"),
            )
        else:
            clf = self.get_classifier(config.classifier, trial)

        return Pipeline([
            ("selector", self.get_feature_subset_transformer(config.feature_subset)),
            ("imputer", self.get_imputer(config.imputation)),
            ("scaler", self.get_scaler(config.scaling)),
            ("classifier", clf)
        ])