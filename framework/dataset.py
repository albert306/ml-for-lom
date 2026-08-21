import pandas as pd
import json
from sentence_transformers import SentenceTransformer

from .builders import build_statistical_features
from .builders import build_embedding_features
from .builders import build_ling_hint_features

class Dataset:
    dataset: pd.DataFrame
    statistical_cols: list
    embedding_cols: list
    ling_hint_cols: list

    classes = {
        1: "nominal",
        3: "ordinal",
        4: "interval",
        6: "extensive_ratio",
        8: "derived_ratio",
        9: "count",
        10: "absolute"
    }

    def __init__(self, dataset_source = "load"):
        if dataset_source == "load":
            self.load()
        elif dataset_source == "build":
            self.build()
        
    def load(self):
        self.dataset = pd.read_csv("../data/dataset.csv")
        with open("../data/columns.json", "r") as f:
            columns = json.load(f)
            self.statistical_cols = columns["statistical_cols"]
            self.embedding_cols = columns["embedding_cols"]
            self.ling_hint_cols = columns["ling_hint_cols"]

    def save(self) -> None:
        self.dataset.to_csv("../data/dataset.csv", index=False)
        with open("../data/columns.json", "w") as f:
            json.dump({
                "statistical_cols": self.statistical_cols,
                "embedding_cols": self.embedding_cols,
                "ling_hint_cols": self.ling_hint_cols
            }, f)

    def load_labels(self):
        label_table = pd.read_excel("../data/attribute-labeling.xlsx")
        label_table = label_table[label_table["level_of_measurement"].between(1, 10)]
        label_table = label_table[label_table["exclusion"].isna()]
        label_table["level_of_measurement"] = label_table["level_of_measurement"].astype(int)
        return label_table[["uci_id", "name", "level_of_measurement"]]

    def build(self):
        labels = self.load_labels()
        assert not any(labels.duplicated(subset=["uci_id", "name"]))

        labeled_uci_attributes = labels[["uci_id", "name"]]

        statistical_features = build_statistical_features(labeled_uci_attributes)
        embedding_features = build_embedding_features(labeled_uci_attributes, SentenceTransformer("all-MiniLM-L6-v2"))
        ling_hint_features = build_ling_hint_features(labeled_uci_attributes)

        dataset = labels.merge(statistical_features, on=["uci_id", "name"])
        dataset = dataset.merge(embedding_features, on=["uci_id", "name"])
        dataset = dataset.merge(ling_hint_features, on=["uci_id", "name"])

        self.statistical_cols = statistical_features.columns.drop(["uci_id", "name"]).to_list()
        self.embedding_cols = embedding_features.columns.drop(["uci_id", "name"]).to_list()
        self.ling_hint_cols = ling_hint_features.columns.drop(["uci_id", "name"]).to_list()

        self.dataset = dataset

    def get_Xy(self):
        y = self.dataset["level_of_measurement"]
        X = self.dataset.drop(columns=["uci_id", "name", "level_of_measurement"])

        return X, y