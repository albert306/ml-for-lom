import pandas as pd
from ucimlrepo import fetch_ucirepo

from .features import stat_features
from .features import name_embedding_features
from .features import linguistic_hints_features

def deduplicate_columns(data: pd.DataFrame) -> pd.DataFrame:
    keep = [True] * len(data.columns)
    first_position = {}
    for i, name in enumerate(data.columns):
        if name in first_position and data.iloc[:, first_position[name]].equals(data.iloc[:, i]):
            keep[i] = False
        else:
            first_position[name] = i
    return data.iloc[:, keep]


def build_statistical_features(labeled_attributes: pd.DataFrame) -> pd.DataFrame:
    features = []

    for id, labeled in labeled_attributes.groupby("uci_id"):
        uci_repo = fetch_ucirepo(id=int(id))

        data = deduplicate_columns(
            pd.concat([uci_repo.data.features, uci_repo.data.targets], axis=1)
        )

        for name in labeled["name"]:
            current_features = {
                "uci_id": int(id),
                "name": name
            }
            current_features.update(stat_features(data[name]))
            features.append(current_features)        

    return pd.DataFrame(features)


def build_embedding_features(labeled_attributes: pd.DataFrame, embedding_model) -> pd.DataFrame:
    attribute_names = labeled_attributes["name"].unique()

    embeddings = {}
    for name in attribute_names:
        embeddings[name] = name_embedding_features(name, embedding_model)

    embedding_map = pd.DataFrame.from_dict(embeddings, orient="index")

    return labeled_attributes.join(embedding_map, on="name")


def build_ling_hint_features(labeled_attributes: pd.DataFrame) -> pd.DataFrame:
    attribute_names = labeled_attributes["name"].unique()

    linguistic_hints = {}
    for name in attribute_names:
        linguistic_hints[name] = linguistic_hints_features(name)

    linguistic_hints_map = pd.DataFrame.from_dict(linguistic_hints, orient="index")

    return labeled_attributes.join(linguistic_hints_map, on="name")