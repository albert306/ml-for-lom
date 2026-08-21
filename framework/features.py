import pandas as pd
import numpy as np
import re
from scipy.stats import entropy, skew, kurtosis

def stat_features(data):
    clean_data = data.dropna()
    is_numeric = pd.api.types.is_numeric_dtype(clean_data)
    
    features = {
        "is_numeric": int(is_numeric),
        "is_float": int(pd.api.types.is_float_dtype(clean_data)),
        "is_integer": int(pd.api.types.is_integer_dtype(clean_data)),
        "is_string": int(pd.api.types.is_string_dtype(clean_data) or pd.api.types.is_object_dtype(clean_data)),
        "is_datetime": int(pd.api.types.is_datetime64_any_dtype(clean_data)),
        "is_boolean": int(pd.api.types.is_bool_dtype(clean_data)),
        "distinct_values": int(data.nunique()),
        "distinct_values_ratio": float(data.nunique() / len(data)) if len(data) > 0 else np.nan,
        "null_values": int(data.isna().sum()),
        "null_values_ratio": float(data.isna().sum() / len(data)) if len(data) > 0 else np.nan,
    }

    if len(clean_data) > 0:
        concentrations = clean_data.value_counts(normalize=True)
        features.update({
            "top_1_concentration": float(concentrations.iloc[0]),
            "top_3_concentration": float(concentrations.iloc[:3].sum()),
            "top_5_concentration": float(concentrations.iloc[:5].sum()),
        })

    # Numeric info
    if is_numeric:
        if len(clean_data) > 1:
            features.update({
                "val_min": float(clean_data.min()),
                "val_max": float(clean_data.max()),
                "val_mean": float(clean_data.mean()),
                "val_median": float(np.median(clean_data)),
                "val_std": float(clean_data.std()),
                "zeros": int((clean_data == 0).sum()),
                "zeros_ratio": float((clean_data == 0).mean()),
                "negative_values": int((clean_data < 0).sum()),
                "negative_values_ratio": float((clean_data < 0).mean()),
                "whole_numbers": float((clean_data % 1 == 0).sum()),
                "whole_numbers_ratio": float((clean_data % 1 == 0).mean()),
                "skewness": float(skew(clean_data)) if clean_data.std() > 1e-12 else 0.0,
                "kurtosis": float(kurtosis(clean_data)) if clean_data.std() > 1e-12 else 0.0
            })
        
        unique_sorted = np.sort(clean_data.unique())
        if len(unique_sorted) > 1:
            diffs = np.diff(unique_sorted)
            features.update({
                "step_distance_mean": float(diffs.mean()),
                "step_distance_std": float(diffs.std()),
                "step_distance_is_const": int(np.isclose(diffs.std(), 0))
            })


    # String info
    str_lengths = clean_data.astype(str).str.strip().str.len()
    if len(str_lengths) > 0:
        features.update({
            "length_min": float(str_lengths.min()),
            "length_max": float(str_lengths.max()),
            "length_mean": float(str_lengths.mean()),
            "length_median": float(np.median(str_lengths)),
            "length_std": float(str_lengths.std())
        })

    # Histogram info
    if is_numeric:
        counts, _ = np.histogram(clean_data, bins="auto")
    else:
        counts = clean_data.value_counts().to_numpy()

    active_counts = counts[counts > 0]

    if len(active_counts) > 0 and len(clean_data) > 0:
        norm_counts = active_counts / active_counts.sum()
        features.update({
            "hist_bin_count": int(len(active_counts)),
            "hist_freq_max": float(norm_counts.max()),
            "hist_freq_min": float(norm_counts.min()),
            "hist_freq_mean": float(norm_counts.mean()),
            "hist_freq_median": float(np.median(norm_counts)),
            "hist_freq_std": float(norm_counts.std()),
            "hist_entropy": float(entropy(norm_counts))
        })

    return features

def name_embedding_features(attribute_name, embedding_model):
    if (not isinstance(attribute_name, str) or not attribute_name.strip()):
        attribute_name = "unknown"

    clean_name = attribute_name.replace("_", " ").replace("-", " ")
    clean_name = re.sub(r"(?<!^)(?=[A-Z])", " ", clean_name) # split camelCase

    embedding_vector = embedding_model.encode(clean_name, convert_to_numpy=True)

    return {
        f"embedding_{i}": float(val) for i, val in enumerate(embedding_vector)
    }

def linguistic_hints_features(attribute_name):
    name_lower = str(attribute_name).lower()
    return {
        "name_ends_in_id": int(name_lower.endswith("id")),
        "name_starts_with_is_has": int(name_lower.startswith(("is", "has"))),
        "name_contains_per": int("per" in name_lower),
        "name_contains_pct": int(any(x in name_lower for x in ["pct", "percent"])),
        "name_contains_prob": int(any(x in name_lower for x in ["prob", "probability", "likelihood"])),
        "name_contains_count": int(any(x in name_lower for x in ["num", "count", "total"])),
        "name_contains_temp": int(any(x in name_lower for x in ["temp", "temperature"])),
        "name_contains_timestamp": int(any(x in name_lower for x in ["date", "time", "year", "month", "day", "hour", "second"])),
        "name_contains_statistical": int(any(x in name_lower for x in ["avg", "mean", "median", "max", "min", "std", "var"])),
        "name_contains_group": int(any(x in name_lower for x in ["level", "group", "class"])),
    }