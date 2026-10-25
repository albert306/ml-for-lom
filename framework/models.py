from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from .options import Classifier

def get_clf_default_params(clf: Classifier):
    models = {
        Classifier.LOG_REG: LogisticRegression(max_iter=1000, random_state=0),
        Classifier.RF: RandomForestClassifier(random_state=0),
        Classifier.HISTGRADBOOST: HistGradientBoostingClassifier(random_state=0),
        Classifier.SVM: SVC(probability=True, random_state=0),
        Classifier.KNN: KNeighborsClassifier(),
        Classifier.MLP: MLPClassifier(random_state=0),
    }

    return models[clf]

def get_clf_with_params(clf: Classifier, trial, prefix: str = ""):
    if clf == Classifier.LOG_REG:
        return LogisticRegression(
            C=trial.suggest_float(f"{prefix}lr_C", 1e-4, 100, log=True),
            solver=trial.suggest_categorical(f"{prefix}lr_solver", ["lbfgs", "saga"]),
            max_iter=1000,
            random_state=0
        )
        
    elif clf == Classifier.RF:
        return RandomForestClassifier(
            n_estimators=trial.suggest_int(f"{prefix}rf_n_estimators", 50, 300, step=50),
            criterion=trial.suggest_categorical(f"{prefix}rf_criterion", ["gini", "entropy"]),
            min_samples_split=trial.suggest_int(f"{prefix}rf_min_samples_split", 2, 10),
            max_features=trial.suggest_float(f"{prefix}rf_max_features", 0.1, 1.0),
            random_state=0
        )
        
    elif clf == Classifier.HISTGRADBOOST:
        return HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float(f"{prefix}hgb_learning_rate", 0.001, 0.5, log=True),
            max_iter=trial.suggest_int(f"{prefix}hgb_max_iter", 50, 300, step=50),
            max_leaf_nodes=trial.suggest_int(f"{prefix}hgb_max_leaf_nodes", 10, 100),
            min_samples_leaf=trial.suggest_int(f"{prefix}hgb_min_samples_leaf", 10, 100),
            l2_regularization=trial.suggest_float(f"{prefix}hgb_l2_regularization", 1e-3, 10.0, log=True),
            random_state=0
        )

    elif clf == Classifier.SVM:
        kernel = trial.suggest_categorical(f"{prefix}svm_kernel", ["linear", "poly", "rbf", "sigmoid"])
        gamma = trial.suggest_float(f"{prefix}svm_gamma", 1e-4, 10, log=True) if kernel != "linear" else "scale"
        degree = trial.suggest_int(f"{prefix}svm_degree", 2, 4) if kernel == "poly" else 3

        return SVC(
            C=trial.suggest_float(f"{prefix}svm_C", 1e-3, 1e3, log=True),
            kernel=kernel,
            gamma=gamma,
            degree=degree,
            probability=True,
            random_state=0
        )
    
    elif clf == Classifier.KNN:
        return KNeighborsClassifier(
            n_neighbors=trial.suggest_int(f"{prefix}knn_n_neighbors", 1, 50),
            weights=trial.suggest_categorical(f"{prefix}knn_weights", ["uniform", "distance"]),
            metric=trial.suggest_categorical(f"{prefix}knn_metric", ["euclidean", "manhattan", "cosine"]),
        )
        
    elif clf == Classifier.MLP:
        n_layers = trial.suggest_int(f"{prefix}mlp_n_layers", 1, 16)
        hidden_layer_sizes = tuple(trial.suggest_categorical(f"{prefix}layer{i}", [64, 128, 256]) for i in range(n_layers))

        return MLPClassifier(
            alpha=trial.suggest_float(f"{prefix}mlp_alpha", 1e-5, 0.1, log=True),
            learning_rate_init=trial.suggest_float(f"{prefix}mlp_learning_rate_init", 0.001, 0.01, log=True),
            hidden_layer_sizes=hidden_layer_sizes,
            activation=trial.suggest_categorical(f"{prefix}mlp_activation", ["relu", "tanh"]),
            random_state=0
        )

    else:
        return get_clf_default_params(clf)