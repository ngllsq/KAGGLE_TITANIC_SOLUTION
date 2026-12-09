from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def get_model_factory(cfg, model_params=None):

    model_name = cfg.model.name

    if model_params is None:
        model_params = dict(cfg.model.params_grid[model_name])

    else:
        model_params = dict(model_params)

    models = {
        'logistic_regression': LogisticRegression,
        'knn': KNeighborsClassifier,
        'decision_tree': DecisionTreeClassifier,
        'random_forest': RandomForestClassifier
    }

    model_class = models[model_name]

    return lambda: model_class(**model_params)