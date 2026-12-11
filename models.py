from omegaconf import OmegaConf

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from dnn import MLP

def get_model_factory(cfg, model_params=None):
    model_name = cfg.model.name

    params = OmegaConf.to_container(
        cfg.model.params[model_name],
        resolve=True
    )

    if model_params is not None:
        params.update(model_params)

    return lambda: create_model(model_name, params)
    

def create_model(model_name, params):
    params = dict(params)

    if model_name == "catboost" and "cat_features" in params:
        params["cat_features"] = tuple(params["cat_features"])

    models = {
        "logistic_regression": LogisticRegression,
        "knn": KNeighborsClassifier,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "catboost": CatBoostClassifier,
        "lightgbm": LGBMClassifier,
        "xgboost": XGBClassifier,
        "dnn": MLP,
    }

    return models[model_name](**params)