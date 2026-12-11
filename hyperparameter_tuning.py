from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)

from omegaconf import OmegaConf
cfg = OmegaConf.load('config.yaml')


def tune_model(X, y, preprocessor_factory, model_factory):

    model_name = cfg.model.name
    pipeline = Pipeline([
        ('preprocessor', preprocessor_factory()),
        ('model', model_factory())
    ])

    params_grid = OmegaConf.to_container(
        cfg.model.params_grid[model_name],
        resolve=True
    )

    param_grid = {
        f'model__{key}': value
        for key, value in params_grid.items()
    }

    cv = StratifiedKFold(
        n_splits=cfg.k_fold.n_splits,
        shuffle=cfg.k_fold.shuffle,
        random_state=cfg.k_fold.random_state
    )

    if model_name == 'dnn':
        grid_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=40,
            scoring='accuracy',
            cv=cv,
            n_jobs=1,
            random_state=42,
            verbose=1,
        )
    else:
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring='accuracy',
            cv=cv,
            n_jobs=-1,
            verbose=1,
        )

    grid_search.fit(X, y)

    print('Best parameters:', grid_search.best_params_)
    print('Best accuracy:', grid_search.best_score_)

    return grid_search