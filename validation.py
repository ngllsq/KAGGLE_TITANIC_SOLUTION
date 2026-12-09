import numpy as np
import pandas as pd
from omegaconf import OmegaConf
cfg = OmegaConf.load('config.yaml')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from data_validation import check_dataframe

from logger import setup_logger
logger = setup_logger()

def cross_validate_model(
    X, 
    y,
    preprocessor_factory,
    model_factory,
    model_name=None,
    model_params=None,
    n_splits=cfg.k_fold.n_splits, 
    shuffle=cfg.k_fold.shuffle,
    random_state=cfg.k_fold.random_state
):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    scores = []

    logger.info(f'Model: {model_name}')
    logger.info(f'Parameters: {model_params}')

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):

        logger.info(f'---------------  Starting fold {fold}/{n_splits}  ---------------')

        # Split data
        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Preprocessing
        preprocessor = preprocessor_factory()

        X_train_processed = preprocessor.fit_transform(X_train)
        X_val_processed = preprocessor.transform(X_val)


        # Model training
        model = model_factory()

        try:
            model.fit(X_train_processed, y_train)
        except:
            logger.exception(f'Error during training on fold {fold}')
            raise

        # Prediction
        predictions = model.predict(X_val_processed)

        # Evaluation
        accuracy = accuracy_score(y_val, predictions)
        scores.append(accuracy)

        logger.info(
            f'Fold {fold}/{n_splits} | Accuracy: {accuracy:.4f}'
        )

    results = pd.DataFrame({
        'Fold': range(1, n_splits + 1),
        'Accuracy': scores
    })

    logger.info(f'CV results')
    logger.info(f'Mean Accuracy: {np.mean(scores):.4f}')
    logger.info(f'Std Accuracy: {np.std(scores, ddof=1):.4f}')

    return results
