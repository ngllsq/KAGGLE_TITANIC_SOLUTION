from omegaconf import OmegaConf
cfg = OmegaConf.load("config.yaml")

from data import Dataset
import data_validation
from preprocessing import DataPreprocessor

from validation import cross_validate_model
from model_training import train_final_model
from models import get_model_factory
from inference import predict, create_submission
from experiment_tracking import save_experiment
from hyperparameter_tuning import tune_model

def main():

    # Loading datasets
    train_df = Dataset.load(cfg.paths.train_path)
    test_df = Dataset.load(cfg.paths.test_path)

    X_train, y_train = train_df.drop(columns=[cfg.data.target_column]), train_df[cfg.data.target_column]

    # Create objects
    preprocessor_factory = lambda: DataPreprocessor(
        age_strategy=cfg.preprocessor.age_strategy,
        fare_strategy=cfg.preprocessor.fare_strategy,
        use_ticket_features=cfg.preprocessor.use_ticket_features,
        use_cabin_features=cfg.preprocessor.use_cabin_features,
        distrub_transform=cfg.preprocessor.distrub_transform,
        scale=cfg.preprocessor.scale
    )
    model_factory = get_model_factory(cfg)

    model_params = OmegaConf.to_container(
        cfg.model.params[cfg.model.name],
        resolve=True
    )

    grid_search = tune_model(
        X_train,
        y_train,
        preprocessor_factory,
        model_factory
    )

    best_params = {
        key.replace('model__', ''): value
        for key, value in grid_search.best_params_.items()
    }

    model_factory = get_model_factory(cfg, best_params)
    model_params = best_params

    # Cross-validation
    cv_results = cross_validate_model(
        X_train,
        y_train,
        preprocessor_factory=preprocessor_factory,
        model_factory=model_factory,
        model_name=cfg.model.name,
        model_params=model_params
    )

    # Save experiment
    save_experiment(
        model_name=cfg.model.name,
        model_params=model_params,
        preprocessor_params=OmegaConf.to_container(
            cfg.preprocessor,
            resolve=True
        ),
        cv_results=cv_results
    )


    # Final training on the full training dataset
    preprocessor, model = train_final_model(
        X_train,
        y_train,
        preprocessor_factory=preprocessor_factory,
        model_factory=model_factory
    )


    # Predictions
    predictions = predict(test_df)
    submission = create_submission(test_df, predictions)


if __name__ == '__main__':
    main()