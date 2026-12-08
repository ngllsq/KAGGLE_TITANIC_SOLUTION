from omegaconf import OmegaConf
from data import Dataset
import data_validation
from preprocessing import DataPreprocessor

from validation import cross_validate_model
from sklearn.linear_model import LogisticRegression

cfg = OmegaConf.load("config.yaml")

train_df = Dataset.load(cfg.paths.train_path)
test_df = Dataset.load(cfg.paths.test_path)

X_train, y_train = train_df.drop(columns=[cfg.data.target_column]), train_df[cfg.data.target_column]
cross_validate_model(
    X_train, 
    y_train, 
    preprocessor_factory=lambda: DataPreprocessor(
        age_strategy=cfg.preprocessor.age_strategy,
        fare_strategy=cfg.preprocessor.fare_strategy,
        use_ticket_features=cfg.preprocessor.use_ticket_features,
        use_cabin_features=cfg.preprocessor.use_cabin_features,
        log_transform=cfg.preprocessor.log_transform,
        scale=cfg.preprocessor.scale
    ),
    model_factory=LogisticRegression
)





