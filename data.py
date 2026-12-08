import pandas as pd 

from sklearn.model_selection import train_test_split

from omegaconf import OmegaConf
cfg = OmegaConf.load('config.yaml')

class Dataset:

    def load(filepath, sep=','):
        return pd.read_csv(filepath, sep=sep)

    def train_val_split(df_train, target):
        train_data, val_data = train_test_split(
            df_train, 
            train_size=cfg.data.train_size, 
            random_state=42,
            stratify=df_train[target]
            )

        X_train, y_train, X_val, y_val = (
            train_data.drop(columns=target),
            train_data[target],
            val_data.drop(columns=target),
            val_data[target]
        )
        return X_train, y_train, X_val, y_val
