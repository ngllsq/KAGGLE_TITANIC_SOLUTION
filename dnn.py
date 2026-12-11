import random

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_dims=(64, 32),
        activation="relu",
        dropout=0.2,
        batch_norm=True,
        optimizer="adamw",
        learning_rate=0.001,
        weight_decay=0.0001,
        batch_size=32,
        epochs=150,
        scheduler="cosine",
        random_state=42,
        device="cpu",
    ):
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.scheduler = scheduler
        self.random_state = random_state
        self.device = device

    def _get_activation(self):
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(),
            "gelu": nn.GELU(),
            "elu": nn.ELU(),
        }

        if self.activation not in activations:
            raise ValueError(f"Unknown activation: {self.activation}")

        return activations[self.activation]

    def _build_network(self, input_dim):
        layers = []
        previous_dim = input_dim

        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))

            if self.batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            layers.append(self._get_activation())

            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))

            previous_dim = hidden_dim

        # Один логит для бинарной классификации
        layers.append(nn.Linear(previous_dim, 1))

        return nn.Sequential(*layers)

    def fit(self, X, y):
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        torch.set_num_threads(1)

        X_array = np.asarray(X, dtype=np.float32)
        y_array = np.asarray(y)

        self.classes_ = np.unique(y_array)

        if len(self.classes_) != 2:
            raise ValueError("TorchMLPClassifier supports binary classification only.")

        self.device_ = torch.device(self.device)
        self.network_ = self._build_network(
            input_dim=X_array.shape[1]
        ).to(self.device_)

        X_tensor = torch.tensor(X_array, dtype=torch.float32)
        y_tensor = torch.tensor(y_array, dtype=torch.float32).reshape(-1, 1)

        dataset = TensorDataset(X_tensor, y_tensor)

        # BatchNorm
        drop_last = (
            self.batch_norm
            and len(dataset) > self.batch_size
            and len(dataset) % self.batch_size == 1
        )

        generator = torch.Generator()
        generator.manual_seed(self.random_state)

        train_loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=drop_last,
            generator=generator,
        )

        criterion = nn.BCEWithLogitsLoss()

        optimizers = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
            "sgd": torch.optim.SGD,
        }

        if self.optimizer not in optimizers:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")

        optimizer_class = optimizers[self.optimizer]

        optimizer_kwargs = {
            "lr": self.learning_rate,
            "weight_decay": self.weight_decay,
        }

        if self.optimizer == "sgd":
            optimizer_kwargs["momentum"] = 0.9

        optimizer = optimizer_class(
            self.network_.parameters(),
            **optimizer_kwargs,
        )

        if self.scheduler == "cosine":
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.epochs,
            )
        elif self.scheduler in (None, "none"):
            lr_scheduler = None
        else:
            raise ValueError(f"Unknown scheduler: {self.scheduler}")

        self.network_.train()

        for _ in range(self.epochs):
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device_)
                y_batch = y_batch.to(self.device_)

                optimizer.zero_grad()

                logits = self.network_(X_batch)
                loss = criterion(logits, y_batch)

                loss.backward()
                optimizer.step()

            if lr_scheduler is not None:
                lr_scheduler.step()

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "network_")

        X_array = np.asarray(X, dtype=np.float32)
        X_tensor = torch.tensor(X_array, dtype=torch.float32).to(self.device_)

        self.network_.eval()

        with torch.no_grad():
            logits = self.network_(X_tensor)
            positive_probability = torch.sigmoid(logits).cpu().numpy().ravel()

        return np.column_stack(
            [1 - positive_probability, positive_probability]
        )

    def predict(self, X):
        probabilities = self.predict_proba(X)[:, 1]
        class_indices = (probabilities >= 0.5).astype(int)

        return self.classes_[class_indices]