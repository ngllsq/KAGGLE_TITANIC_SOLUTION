from copy import deepcopy

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from models import create_model
from preprocessing import DataPreprocessor


class Ensemble:
    def __init__(
        self,
        members,
        base_preprocessor_params,
        method="average",
        ridge_alpha=1.0,
        n_splits=5,
        shuffle=True,
        random_state=42,
    ):
        self.members = members
        self.base_preprocessor_params = base_preprocessor_params
        self.method = method
        self.ridge_alpha = ridge_alpha
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _make_preprocessor(self, member):
        params = deepcopy(self.base_preprocessor_params)
        params.update(member.get("preprocessor", {}))

        return DataPreprocessor(**params)

    def _fit_member(self, member, X_train, y_train):
        preprocessor = self._make_preprocessor(member)

        X_train_processed = preprocessor.fit_transform(X_train)

        model = create_model(
            model_name=member["name"],
            params=member["params"],
        )

        model.fit(X_train_processed, y_train)

        return preprocessor, model

    @staticmethod
    def _positive_probability(model, X_processed):
        probabilities = model.predict_proba(X_processed)

        return probabilities[:, 1]

    def _get_oof_probabilities(self, X, y):
        cv = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state,
        )

        oof_probabilities = np.zeros((len(X), len(self.members)))
        fold_indices = np.zeros(len(X), dtype=int)

        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
            X_fold_train = X.iloc[train_idx]
            y_fold_train = y.iloc[train_idx]
            X_fold_val = X.iloc[val_idx]

            fold_indices[val_idx] = fold

            for member_idx, member in enumerate(self.members):
                preprocessor, model = self._fit_member(
                    member,
                    X_fold_train,
                    y_fold_train,
                )

                X_fold_val_processed = preprocessor.transform(X_fold_val)

                oof_probabilities[val_idx, member_idx] = (
                    self._positive_probability(
                        model,
                        X_fold_val_processed,
                    )
                )

        return oof_probabilities, fold_indices

    def _create_meta_model(self):
        if self.method == "stacking_linear":
            return LinearRegression()

        if self.method == "stacking_ridge":
            return Ridge(alpha=self.ridge_alpha)

        raise ValueError(
            "Meta-model is available only for stacking_linear "
            "or stacking_ridge."
        )

    def _classes_from_probabilities(self, probabilities):
        return (probabilities >= 0.5).astype(int)

    def _hard_vote(self, probabilities):
        votes = (probabilities >= 0.5).astype(int)

        # Нечётное число моделей предотвращает ничью.
        return (votes.sum(axis=1) > len(self.members) / 2).astype(int)

    def evaluate_cv(self, X, y):
        """
        Возвращает accuracy по фолдам на OOF-предсказаниях.
        """
        oof_probabilities, fold_indices = self._get_oof_probabilities(X, y)

        if self.method == "average":
            predictions = self._classes_from_probabilities(
                oof_probabilities.mean(axis=1)
            )

        elif self.method == "hard_voting":
            predictions = self._hard_vote(oof_probabilities)

        elif self.method in ("stacking_linear", "stacking_ridge"):
            cv = StratifiedKFold(
                n_splits=self.n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state,
            )

            predictions = np.zeros(len(X), dtype=int)

            # Отдельная CV для мета-модели.
            for train_idx, val_idx in cv.split(oof_probabilities, y):
                meta_model = self._create_meta_model()

                meta_model.fit(
                    oof_probabilities[train_idx],
                    y.iloc[train_idx],
                )

                meta_scores = meta_model.predict(
                    oof_probabilities[val_idx]
                )

                predictions[val_idx] = self._classes_from_probabilities(
                    meta_scores
                )

        else:
            raise ValueError(
                "method must be: average, hard_voting, "
                "stacking_linear or stacking_ridge."
            )

        scores = []

        for fold in range(1, self.n_splits + 1):
            fold_mask = fold_indices == fold

            scores.append(
                accuracy_score(
                    y.iloc[fold_mask],
                    predictions[fold_mask],
                )
            )

        return pd.DataFrame({
            "Fold": range(1, self.n_splits + 1),
            "Accuracy": scores,
        })

    def fit(self, X, y):
        """
        Обучает финальные базовые модели на полном train.
        Для stacking обучает meta-model на OOF-признаках.
        """
        if self.method in ("stacking_linear", "stacking_ridge"):
            oof_probabilities, _ = self._get_oof_probabilities(X, y)

            self.meta_model_ = self._create_meta_model()
            self.meta_model_.fit(oof_probabilities, y)

        self.fitted_members_ = []

        for member in self.members:
            preprocessor, model = self._fit_member(member, X, y)

            self.fitted_members_.append({
                "name": member["name"],
                "preprocessor": preprocessor,
                "model": model,
            })

        return self

    def predict(self, X):
        probabilities = []

        for member in self.fitted_members_:
            X_processed = member["preprocessor"].transform(X)

            probabilities.append(
                self._positive_probability(
                    member["model"],
                    X_processed,
                )
            )

        probabilities = np.column_stack(probabilities)

        if self.method == "average":
            return self._classes_from_probabilities(
                probabilities.mean(axis=1)
            )

        if self.method == "hard_voting":
            return self._hard_vote(probabilities)

        if self.method in ("stacking_linear", "stacking_ridge"):
            meta_scores = self.meta_model_.predict(probabilities)

            return self._classes_from_probabilities(meta_scores)

        raise ValueError(f"Unknown method: {self.method}")

    def save(self, path="models/ensemble.pkl"):
        joblib.dump(self, path)