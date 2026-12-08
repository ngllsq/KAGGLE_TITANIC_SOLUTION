import numpy as np
import pandas as pd

from feature_engineering import FeatureEngineer
from sklearn.preprocessing import (
    PowerTransformer, 
    OneHotEncoder, 
    MinMaxScaler, 
    StandardScaler
)

# class BaselinePreprocessor:

#     def __init__(self):
#         self.num_columns = [
#             'Pclass', 'Age', 'SibSp', 'Parch', 'Fare',
#         ]

#         self.cat_columns = [
#             'Sex', 'Embarked', 'Title', 'TicketPrefix', 'Deck'
#         ]

#     def fit(self, X_train):
#         X = BaselineEngineer().transform(X_train)

#         # Missing values: numerical columns
#         self.num_medians = X[self.num_columns].median()
#         X[self.num_columns] = X[self.num_columns].fillna(self.num_medians)

#         # Missing values: Embarked
#         self.embarked_mode = X['Embarked'].mode().iloc[0]
#         X['Embarked'] = X['Embarked'].fillna(self.embarked_mode)

#         X[self.cat_columns] = X[self.cat_columns].fillna('Unknown')

#         # One-Hot Encoding
#         self.encoder = OneHotEncoder(drop='first', handle_unknown='ignore')
#         self.encoder.fit(X[self.cat_columns])

#         # Scaling
#         self.scaler = MinMaxScaler()
#         self.scaler.fit(X[self.num_columns])

#         return self

#     def transform(self, df):
#         X = BaselineEngineer().transform(df)

#         # Missing values
#         X[self.num_columns] = X[self.num_columns].fillna(self.num_medians)
#         X['Embarked'] = X['Embarked'].fillna(self.embarked_mode)
#         X[self.cat_columns] = X[self.cat_columns].fillna('Unknown')

#         # Encoding
#         encoded = self.encoder.transform(X[self.cat_columns])

#         if hasattr(encoded, 'toarray'):
#             encoded = encoded.toarray()

#         encoded_df = pd.DataFrame(
#             encoded,
#             columns=self.encoder.get_feature_names_out(self.cat_columns),
#             index=X.index
#         )

#         # Scaling
#         scaled = self.scaler.transform(X[self.num_columns])

#         scaled_df = pd.DataFrame(
#             scaled,
#             columns=self.num_columns,
#             index=X.index
#         )

#         # Combine numerical and categorical features
#         X_processed = pd.concat([scaled_df, encoded_df], axis=1)

#         return X_processed

#     def fit_transform(self, X_train):
#         self.fit(X_train)
#         return self.transform(X_train)



class DataPreprocessor:

    def __init__(
        self, 
        scale=False, 
        log_transform=False,
        age_strategy='median',
        fare_strategy='median',
        use_cabin_features=True, 
        use_ticket_features=True
    ):
        self.scale = scale
        self.log_transform = log_transform
        self.age_strategy = age_strategy
        self.fare_strategy = fare_strategy
        self.use_cabin_features = use_cabin_features
        self.use_ticket_features = use_ticket_features

        self.num_columns = [
            'Pclass', 'Age', 'SibSp', 'Parch', 'Fare'
        ]

        self.cat_columns = [
            'Title', 'Sex', 'Embarked'
        ]

        if self.use_cabin_features:
            self.cat_columns+=['Deck']

        if self.use_ticket_features:
            self.num_columns+=['TicketGroupSize'] #TicketNumber
            self.cat_columns+=['TicketPrefix']

    def fit(self, df_train):
        X = FeatureEngineer().transform(df_train)

        # Missing values: Age
        if self.age_strategy == 'median':
            self.age_median = X.Age.median()
            X.Age = X.Age.fillna(self.age_median)

        elif self.age_strategy == 'min+mean':
            self.age_fill_value = np.min(X.Age) - np.mean(X.Age)
            X.Age = X.Age.fillna(self.age_fill_value)

        # # Missing values: TicketNumber
        # if self.use_ticket_features:
        #     self.ticket_number_median = X.TicketNumber.median()
        #     X.TicketNumber = X.TicketNumber.fillna(self.ticket_number_median)

        # Missing values: Fare
        self.fare_median = X.Fare.median()

        if self.fare_strategy == 'median':
            X.Fare = X.Fare.fillna(self.fare_median)

        elif self.fare_strategy == 'group_median':
            keys = pd.MultiIndex.from_frame(X[['Pclass', 'Sex']])
            self.fare_medians = X.groupby(["Pclass", "Sex"])["Fare"].median()
            group_medians = self.fare_medians.reindex(keys).to_numpy()

            X.Fare = X.Fare.fillna(pd.Series(group_medians, index=X.index))
            X.Fare = X.Fare.fillna(self.fare_median)

        # Missing values: Embarked
        self.embarked_mode = X.Embarked.mode().iloc[0]
        X.Embarked = X.Embarked.fillna(self.embarked_mode)


        # Distribution transformation 
        if self.log_transform == 'log':
            X.Fare = np.log1p(X.Fare)
        elif self.log_transform == 'yeo-johnson':
            self.power_transformer = PowerTransformer(method='yeo-johnson', standardize=False)
            X.Fare = self.power_transformer.fit_transform(X[['Fare']])
        

        # One-Hot encoding
        self.encoder = OneHotEncoder(drop='first', handle_unknown='ignore')
        self.encoder.fit(X[self.cat_columns])

        # Scaling
        if self.scale == 'MinMaxScaler':
            self.scaler = MinMaxScaler().fit(X[self.num_columns])
        if self.scale == 'StandardScaler':
            self.scaler = StandardScaler().fit(X[self.num_columns])

        return self

    def transform(self, df):
        X = FeatureEngineer().transform(df)

        # Missing values: Age 
        if self.age_strategy == 'median':
            X.Age = X.Age.fillna(self.age_median)
        elif self.age_strategy == 'min+mean':
            X.Age = X.Age.fillna(self.age_fill_value)

        # # Missing values: TicketNumber
        # if self.use_ticket_features:
        #     X.TicketNumber = X.TicketNumber.fillna(self.ticket_number_median)

        # Missing values: Fare
        if self.fare_strategy == 'median':
            X.Fare = X.Fare.fillna(self.fare_median)

        elif self.fare_strategy == 'group_median':
            keys = pd.MultiIndex.from_frame(X[['Pclass', 'Sex']])
            group_medians = self.fare_medians.reindex(keys).to_numpy()
            X.Fare = X.Fare.fillna(pd.Series(group_medians, index=X.index))

            # if there are no values features for grouping
            X.Fare = X.Fare.fillna(self.fare_median)

        # Missing values: Embarked
        X.Embarked = X.Embarked.fillna(self.embarked_mode)

        # Distribution transform
        if self.log_transform == 'log':
            X.Fare = np.log1p(X.Fare)
        elif self.log_transform == 'yeo-johnson':
            X.Fare = self.power_transformer.transform(X[['Fare']])

        # Encoding
        encoded = self.encoder.transform(X[self.cat_columns])

        if hasattr(encoded, 'toarray'):
            encoded = encoded.toarray()

        encoded_df = pd.DataFrame(
            encoded,
            columns = self.encoder.get_feature_names_out(),
            index = X.index
        ) 

        # Scaling
        if self.scale == 'MinMaxScaler':
            scaled = self.scaler.transform(X[self.num_columns])
            scaled_df = pd.DataFrame(
                scaled,
                columns=self.num_columns,
                index=X.index
            )
        elif self.scale == 'StandardScaler':
            scaled = self.scaler.transform(X[self.num_columns])
            scaled_df = pd.DataFrame(
                scaled,
                columns=self.num_columns,
                index=X.index
            )
        else:
            scaled_df = X[self.num_columns].copy()

        # Combine numerical and categorical features
        X_processed = pd.concat([scaled_df, encoded_df], axis=1)

        return X_processed 

    def fit_transform(self, X_train):
        self.fit(X_train)
        return self.transform(X_train)