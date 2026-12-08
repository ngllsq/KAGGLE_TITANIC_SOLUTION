import joblib
import pandas as pd
from pathlib import Path


def predict(test_df, models_dir='models'):
    models_dir = Path(models_dir)

    # Load trained objects
    preprocessor = joblib.load(models_dir / 'preprocessor.pkl')
    model = joblib.load(models_dir / 'model.pkl')

    # Preprocessing
    X_test = preprocessor.transform(test_df)

    # Prediction
    predictions = model.predict(X_test)

    return predictions


def create_submission(test_df, predictions, output_path='submission.csv'):
    submission = pd.DataFrame({
        'PassengerId': test_df['PassengerId'],
        'Survived': predictions
    })

    submission.to_csv(output_path, index=False)

    return submission