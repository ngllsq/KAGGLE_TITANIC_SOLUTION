
import pandas as pd
from pathlib import Path
from datetime import datetime
import json


def save_experiment(
    model_name,
    model_params,
    preprocessor_params,
    cv_results,
    output_path='experiments.csv'
):
    experiment = {
        'date': datetime.now().isoformat(timespec='seconds'),
        'model': model_name,
        'model_params': json.dumps(model_params),
        'preprocessor_params': json.dumps(preprocessor_params),
        'mean_accuracy': cv_results['Accuracy'].mean(),
        'std_accuracy': cv_results['Accuracy'].std()
    }

    # Сохраняем Accuracy каждого фолда
    for _, row in cv_results.iterrows():
        fold = int(row['Fold'])
        experiment[f'fold_{fold}_accuracy'] = row['Accuracy']

    results = pd.DataFrame([experiment])

    file_exists = Path(output_path).exists()

    results.to_csv(
        output_path,
        mode='a',
        header=not file_exists,
        index=False
    )
