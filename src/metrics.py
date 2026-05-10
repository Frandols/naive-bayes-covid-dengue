import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, recall_score

from .preprocess import SYMPTOMS_BINARY
from .utils import MODEL_PATH


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / 'Datasets' / 'dataset_processed.csv'

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelo no encontrado. Ejecute primero src/model.py para entrenar y generar {MODEL_PATH}")

    df = pd.read_csv(dataset_path)
    X_test = df[SYMPTOMS_BINARY + ['fiebre']]
    y_test = df['covid19']

    model = joblib.load(MODEL_PATH)
    y_pred = model.predict(X_test)

    print(f'Precisión: {accuracy_score(y_test, y_pred):.2f}')
    print(f'Recall para COVID-19: {recall_score(y_test, y_pred, pos_label=1):.2f}')
