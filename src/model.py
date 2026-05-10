import joblib
import pandas as pd
from pathlib import Path
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

from .preprocess import SYMPTOMS_BINARY


def train_model(dataset_path: Path, output_path: Path):
    df = pd.read_csv(dataset_path)

    if 'otro' not in df.columns:
        df['otro'] = ((df['dengue'] == 0) & (df['covid19'] == 0)).astype(int)

    X = df[SYMPTOMS_BINARY + ['fiebre']]
    
    df['clase'] = df.apply(lambda row: 'Otro' if row['otro'] == 1 else ('COVID-19' if row['covid19'] == 1 else 'Dengue'), axis=1)
    y = df['clase']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = MultinomialNB()
    model.fit(X_train, y_train)

    print(f"Entrenamiento completo. Conjunto de entrenamiento: {X_train.shape[0]} muestras")
    print(f"Conjunto de prueba: {X_test.shape[0]} muestras")
    print(f"Clases: {model.classes_}")

    joblib.dump(model, output_path)
    print(f"Modelo guardado en: {output_path}")
    return model


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / 'Datasets' / 'dataset_processed.csv'
    output_path = root / 'model' / 'model_nb.pkl'
    output_path.parent.mkdir(exist_ok=True)

    train_model(dataset_path, output_path)
