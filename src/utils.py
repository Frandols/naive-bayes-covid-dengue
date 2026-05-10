import pandas as pd
import joblib
from pathlib import Path

from .preprocess import SYMPTOMS_BINARY

BASE_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = BASE_DIR / 'Datasets'
MODEL_PATH = BASE_DIR / 'model' / 'model_nb.pkl'
NEW_CASES_PATH = DATASETS_DIR / 'new_cases.csv'


def guardar_caso(sintomas: dict, diagnostico: str, archivo: Path = NEW_CASES_PATH) -> None:
    nuevo_caso = sintomas.copy()
    nuevo_caso['diagnóstico'] = diagnostico

    archivo.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([nuevo_caso])
    header = not archivo.exists()
    df.to_csv(archivo, mode='a', header=header, index=False)
    print(f"Caso guardado en: {archivo}")


def actualizar_modelo(archivo: Path = NEW_CASES_PATH, modelo: Path = MODEL_PATH, nuevo_caso: dict | None = None) -> None:
    if nuevo_caso is None:
        if not archivo.exists():
            raise FileNotFoundError(f"No existe el archivo de nuevos casos: {archivo}")
        df = pd.read_csv(archivo)
    else:
        df = pd.DataFrame([nuevo_caso])

    expected_columns = SYMPTOMS_BINARY + ['fiebre']
    for col in expected_columns:
        if col not in df.columns:
            raise ValueError(f"Falta la columna de síntoma en los nuevos casos: {col}")

    if 'diagnóstico' not in df.columns:
        raise ValueError("El archivo de nuevos casos debe contener la columna 'diagnóstico'")

    X_nuevos = df[expected_columns]
    y_nuevos = df['diagnóstico']
    if y_nuevos.isnull().any():
        raise ValueError("Los valores de 'diagnóstico' deben ser 'Otro', 'COVID-19' o 'Dengue'")

    model = joblib.load(modelo)
    model.partial_fit(X_nuevos, y_nuevos, classes=model.classes_)
    joblib.dump(model, modelo)
    print(f"Modelo actualizado con {len(df)} nuevos casos.")
