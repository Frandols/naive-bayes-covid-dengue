import pandas as pd
from pathlib import Path

SYMPTOMS_BINARY = [
    'Dry Cough',
    'sour throat',
    'weakness',
    'breathing problem',
    'drowsiness',
    'pain in chest',
    'change in appetide',
    'Loss of sense of smell',
    'Headache',
    'JointPain',
    'Bleeding',
]


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'body temperature' not in df.columns:
        raise ValueError("El dataset debe contener la columna 'body temperature'")

    df['fiebre'] = df['body temperature'].astype(float).apply(lambda x: 1 if x > 37.5 else 0)

    if df.isnull().any().any():
        raise ValueError('Hay valores nulos en el dataset')

    for col in SYMPTOMS_BINARY:
        if col not in df.columns:
            raise ValueError(f"Falta la columna de síntoma: {col}")
        df[col] = df[col].astype(int)

    required_labels = ['dengue', 'covid19']
    for label in required_labels:
        if label not in df.columns:
            raise ValueError(f"Falta la columna de etiqueta: {label}")
        df[label] = df[label].astype(int)
    
    df['otro'] = 0

    return df[SYMPTOMS_BINARY + ['fiebre'] + required_labels + ['otro']]


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    input_path = root / 'Datasets' / 'merged_covid_dengue.csv'
    output_path = root / 'Datasets' / 'dataset_processed.csv'

    df = pd.read_csv(input_path)
    df_processed = preprocess_data(df)
    df_processed.to_csv(output_path, index=False)
    print(f"Dataset preprocesado guardado en: {output_path}")
