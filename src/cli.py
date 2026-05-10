import joblib
import pandas as pd
from pathlib import Path

from .preprocess import SYMPTOMS_BINARY
from .utils import MODEL_PATH, guardar_caso, actualizar_modelo


def diagnosticar(model, sintomas: pd.Series):
    sintomas_df = sintomas.to_frame().T
    probabilidades = model.predict_proba(sintomas_df)[0]
    clases = model.classes_
    
    resultados = {clase: prob for clase, prob in zip(clases, probabilidades)}
    
    diagnostico = max(resultados, key=resultados.get)
    return diagnostico, resultados[diagnostico]


def leer_sintomas() -> pd.Series:
    sintomas = pd.Series(index=SYMPTOMS_BINARY + ['fiebre'], dtype=int)
    print('Ingrese síntomas (1 si tiene el síntoma, 0 si no):')
    for sintoma in SYMPTOMS_BINARY:
        while True:
            valor = input(f'¿{sintoma}? (1/0): ').strip()
            if valor in ('0', '1'):
                sintomas[sintoma] = int(valor)
                break
            print('Entrada inválida. Use 1 o 0.')

    while True:
        valor = input('¿Tiene fiebre (>37.5°C)? (1/0): ').strip()
        if valor in ('0', '1'):
            sintomas['fiebre'] = int(valor)
            break
        print('Entrada inválida. Use 1 o 0.')

    return sintomas


def confirmar_diagnostico(diagnostico: str) -> str:
    while True:
        respuesta = input(f'El diagnóstico "{diagnostico}" es correcto? (s/n): ').strip().lower()
        if respuesta in ('s', 'n'):
            break
        print('Entrada inválida. Use "s" para sí o "n" para no.')

    if respuesta == 's':
        return diagnostico

    while True:
        actual = input('Ingrese el diagnóstico real (COVID-19/Dengue/Otro): ').strip()
        if actual.lower() in ('covid-19', 'dengue', 'otro'):
            return 'COVID-19' if actual.lower() == 'covid-19' else 'Dengue' if actual.lower() == 'dengue' else 'Otro'
        print('Entrada inválida. Use "COVID-19", "Dengue" o "Otro".')


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelo no encontrado. Ejecute primero src/model.py para entrenar y generar {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    sintomas = leer_sintomas()
    sintomas_df = sintomas.to_frame().T
    diagnostico, probabilidad = diagnosticar(model, sintomas)

    print('\n=== Resultado ===')
    print(f'Diagnóstico: {diagnostico}')
    probabilidades = model.predict_proba(sintomas_df)[0]
    clases = model.classes_
    for clase, prob in zip(clases, probabilidades):
        print(f'Probabilidad de {clase}: {prob:.2f}')

    diagnostico_real = confirmar_diagnostico(diagnostico)
    guardar_caso(sintomas.to_dict(), diagnostico_real)
    actualizar_modelo(nuevo_caso=sintomas.to_dict() | {'diagnóstico': diagnostico_real})
    print(f'Caso guardado y modelo actualizado con el diagnóstico real: {diagnostico_real}')


if __name__ == '__main__':
    main()
