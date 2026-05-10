# Plan de Implementación: Agente de Diagnóstico COVID-19 vs. Dengue

## Descripción General
Este documento detalla la implementación de un agente basado en **Naive Bayes** para diagnosticar entre COVID-19 y dengue según síntomas reportados. El agente calculará probabilidades en base a un dataset inicial y se actualizará dinámicamente con nuevos casos.

## Estructura del Proyecto
```
Materias/AgenteDengueCovid/
├── Datasets/
│   ├── merged_covid_dengue.csv       # Dataset original
│   ├── dataset_processed.csv         # Dataset preprocesado
│   └── new_cases.csv                  # Casos nuevos para actualizar el modelo
├── src/
│   ├── preprocess.py                # Preprocesamiento de datos
│   ├── model.py                      # Modelo Naive Bayes
│   ├── cli.py                        # Interfaz CLI
│   └── utils.py                      # Funciones auxiliares
├── requirements.txt                   # Dependencias del proyecto
└── planAgenteCovidDengue.md           # Este documento
```

---

## 1. Preprocesamiento del Dataset

### Objetivos
- Convertir la temperatura en categorías discretas (ej: `fiebre` si >37.5°C, `sin_fiebre` si ≤37.5°C).
- Validar que no hay valores nulos o inconsistentes.
- Separar síntomas binarios y etiquetas de diagnóstico.

### Código (`preprocess.py`)
```python
import pandas as pd

# Síntomas en el dataset
síntomas_binarios = [
    'Dry Cough', 'sour throat', 'weakness', 'breathing problem', 
    'drowsiness', 'pain in chest', 'change in appetide', 
    'Loss of sense of smell', 'Headache', 'JointPain', 'Bleeding'
]

def preprocess_data(df):
    # Categorizar temperatura
    df['fiebre'] = df['body temperature'].apply(lambda x: 1 if x > 37.5 else 0)
    
    # Verificar valores nulos
    assert df.isnull().sum().sum() == 0, "Hay valores nulos en el dataset"
    
    # Seleccionar columnas relevantes
    return df[síntomas_binarios + ['dengue', 'covid19']]

# Cargar y preprocesar el dataset
if __name__ == "__main__":
    df = pd.read_csv("/app/Materias/AgenteDengueCovid/Datasets/merged_covid_dengue.csv", skiprows=1)
    df_preprocessed = preprocess_data(df)
    df_preprocessed.to_csv("/app/Materias/AgenteDengueCovid/Datasets/dataset_processed.csv", index=False)
```

---

## 2. Modelo Naive Bayes

### Objetivos
- Entrenar un modelo `MultinomialNB` para síntomas binarios.
- Calcular probabilidades a priori y condicionales.
- Implementar lógica para actualizar el modelo con nuevos casos.

### Código (`model.py`)
```python
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Cargar dataset preprocesado
if __name__ == "__main__":
    df = pd.read_csv("/app/Materias/AgenteDengueCovid/Datasets/dataset_processed.csv")
    X = df[síntomas_binarios]
    y = df['covid19']  # Etiqueta: 1 para COVID-19, 0 para dengue

    # Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Entrenar modelo
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # Guardar modelo
    import joblib
    joblib.dump(model, "/app/Materias/AgenteDengueCovid/model/model_nb.pkl")
```

---

## 3. Interfaz CLI

### Objetivos
- Crear una interfaz CLI que pida síntomas al usuario.
- Mostrar el diagnóstico final (probabilidad de dengue vs. COVID-19).

### Código (`cli.py`)
```python
import pandas as pd
import joblib

def diagnosticar(model, síntomas):
    síntomas_vector = síntomas.values.reshape(1, -1)
    probabilidades = model.predict_proba(síntomas_vector)[0]
    diagnóstico = "COVID-19" if probabilidades[1] > 0.5 else "Dengue"
    return diagnóstico, probabilidades[1]

def main():
    model = joblib.load("/app/Materias/AgenteDengueCovid/model/model_nb.pkl")
    síntomas = pd.DataFrame(columns=síntomas_binarios)
    síntomas.loc[0] = [0] * len(síntomas_binarios)  # Inicializar con 0

    print("Ingrese síntomas (1 si tiene el síntoma, 0 si no):")
    for síntoma in síntomas_binarios:
        síntomas.loc[0, síntoma] = int(input(f"¿{síntoma}? (1/0): "))

    diagnóstico, probabilidad = diagnosticar(model, síntomas)
    print(f"Diagnóstico: {diagnóstico} (Probabilidad: {probabilidad:.2f})")

if __name__ == "__main__":
    main()
```

---

## 4. Guardar y Actualizar Casos

### Objetivos
- Guardar síntomas y diagnóstico real en un archivo CSV.
- Actualizar el modelo con nuevos casos para ajustar probabilidades.

### Código (`utils.py`)
```python
import pandas as pd
import joblib

def guardar_caso(síntomas, diagnóstico, archivo="new_cases.csv"):
    nuevo_caso = síntomas.copy()
    nuevo_caso['diagnóstico'] = diagnóstico
    nuevo_caso.to_csv("/app/Materias/AgenteDengueCovid/Datasets/"+archivo, mode='a', header=not pd.io.common.file_exists("/app/Materias/AgenteDengueCovid/Datasets/"+archivo), index=False)

def actualizar_modelo():
    df = pd.read_csv("/app/Materias/AgenteDengueCovid/Datasets/new_cases.csv")
    X_nuevos = df[síntomas_binarios]
    y_nuevos = df['diagnóstico'].map({"COVID-19": 1, "Dengue": 0})

    model = joblib.load("/app/Materias/AgenteDengueCovid/model/model_nb.pkl")
    model.partial_fit(X_nuevos, y_nuevos, classes=[0, 1])
    joblib.dump(model, "/app/Materias/AgenteDengueCovid/model/model_nb.pkl")
```

---

## 5. Validación del Modelo

### Objetivos
- Usar métricas como precisión y recall para evaluar el modelo.

### Código (`metrics.py`)
```python
from sklearn.metrics import accuracy_score, recall_score
import joblib
import pandas as pd

if __name__ == "__main__":
    model = joblib.load("/app/Materias/AgenteDengueCovid/model/model_nb.pkl")
    df = pd.read_csv("/app/Materias/AgenteDengueCovid/Datasets/dataset_processed.csv")
    X_test = df[síntomas_binarios]
    y_test = df['covid19']

    y_pred = model.predict(X_test)
    print(f"Precisión: {accuracy_score(y_test, y_pred):.2f}")
    print(f"Recall para COVID-19: {recall_score(y_test, y_pred, pos_label=1):.2f}")
```

---

## 6. Dependencias (`requirements.txt`)

```
pandas==2.0.3
scikit-learn==1.3.0
joblib==1.3.2
```

---

## 7. Instrucciones para Ejecutar el Proyecto

### Paso 1: Instalar dependencias
```bash
pip install -r requirements.txt
```

### Paso 2: Preprocesar el dataset
```bash
python src/preprocess.py
```

### Paso 3: Entrenar el modelo
```bash
python -m src.model
```

### Paso 4: Usar la interfaz CLI
```bash
python -m src.cli
```

### Paso 5: Validar el modelo
```bash
python -m src.metrics
```
```python
# Ejemplo en utils.py
guardar_caso(síntomas, "COVID-19")
actualizar_modelo()
```

---

## 8. Notas Adicionales
- **Métricas**: El modelo se evaluará usando precisión y recall para COVID-19.
- **Actualización**: Cada vez que se guarde un nuevo caso, el modelo se actualizará dinámicamente.
- **Estructura**: El proyecto está diseñado para ser modular y fácil de mantener.
