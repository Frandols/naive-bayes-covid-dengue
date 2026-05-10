# Funcionamiento del Proyecto Agente COVID-19 vs Dengue

---

## Pregunta 1: Explicación general del proyecto

**Usuario:** necesito una explicacion detallada del proyecto

**Respuesta:** Este proyecto implements un agente de diagnóstico médico basado en aprendizaje automático (Naive Bayes) para distinguir entre COVID-19 y Dengue según los síntomas reportados por un paciente.

### Estructura del Proyecto

| Directorio/Archivo           | Descripción                                                         |
| ---------------------------- | ------------------------------------------------------------------- |
| **Datasets/**                | Contiene los datos: originales, preprocesados y casos nuevos        |
| **src/**                     | Código fuente en Python (preprocesamiento, modelo, CLI, utilidades) |
| **model/**                   | Almacena el modelo entrenado serializado (.pkl)                     |
| **requirements.txt**         | Dependencias del proyecto                                           |
| **planAgenteCovidDengue.md** | Documentación técnica del proyecto                                  |

### Flujo de Funcionamiento

1. **Preprocesamiento** (`preprocess.py`): Convierte la temperatura corporal en categoría binaria (fiebre >37.5°C) y valida datos nulos.

2. **Entrenamiento** (`model.py`): Usa el algoritmo **MultinomialNB** (Naive Bayes Multinomial) para aprender patrones de síntomas entre pacientes con COVID-19 y Dengue.

3. **Interfaz CLI** (`cli.py`): Permite al usuario ingresar síntomas uno por uno y obtiene un diagnóstico con probabilidad.

4. **Interfaz GUI** (`gui.py`): Proporciona una interfaz gráfica con checkboxes para síntomas en español, diagnóstico visual y confirmación del diagnóstico real.

5. **Actualización Dinámica** (`utils.py`): Guarda nuevos casos diagnosticados y re-entrena el modelo con `partial_fit()` para mejorar su precisión con el tiempo.

6. **Validación** (`metrics.py`): Calcula precisión y recall para evaluar el rendimiento.

### Síntomas Utilizados (11 binarios + fiebre)

- Tos seca, dolor de garganta, debilidad, problemas respiratorios
- Somnolencia, dolor en el pecho, cambio en el apetito
- pérdida de olfato, dolor de cabeza, dolor articular, sangrado
- Fiebre (>37.5°C)

### Traducciones y Preguntas en Español

La interfaz gráfica incluye preguntas en español para cada síntoma:

- Dry Cough → ¿Tiene tos seca?
- sour throat → ¿Tiene dolor de garganta?
- weakness → ¿Siente debilidad?
- breathing problem → ¿Tiene problemas respiratorios?
- drowsiness → ¿Siente somnolencia?
- pain in chest → ¿Tiene dolor en el pecho?
- change in appetide → ¿Ha cambiado su apetito?
- Loss of sense of smell → ¿Ha perdido el sentido del olfato?
- Headache → ¿Tiene dolor de cabeza?
- JointPain → ¿Tiene dolor articular?
- Bleeding → ¿Tiene sangrado?
- fiebre → ¿Tiene fiebre (>37.5°C)?

### Cómo Ejecutar

```bash
pip install -r requirements.txt
python src/preprocess.py       # Preprocesar datos
python -m src.model            # Entrenar modelo
python -m src.cli              # Usar interfaz CLI de diagnóstico
python -m src.gui              # Usar interfaz gráfica de diagnóstico
```

python -m src.metrics # Evaluar modelo

````

---

## Pregunta 4: Implementación de la tercera opción "Otro"

**Usuario:** ahora necesito que hay una 3ra opcion al diagnostico que sea como "otro" ya que puede que sea otra enfermedad que no sea ni covid ni dengue. Como se implementaria?

**Respuesta:** Se ha implementado la opción "Otro" para el diagnóstico actualizando el sistema para manejar 3 clases en lugar de 2.

### Cambios realizados:

#### 1. **Preprocesamiento** (`preprocess.py`)
- Agregado nuevo atributo `otro = 0` por defecto en el dataset procesado
- El dataset ahora incluye 4 etiquetas: ['dengue', 'covid19', 'otro']

#### 2. **Modelo** (`model.py`)
- Cambiado de clasificación binaria a **trimulticlase**
- Ahora entrena con 3 clases: `'Dengue'`, `'COVID-19'`, `'Otro'`
- El modelo MultinomialNB ahora puede aprender patrones específicos para "Otro"

#### 3. **Interfaz CLI** (`cli.py`)
- `diagnosticar()`: Ahora selecciona la clase con mayor probabilidad entre las 3 opciones
- `confirmar_diagnostico()`: Acepta 3 valores: `"COVID-19"`, `"Dengue"`, `"Otro"`
- Muestra las 3 probabilidades en lugar de solo 2

#### 4. **Utilidades** (`utils.py`)
- Actualizado mapeo de valores: `'Otro'` → `2`, `'COVID-19'` → `1`, `'Dengue'` → `0`
- Parametro `classes=[0, 1, 2]` en `partial_fit()` para actualizar con 3 clases

### Nuevos síntomas potenciales para "Otro"
El modelo ahora puede diferenciar entre:
- **Dengue**: Fiebre alta, dolor articular, sangrado
- **COVID-19**: Fiebre, tos seca, pérdida de olfato
- **Otro**: Cualquier otra combinación que no corresponda claramente a los dos anteriores

### Cómo funciona el cambio

El sistema ahora Calcula:
```python
probabilidades = model.predict_proba(sintomas)[0]
# ejemplo: [0.1, 0.6, 0.3] -> Dengue: 10%, COVID-19: 60%, Otro: 30%
diagnostico = 'COVID-19'  # Máxima probabilidad
````

La decisión automática toma la clase con mayor probabilidad, pero el usuario puede corregir si es necesario, y el modelo aprende de su corrección.

### Reentrenamiento requerido

Como se cambió de 2 a 3 clases, necesitas:

```bash
python -m src.preprocess   # Preprocesar con nuevo formato
python -m src.model        # Entrenar nuevo modelo con 3 clases
```

Después de eso, el CLI funcionará correctamente con la opción "Otro".

---

## Pregunta 2: Cómo recalcula las probabilidades con nuevos casos

**Usuario:** como hace para recalcular las probabilidades con los nuevos casos?

**Respuesta:** El mecanismo usa `partial_fit()` de scikit-learn, que es el método clave para el aprendizaje incremental.

### Flujo en `utils.py:24-47`

1. **Carga los nuevos casos** desde `new_cases.csv`
2. **Extrae las características** (síntomas) y etiquetas (diagnóstico)
3. **Mapea el diagnóstico**: `'COVID-19'` → `1`, `'Dengue'` → `0`
4. **Recalcula probabilidades** con `partial_fit()`:
   ```python
   model.partial_fit(X_nuevos, y_nuevos, classes=[0, 1])
   ```
5. **Guarda el modelo actualizado**

### ¿Qué hace `partial_fit()` internamente?

- **No reentrena desde cero**: usa los contadores previamente aprendidos
- **Actualiza las tablas de probabilidades condicionales** P(síntoma | clase) para cada síntoma
- **Recalcula las probabilidades a priori** P(COVID-19) y P(Dengue) basándose en la nueva proporción de casos

### Ejemplo concreto

Si llega un nuevo caso con sangrado y se diagnostica COVID-19, el modelo:

1. Incrementa el contador de COVID-19
2. Actualiza P(sangrado=1 | COVID-19) con el nuevo dato
3. Recalcula P(COVID-19 | síntomas) usando la fórmula de Bayes

---

## Pregunta 3: Se recalcula automáticamente o hay que llamar una función?

**Usuario:** claro una vez que guarda un diagnostico nuevo lo recalcula solo o hay que llamar a una funcion?

**Respuesta:** **Se recalcula automáticamente.** No necesitas llamar a nada manualmente.

En `cli.py:67-70`, justo después de confirmar el diagnóstico:

```python
diagnostico_real = confirmar_diagnostico(diagnostico)  # Pregunta si el diagnóstico es correcto
guardar_caso(sintomas.to_dict(), diagnostico_real)      # Guarda en new_cases.csv
actualizar_modelo(nuevo_caso=...)                       # ← Recalcula inmediatamente
```

### Flujo completo en el CLI

1. Ingresas tus síntomas
2. El modelo muestra el diagnóstico con probabilidades
3. **Te pregunta**: "¿El diagnóstico es correcto?"
4. Si dices que sí → guarda ese caso y actualiza el modelo
5. Si dices que no → ingresas el diagnóstico real y también actualiza

Así que cada vez que usas el CLI y confirmas un caso, el modelo se recalcula **en el mismo momento**. No hay paso adicional.
