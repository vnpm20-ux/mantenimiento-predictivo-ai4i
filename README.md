# ¿La máquina fallará? Mantenimiento predictivo con FastAPI, Docker y Render

Proyecto integrador del Módulo VII (Machine Learning Engineering y MLOps con Docker). Servicio que recibe mediciones de una máquina y estima si presenta una falla (`Machine failure`). El modelo se entrena con scikit-learn, se guarda como `.pkl`, se sirve con FastAPI, se empaqueta con Docker y se publica en Render desde GitHub.

La metodología sigue la del curso: Pipeline con `ColumnTransformer`, validación cruzada estratificada de 5 folds, evaluación final en un conjunto de prueba reservado y un artefacto `.pkl` con el Pipeline y sus metadatos, igual que en el proyecto `mlops_project` de churn.

**URL pública (Render):** https://mantenimiento-predictivo-ai4i.onrender.com

> En el plan gratuito de Render el servicio se duerme tras un rato sin uso; la primera petición puede tardar cerca de un minuto en responder.
- Documentación interactiva: `https://mantenimiento-predictivo-ai4i.onrender.com/docs`
- Estado: `https://mantenimiento-predictivo-ai4i.onrender.com/health`

---

## 1. Dataset: fuente y naturaleza

- **Nombre:** AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository.
- **Ficha y descarga:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- **Cita:** Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
- **Licencia:** Creative Commons Attribution 4.0 (CC BY 4.0). Permite redistribuir con atribución, por eso el CSV se incluye sin cambios en `data/ai4i2020.csv`.

**Importante: el dataset es sintético.** UCI aclara que fue generado para reflejar datos industriales reales de mantenimiento predictivo. Es un dataset real en el sentido de que está publicado y documentado, pero **sus filas no son mediciones tomadas de una fábrica**: fueron simuladas. Por eso las métricas sirven para aprender el flujo de MLOps, no para afirmar que el modelo predice averías reales.

### Exploración

| Aspecto | Resultado |
|---|---|
| Dimensiones | 10.000 filas x 14 columnas |
| Valores nulos | 0 |
| Filas duplicadas | 0 |
| Clase 0 (no falla) | 9.661 (96,61 %) |
| Clase 1 (falla) | 339 (3,39 %) |
| Type | L: 6.000, M: 2.997, H: 1.003 |

Las fallas son muy poco frecuentes: el dataset está **fuertemente desbalanceado**.

## 2. Objetivo y variables

- **Objetivo (y):** `Machine failure` (0 = no falla, 1 = falla). Clasificación binaria.
- **Predictores (X):**

| Variable | Unidad | Campo en la API |
|---|---|---|
| Type (calidad del producto: L, M, H) | categoría | `Type` |
| Air temperature | K | `air_temperature_k` |
| Process temperature | K | `process_temperature_k` |
| Rotational speed | rpm | `rotational_speed_rpm` |
| Torque | Nm | `torque_nm` |
| Tool wear | min | `tool_wear_min` |

- **Excluidas para evitar fuga de información:**
  - `UDI` y `Product ID`: identificadores, no describen el estado de la máquina.
  - `TWF`, `HDF`, `PWF`, `OSF`, `RNF`: modos de falla. Si alguno vale 1, la máquina falló, así que revelan la respuesta.

## 3. Modelo

El entrenamiento está en `src/train.py` y explicado paso a paso, con gráficos, en `notebooks/01_entrenamiento_ai4i.ipynb`.

1. Carga el CSV con pandas y revisa dimensiones, tipos, nulos, duplicados y balance de clases.
2. Separa X e y y usa `train_test_split(test_size=0.20, random_state=42, stratify=y)`.
3. Construye un `Pipeline` con el mismo preprocesamiento para todos los modelos:
   - Numéricas: `SimpleImputer(strategy="median")` + `StandardScaler`.
   - `Type`: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
4. **Compara cuatro algoritmos** con **validación cruzada estratificada de 5 folds** solo dentro de `X_train`, todos con `class_weight="balanced"`: regresión logística, árbol de decisión, Random Forest y Gradient Boosting (`HistGradientBoostingClassifier`).
5. Para cada uno elige el **umbral de decisión** con predicciones fuera de fold de esa misma validación cruzada, maximizando **F2** (pesa el recall el doble que la precisión), y se queda con el modelo de **mayor F2**. El conjunto de prueba no participa en ninguna de estas decisiones.
6. Entrena el Pipeline ganador con todo `X_train` y lo evalúa una sola vez en `X_test`.
7. Exporta con joblib el artefacto `models/modelo_falla.pkl`, un diccionario con `model` (Pipeline completo), `features`, `target`, `positive_class`, `threshold`, `model_name` y `sklearn_version`.

La API carga ese artefacto una sola vez al arrancar; no reentrena en cada petición.

### Comparación de algoritmos (validación cruzada de 5 folds, solo train)

| Algoritmo | F1 (umbral 0,5) | ROC AUC | PR AUC | Umbral F2 | **F2** | Recall | Precision |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting (elegido)** | 0,7161 | 0,9696 | 0,7926 | 0,40 | **0,7609** | 0,8007 | 0,6345 |
| Random Forest | 0,6279 | 0,9707 | 0,7382 | 0,26 | 0,7431 | 0,8155 | 0,5484 |
| Árbol de decisión | 0,6086 | 0,8736 | 0,6282 | 0,79 | 0,6941 | 0,7601 | 0,5150 |
| Regresión logística | 0,2346 | 0,8965 | 0,4409 | 0,79 | 0,4988 | 0,5904 | 0,3077 |

Recall y precision están medidos con el umbral F2 de cada modelo. Gradient Boosting y Random Forest detectan casi las mismas fallas, pero Gradient Boosting da bastantes menos falsas alarmas (más precision y mayor PR AUC). La regresión logística queda muy por debajo porque la relación entre las variables y la falla no es lineal (por ejemplo, la falla por potencia aparece tanto con potencia muy baja como muy alta).

### Validación cruzada del modelo elegido (5 folds, umbral 0,5)

| Métrica | Promedio | Desv. estándar |
|---|---|---|
| Accuracy | 0,9794 | 0,0038 |
| Precision | 0,6723 | 0,0505 |
| Recall | 0,7677 | 0,0614 |
| F1 | 0,7161 | 0,0494 |
| ROC AUC | 0,9696 | 0,0148 |

Umbral elegido por F2: **0,40**.

### Conjunto de prueba (2.000 filas, 68 fallas)

| Métrica (clase falla) | Umbral 0,5 | **Umbral final 0,40** |
|---|---|---|
| Accuracy | 0,9790 | 0,9760 |
| Precision | 0,6625 | 0,6111 |
| **Recall** | 0,7794 | **0,8088** |
| F1 | 0,7162 | 0,6962 |
| ROC AUC | 0,9691 | 0,9691 |
| Fallas no detectadas (FN) | 15 de 68 | **13 de 68** |
| Falsas alarmas (FP) | 27 | 35 |

Matriz de confusión del modelo final (filas = real, columnas = predicho):

|  | Pred 0 | Pred 1 |
|---|---|---|
| **Real 0** | 1.897 | 35 |
| **Real 1** | 13 | 55 |

Como referencia, el Random Forest con su umbral (0,26) detectaba en prueba las mismas 55 fallas, pero con 48 falsas alarmas en lugar de 35.

La salida completa está en `models/salida_entrenamiento.txt` y las métricas en `models/metrics.json`.

## 4. Reflexión

**Por qué no basta la accuracy.** Un modelo que siempre responda "no falla" tendría 96,6 % de accuracy y no detectaría ninguna falla. Por eso se reportan precision, recall, F1 y la matriz de confusión para la clase falla.

**El costo de no detectar una falla.** Un falso negativo es una máquina que se avería sin aviso: paro de línea no planificado, producción perdida, piezas dañadas, reparaciones de emergencia y posibles riesgos para las personas. Un falso positivo cuesta una inspección que resultó innecesaria. Como el primer error es mucho más caro, se eligió un umbral que prioriza el **recall**: las fallas no detectadas bajan de 15 a 13, a cambio de pasar de 27 a 35 falsas alarmas. El ROC AUC no cambia (0,969) porque solo se mueve el punto de corte, no la capacidad del modelo de ordenar los casos. El umbral y el algoritmo se eligieron dentro de la validación cruzada, sin mirar el conjunto de prueba.

**Por qué Gradient Boosting.** Se probaron varios algoritmos con el mismo preprocesamiento y la misma validación cruzada, como se recomendó en clase. Gradient Boosting obtuvo el mayor F2: con un recall parecido al de Random Forest, genera menos inspecciones innecesarias. Su desviación entre folds es similar a la de Random Forest, así que no es un resultado de un solo fold afortunado.

**Sobre las variables.** El modelo usa solo mediciones disponibles antes de saber si hubo falla. Torque, velocidad de rotación, desgaste de la herramienta y temperaturas son las señales más relacionadas con los modos de falla del dataset (sobreesfuerzo, potencia, disipación de calor y desgaste). Los modos de falla se excluyeron porque harían que el modelo pareciera casi perfecto sin aprender nada útil.

**Límites.**
- AI4I es sintético y educativo: estas métricas no demuestran que el modelo pueda predecir averías reales.
- Solo 68 fallas en prueba: las métricas tienen bastante variabilidad (ver la desviación estándar entre folds).
- El modelo ve una sola medición por máquina, sin historia en el tiempo, y no estima cuánto falta para la falla.
- Una parte de las fallas (RNF, fallas aleatorias) no se puede predecir con estas variables.
- La probabilidad es una estimación del modelo, no una certeza ni un diagnóstico técnico.

**Qué faltaría para usarlo en una fábrica.**
- Datos reales de los equipos (sensores, historial de mantenimiento y de averías) con su contexto de operación.
- Validación temporal: entrenar con el pasado y evaluar con meses posteriores, no con una partición aleatoria.
- Definir con el área de mantenimiento el costo real de cada error para fijar el umbral.
- Revisión experta y evaluación de seguridad antes de tomar decisiones con el modelo.
- Monitoreo en producción (registro de predicciones, deriva de datos, desempeño real), reentrenamiento periódico, versionado del modelo y autenticación en la API.
- Una predicción nunca debe reemplazar la inspección técnica.

## 5. Estructura del proyecto

```
.
├── api/
│   ├── __init__.py
│   └── main.py                     # API FastAPI
├── data/ai4i2020.csv               # dataset de UCI (CC BY 4.0)
├── ejemplos/ejemplos_predict.json  # entradas de prueba y resultados
├── models/
│   ├── modelo_falla.pkl            # artefacto: Pipeline + metadatos
│   ├── metrics.json                # métricas de validación cruzada y prueba
│   └── salida_entrenamiento.txt    # salida completa de train.py
├── notebooks/01_entrenamiento_ai4i.ipynb  # entrenamiento explicado con gráficos
├── src/train.py                    # entrenamiento reproducible en un comando
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── requirements.txt                # dependencias de la API y del entrenamiento
├── requirements-notebook.txt       # extras para abrir el notebook
└── README.md
```

## 6. Ejecución local

Python 3.11 (la misma versión de la imagen Docker). `requirements.txt` fija scikit-learn 1.6.1, la versión con la que se entrenó el `.pkl`. Desde la carpeta raíz:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# (opcional) reentrenar el modelo
python src/train.py

# levantar la API
uvicorn api.main:app --reload
```

Abrir http://127.0.0.1:8000/docs

Para el notebook: `pip install -r requirements-notebook.txt` y abrir `notebooks/01_entrenamiento_ai4i.ipynb`.

## 7. Endpoints

| Ruta y método | Propósito |
|---|---|
| `GET /` | Bienvenida y enlace a `/docs` |
| `GET /health` | Confirma que el servicio está activo y que cargó el modelo |
| `GET /model-info` | Objetivo, variables, estimador, parámetros, umbral y versión de scikit-learn |
| `POST /predict` | Recibe mediciones y devuelve clase y probabilidad de falla |

### Ejemplo de petición a `/predict`

```json
{
  "Type": "L",
  "air_temperature_k": 300.5,
  "process_temperature_k": 310.2,
  "rotational_speed_rpm": 1300,
  "torque_nm": 65.0,
  "tool_wear_min": 220
}
```

Respuesta:

```json
{
  "prediction": 1,
  "result": "Falla",
  "failure_probability": 0.9985,
  "threshold": 0.4,
  "model_version": "1.1.0",
  "warning": "Estimación de un modelo entrenado con datos sintéticos; no reemplaza la inspección técnica."
}
```

Esta entrada es **inventada como ejemplo de prueba** (alto torque, baja velocidad y mucho desgaste). Más ejemplos, también marcados como inventados, en `ejemplos/ejemplos_predict.json`.

**Validación:** `Type` solo acepta `L`, `M` o `H`, y cada medición tiene límites que cubren con holgura los rangos del dataset (por ejemplo, temperatura del aire entre 290 y 310 K). Si falta un campo o un valor está fuera de rango, la API responde `422` con el detalle del error.

Desde PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" `
  -Body '{"Type":"M","air_temperature_k":298.1,"process_temperature_k":308.6,"rotational_speed_rpm":1551,"torque_nm":42.8,"tool_wear_min":0}'
```

## 8. Docker

Con Docker:

```bash
docker build -t mantenimiento-api .
docker run --rm -p 8000:10000 -e PORT=10000 mantenimiento-api
```

O con Docker Compose:

```bash
docker compose up -d --build
docker compose logs -f
docker compose down
```

Abrir http://localhost:8000/docs. El contenedor usa `python:3.11-slim`, instala `requirements.txt`, copia `api/` y `models/`, y Uvicorn escucha en `0.0.0.0` y en el puerto de la variable `PORT` (10000 por defecto, igual que Render).

## 9. Despliegue en Render

1. En Render: **New > Web Service** y conectar este repositorio de GitHub.
2. Branch `main`. Render detecta el `Dockerfile` en la raíz y usa el runtime **Docker**.
3. No hace falta configurar el puerto: Render define `PORT` (10000) y el contenedor lo usa.
4. Desplegar, revisar los logs y probar `/health`, `/docs` y `/predict` desde la URL pública.
5. URL pública: https://mantenimiento-predictivo-ai4i.onrender.com (probados `/health`, `/docs`, `/model-info` y `/predict`).

## 10. Lista de verificación

- [x] Cité UCI y expliqué que el dataset es sintético.
- [x] Excluí identificadores y columnas que filtran la etiqueta.
- [x] Informé recall, precision, F1 y matriz de confusión para fallas.
- [x] Guardé y cargué el pipeline completo.
- [x] La API valida entradas y devuelve JSON claro.
- [x] GitHub no contiene secretos ni entorno virtual.
- [x] Docker usa 0.0.0.0 y PORT.
- [x] Render está desplegado y probé sus endpoints.
