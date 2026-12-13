"""
API de inferencia para mantenimiento predictivo (AI4I 2020).

Misma estructura que el proyecto integrador del Módulo VII (mlops_project):
el artefacto se carga UNA sola vez al iniciar, Pydantic valida la entrada,
un DataFrame conserva nombres y orden de columnas, y predict_proba produce
la probabilidad de falla.

Ejecución (desde la carpeta raíz del proyecto):
    uvicorn api.main:app --reload
    http://127.0.0.1:8000/docs
"""

from pathlib import Path
from typing import Literal
import logging

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------
# Configuración y carga del artefacto
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "modelo_falla.pkl"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mantenimiento-api")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo: {MODEL_PATH}. Ejecuta primero: python src/train.py"
    )

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
FEATURES = artifact["features"]
THRESHOLD = artifact["threshold"]

app = FastAPI(
    title="API de Mantenimiento Predictivo (AI4I 2020)",
    description=(
        "Estima si una máquina presenta una falla (Machine failure) a partir de sus mediciones. "
        "Modelo entrenado con el dataset sintético AI4I 2020 (UCI). "
        "La probabilidad es una estimación del modelo, no una certeza ni un diagnóstico técnico."
    ),
    version="1.1.0",
    docs_url=None,  # /docs se define abajo con un estilo propio en tonos azules
)


# ---------------------------------------------------------------------
# Documentación interactiva (Swagger UI) con estilo personalizado
# ---------------------------------------------------------------------

CUSTOM_DOCS_CSS = """
<style>
  body { background: #eef3f9; }
  .swagger-ui { font-family: "Segoe UI", Roboto, Arial, sans-serif; color: #0b2545; }
  .swagger-ui .information-container.wrapper {
    background: linear-gradient(135deg, #0b2545 0%, #13315c 60%, #1d4e89 100%);
    max-width: 100%; padding: 32px 10%; margin: 0;
  }
  .swagger-ui .info { margin: 0; }
  .swagger-ui .info .title, .swagger-ui .info .title small pre,
  .swagger-ui .info p, .swagger-ui .info li, .swagger-ui .info a { color: #ffffff; }
  .swagger-ui .info .title small { background: #8da9c4; }
  .swagger-ui .info .title small.version-stamp { background: #2a6fdb; }
  .swagger-ui .scheme-container { background: #ffffff; box-shadow: 0 2px 6px rgba(11, 37, 69, 0.12); }
  .swagger-ui .wrapper { max-width: 1200px; }
  .swagger-ui .opblock-tag { color: #13315c; border-bottom: 2px solid #8da9c4; }
  .swagger-ui .opblock { border-radius: 6px; box-shadow: 0 1px 4px rgba(11, 37, 69, 0.10); }
  .swagger-ui .opblock.opblock-get { background: #e8f0fb; border-color: #2a6fdb; }
  .swagger-ui .opblock.opblock-get .opblock-summary-method { background: #2a6fdb; }
  .swagger-ui .opblock.opblock-get .opblock-summary { border-color: #2a6fdb; }
  .swagger-ui .opblock.opblock-post { background: #e3eaf5; border-color: #13315c; }
  .swagger-ui .opblock.opblock-post .opblock-summary-method { background: #13315c; }
  .swagger-ui .opblock.opblock-post .opblock-summary { border-color: #13315c; }
  .swagger-ui .opblock .opblock-summary-path, .swagger-ui .opblock .opblock-summary-description { color: #0b2545; }
  .swagger-ui .btn.execute { background: #1d4e89; border-color: #1d4e89; color: #ffffff; }
  .swagger-ui .btn.try-out__btn { border-color: #1d4e89; color: #1d4e89; }
  .swagger-ui .btn.cancel { border-color: #8da9c4; color: #13315c; }
  .swagger-ui section.models { background: #ffffff; border-color: #8da9c4; }
  .swagger-ui section.models h4, .swagger-ui .model-title { color: #13315c; }
  .swagger-ui .response-col_status { color: #1d4e89; font-weight: 600; }
</style>
"""


@app.get("/docs", include_in_schema=False)
def custom_docs() -> HTMLResponse:
    html = get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - Documentación",
        swagger_ui_parameters={"syntaxHighlight.theme": "nord"},
    ).body.decode("utf-8")
    return HTMLResponse(html.replace("</head>", CUSTOM_DOCS_CSS + "</head>", 1))


# ---------------------------------------------------------------------
# Esquemas de entrada y salida
# Los límites cubren con holgura los rangos observados en el dataset.
# ---------------------------------------------------------------------

class MachineInput(BaseModel):
    Type: Literal["L", "M", "H"] = Field(description="Calidad del producto: L (baja), M (media), H (alta)")
    air_temperature_k: float = Field(ge=290, le=310, description="Temperatura del aire [K] (dataset: 295.3 a 304.5)")
    process_temperature_k: float = Field(ge=300, le=320, description="Temperatura del proceso [K] (dataset: 305.7 a 313.8)")
    rotational_speed_rpm: float = Field(ge=1000, le=3000, description="Velocidad de rotación [rpm] (dataset: 1168 a 2886)")
    torque_nm: float = Field(ge=0, le=100, description="Torque [Nm] (dataset: 3.8 a 76.6)")
    tool_wear_min: float = Field(ge=0, le=300, description="Desgaste de herramienta [min] (dataset: 0 a 253)")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "Type": "M",
                "air_temperature_k": 298.1,
                "process_temperature_k": 308.6,
                "rotational_speed_rpm": 1551,
                "torque_nm": 42.8,
                "tool_wear_min": 0,
            }]
        }
    }

    def to_dataframe(self) -> pd.DataFrame:
        """Traduce los campos de la API a los nombres exactos usados en el entrenamiento."""
        row = {
            "Type": self.Type,
            "Air temperature [K]": self.air_temperature_k,
            "Process temperature [K]": self.process_temperature_k,
            "Rotational speed [rpm]": self.rotational_speed_rpm,
            "Torque [Nm]": self.torque_nm,
            "Tool wear [min]": self.tool_wear_min,
        }
        return pd.DataFrame([row], columns=FEATURES)


class PredictionResponse(BaseModel):
    prediction: int = Field(description="0 = no falla, 1 = falla")
    result: str
    failure_probability: float = Field(description="Estimación del modelo entre 0 y 1")
    threshold: float = Field(description="Se predice falla si la probabilidad es mayor o igual a este umbral")
    model_version: str
    warning: str


# ---------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "API de Mantenimiento Predictivo (AI4I 2020) en ejecución",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """Confirma que el servicio está activo y que el modelo se cargó."""
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/model-info")
def model_info():
    """Informa objetivo, variables, estimador y umbral."""
    classifier = model.named_steps["classifier"]
    return {
        "target": artifact["target"],
        "positive_class": artifact["positive_class"],
        "features": FEATURES,
        "excluded_columns": ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"],
        "model_name": artifact.get("model_name", type(classifier).__name__),
        "estimator": type(classifier).__name__,
        "params": {k: v for k, v in classifier.get_params().items()
                   if k in ("n_estimators", "max_iter", "learning_rate", "min_samples_leaf",
                            "class_weight", "random_state")},
        "selection_criterion": "Mayor F2 en validación cruzada de 5 folds entre 4 algoritmos",
        "threshold": THRESHOLD,
        "threshold_criterion": "Maximiza F2 (prioriza recall) con validación cruzada en entrenamiento",
        "training_sklearn_version": artifact["sklearn_version"],
        "dataset": "AI4I 2020 Predictive Maintenance (UCI), sintético. https://doi.org/10.24432/C5HS5C",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(machine: MachineInput):
    """Recibe las mediciones de una máquina y devuelve clase y probabilidad de falla."""
    try:
        input_df = machine.to_dataframe()
        probability = float(model.predict_proba(input_df)[0, 1])
        prediction = int(probability >= THRESHOLD)

        logger.info("Predicción generada: class=%s probability=%.4f", prediction, probability)

        return PredictionResponse(
            prediction=prediction,
            result="Falla" if prediction == 1 else "No falla",
            failure_probability=round(probability, 4),
            threshold=THRESHOLD,
            model_version="1.1.0",
            warning="Estimación de un modelo entrenado con datos sintéticos; no reemplaza la inspección técnica.",
        )
    except Exception as exc:
        logger.exception("Error durante la inferencia.")
        raise HTTPException(status_code=500, detail="No se pudo generar la predicción.") from exc
