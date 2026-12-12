"""
Entrenamiento del modelo de mantenimiento predictivo (AI4I 2020).

Sigue la receta del Módulo VII (Sesión 1 y proyecto mlops_project):
    1. Cargar y explorar el CSV.
    2. Separar X e y, y dividir train/test estratificado (80/20).
    3. Pipeline: ColumnTransformer (imputación + escalado / imputación + One-Hot)
       + RandomForestClassifier.
    4. Validación cruzada estratificada de 5 folds SOLO con el conjunto de entrenamiento.
    5. Elegir el umbral de decisión con predicciones fuera de fold (también solo train).
    6. Entrenar el Pipeline final con todo X_train y evaluar una vez en X_test.
    7. Exportar el artefacto (Pipeline + metadatos) con joblib.

Uso (desde la carpeta raíz del proyecto):
    python src/train.py

Genera:
    models/modelo_falla.pkl   -> diccionario con el Pipeline completo y sus metadatos
    models/metrics.json       -> métricas de validación cruzada y de prueba
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
MODEL_PATH = ROOT / "models" / "modelo_falla.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"

RANDOM_STATE = 42
TARGET = "Machine failure"
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_FEATURES = ["Type"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Columnas excluidas para evitar fuga de información (data leakage):
#   UDI, Product ID           -> identificadores
#   TWF, HDF, PWF, OSF, RNF   -> modos de falla: si alguno vale 1, la máquina falló
EXCLUDED = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


def cargar_y_explorar() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")  # el CSV de UCI trae BOM
    print("=" * 60)
    print("1. EXPLORACIÓN DEL DATASET")
    print("=" * 60)
    print("Dimensiones:", df.shape)
    print("\nTipos de datos:")
    print(df.dtypes.to_string())
    print("\nValores nulos totales:", int(df.isna().sum().sum()))
    print("Filas duplicadas:", int(df.duplicated().sum()))
    print("\nDistribución de Machine failure:")
    conteo = df[TARGET].value_counts().sort_index()
    for clase, n in conteo.items():
        print(f"  {clase}: {n:>5} ({n / len(df):.2%})")
    print("\nDistribución de Type:")
    print(df["Type"].value_counts().to_string())
    print("\nResumen de variables numéricas:")
    print(df[NUMERIC_FEATURES].describe().round(2).to_string())
    return df


def construir_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",  # compensa el desbalance (3,4 % de fallas)
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def metricas_clase_falla(y_true, y_pred, y_proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_falla": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall_falla": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_falla": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "matriz_confusion": {
            "verdaderos_negativos": int(tn),
            "falsos_positivos": int(fp),
            "falsos_negativos": int(fn),
            "verdaderos_positivos": int(tp),
        },
    }


def main() -> None:
    df = cargar_y_explorar()

    # 2. X e y, y división estratificada
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nEntrenamiento: {X_train.shape} | Prueba: {X_test.shape}")
    print(f"Proporción de fallas en train: {y_train.mean():.3f} | en test: {y_test.mean():.3f}")

    model_pipeline = construir_pipeline()

    # 4. Validación cruzada estratificada de 5 folds (X_test no participa)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "roc_auc": "roc_auc"}
    cv_results = cross_validate(model_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    cv_table = pd.DataFrame({m: cv_results[f"test_{m}"] for m in scoring},
                            index=[f"Fold {i}" for i in range(1, 6)])
    print("\n" + "=" * 60)
    print("2. VALIDACIÓN CRUZADA (5 folds, umbral 0.5)")
    print("=" * 60)
    print(cv_table.round(4).to_string())
    print("\nPromedio y desviación estándar:")
    print(pd.DataFrame({"Promedio": cv_table.mean(), "Desv. estándar": cv_table.std()}).round(4).to_string())

    # 5. Umbral de decisión con predicciones fuera de fold (solo train).
    #    Se maximiza F2, que pesa el recall el doble que la precisión: no detectar
    #    una falla (falso negativo) cuesta mucho más que una inspección innecesaria.
    oof_proba = cross_val_predict(model_pipeline, X_train, y_train, cv=cv,
                                  method="predict_proba", n_jobs=-1)[:, 1]
    umbrales = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f2 = [fbeta_score(y_train, (oof_proba >= u).astype(int), beta=2, zero_division=0) for u in umbrales]
    threshold = float(umbrales[int(np.argmax(f2))])
    print(f"\nUmbral elegido por F2 en validación cruzada: {threshold:.2f}")

    # 6. Pipeline final con todo X_train y evaluación única en X_test
    model_pipeline.fit(X_train, y_train)
    y_proba = model_pipeline.predict_proba(X_test)[:, 1]
    y_pred_05 = (y_proba >= 0.5).astype(int)
    y_pred = (y_proba >= threshold).astype(int)

    test_05 = metricas_clase_falla(y_test, y_pred_05, y_proba)
    test_final = metricas_clase_falla(y_test, y_pred, y_proba)

    for nombre, pred in [("umbral 0.50", y_pred_05), (f"umbral ajustado {threshold:.2f}", y_pred)]:
        print("\n" + "=" * 60)
        print(f"3. EVALUACIÓN EN PRUEBA ({nombre})")
        print("=" * 60)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        print(pd.DataFrame(cm, index=["Real 0", "Real 1"], columns=["Pred 0", "Pred 1"]).to_string())
        print(classification_report(y_test, pred, target_names=["No falla", "Falla"], digits=4, zero_division=0))
    print(f"ROC AUC: {test_final['roc_auc']}")
    fn = test_final["matriz_confusion"]["falsos_negativos"]
    print(f"Fallas no detectadas con el umbral final: {fn} de {int(y_test.sum())}")

    # 7. Exportar el artefacto: Pipeline completo + metadatos (igual que en la Sesión 1)
    artifact = {
        "model": model_pipeline,
        "features": FEATURES,
        "target": TARGET,
        "positive_class": 1,
        "threshold": threshold,
        "sklearn_version": sklearn.__version__,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)

    metrics = {
        "validacion_cruzada_umbral_0_5": {
            "promedio": cv_table.mean().round(4).to_dict(),
            "desviacion_estandar": cv_table.std().round(4).to_dict(),
        },
        "umbral_decision": threshold,
        "test_umbral_0_5": test_05,
        "test_umbral_final": test_final,
        "n_test": int(len(y_test)),
        "fallas_en_test": int(y_test.sum()),
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nArtefacto guardado en: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Métricas guardadas en: {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
