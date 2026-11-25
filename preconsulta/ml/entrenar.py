"""Entrena el clasificador de neumonía y lo evalúa sobre datos que nunca vio.

1. Dividir los datos en entrenamiento (60 %), validación (20 %) y test (20 %).
2. Entrenar un modelo base simple (regresión logística) para tener contra qué comparar.
3. Entrenar XGBoost, usando validación para frenar antes de sobreajustar (early stopping).
4. Elegir el umbral de decisión en validación: preferimos no perder neumonías
   (alta sensibilidad / recall), aunque eso genere más falsas alarmas.
5. Medir TODO una sola vez sobre test y guardar modelo, métricas y gráficos.
6. Comparar errores entre subgrupos (sexo, mayores de 65) como análisis de fairness.

Uso:  python -m preconsulta.ml.entrenar
"""
import json

import matplotlib

matplotlib.use("Agg")  # genera imágenes sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from preconsulta.config import (
    DIR_MODELOS,
    FEATURES,
    OBJETIVO,
    RUTA_DATASET,
    RUTA_METRICAS,
    RUTA_MODELO,
    SEMILLA,
)

RECALL_MINIMO = 0.85  # queremos detectar al menos 85 de cada 100 neumonías


def dividir(df):
    """60/20/20 estratificado: cada parte conserva la misma proporción de neumonías."""
    train, resto = train_test_split(df, test_size=0.4, stratify=df[OBJETIVO], random_state=SEMILLA)
    val, test = train_test_split(resto, test_size=0.5, stratify=resto[OBJETIVO], random_state=SEMILLA)
    return train, val, test


def metricas(y, prob, umbral):
    pred = (prob >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "auroc": round(float(roc_auc_score(y, prob)), 3),
        "auprc": round(float(average_precision_score(y, prob)), 3),
        "recall_sensibilidad": round(float(recall_score(y, pred, zero_division=0)), 3),
        "especificidad": round(float(tn / (tn + fp)) if tn + fp else float("nan"), 3),
        "precision_vpp": round(float(precision_score(y, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 3),
        "matriz_confusion": {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)},
    }


def elegir_umbral(y_val, prob_val, recall_minimo=RECALL_MINIMO):
    """El umbral más alto que todavía alcanza el recall mínimo en validación.

    Más alto = menos falsas alarmas. Lo elegimos en validación, nunca en test,
    para que la métrica de test siga siendo una estimación honesta.
    """
    for umbral in np.arange(0.95, 0.0, -0.01):
        if recall_score(y_val, prob_val >= umbral) >= recall_minimo:
            return round(float(umbral), 2)
    return 0.5


def main():
    df = pd.read_csv(RUTA_DATASET)
    train, val, test = dividir(df)
    X_tr, y_tr = train[FEATURES], train[OBJETIVO]
    X_val, y_val = val[FEATURES], val[OBJETIVO]
    X_te, y_te = test[FEATURES], test[OBJETIVO]
    print(f"Entrenamiento {len(train)} | validación {len(val)} | test {len(test)}")

    # --- Modelo base: regresión logística --------------------------------
    # Necesita imputar faltantes (no acepta NaN) y escalar las variables.
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
    base.fit(X_tr, y_tr)
    auroc_base = roc_auc_score(y_te, base.predict_proba(X_te)[:, 1])

    # --- XGBoost ---------------------------------------------------------
    modelo = XGBClassifier(
        n_estimators=600,  # máximo de árboles; early stopping corta antes
        max_depth=3,  # árboles poco profundos = menos sobreajuste
        learning_rate=0.05,  # cada árbol corrige "un poquito" a los anteriores
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",  # premia probabilidades bien calibradas, no solo el orden
        early_stopping_rounds=40,  # si 40 árboles seguidos no mejoran en validación, frena
        random_state=SEMILLA,
    )
    modelo.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    print(f"XGBoost se detuvo en {modelo.best_iteration + 1} árboles")

    umbral = elegir_umbral(y_val, modelo.predict_proba(X_val)[:, 1])
    prob_te = modelo.predict_proba(X_te)[:, 1]
    prob_tr = modelo.predict_proba(X_tr)[:, 1]

    resultado = {
        "modelo": "XGBoost",
        "dataset": f"{len(df)} consultas ambulatorias sintéticas por tos o fiebre",
        "objetivo": "neumonía confirmada por radiografía dentro de 72 h",
        "features": FEATURES,
        "arboles": int(modelo.best_iteration + 1),
        "umbral": umbral,
        "criterio_umbral": f"el más alto con recall >= {RECALL_MINIMO} en validación",
        "prevalencia_test": round(float(y_te.mean()), 3),
        "test": metricas(y_te, prob_te, umbral),
        "auroc_entrenamiento": round(float(roc_auc_score(y_tr, prob_tr)), 3),
        "auroc_test_regresion_logistica": round(float(auroc_base), 3),
        "subgrupos_test": {},
    }

    # --- Fairness: ¿el modelo se equivoca igual en todos los grupos? -----
    grupos = {
        "sexo=F": test.sexo == "F",
        "sexo=M": test.sexo == "M",
        "edad<65": test.edad < 65,
        "edad>=65": test.edad >= 65,
    }
    for nombre, mascara in grupos.items():
        resultado["subgrupos_test"][nombre] = metricas(y_te[mascara], prob_te[mascara], umbral)

    # --- Guardar ------------------------------------------------------------
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    modelo.save_model(RUTA_MODELO)
    (DIR_MODELOS / "umbral.json").write_text(json.dumps({"umbral": umbral}))
    RUTA_METRICAS.write_text(json.dumps(resultado, indent=2, ensure_ascii=False))

    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y_te, prob_te, name="XGBoost", ax=ejes[0])
    RocCurveDisplay.from_predictions(
        y_te, base.predict_proba(X_te)[:, 1], name="Reg. logística", ax=ejes[0]
    )
    ejes[0].plot([0, 1], [0, 1], "k--", lw=0.8, label="Azar")
    ejes[0].set_title("Curva ROC (test)")
    ejes[0].legend(loc="lower right")
    ConfusionMatrixDisplay.from_predictions(
        y_te, (prob_te >= umbral).astype(int), display_labels=["No neumonía", "Neumonía"],
        ax=ejes[1], colorbar=False,
    )
    ejes[1].set_title(f"Matriz de confusión (umbral {umbral})")
    fig.tight_layout()
    fig.savefig(DIR_MODELOS / "evaluacion_test.png", dpi=120)

    t = resultado["test"]
    print(f"AUROC test: XGBoost {t['auroc']} | regresión logística {auroc_base:.3f}")
    print(f"AUROC entrenamiento: {resultado['auroc_entrenamiento']} (si es mucho mayor, hay sobreajuste)")
    print(f"Umbral {umbral}: recall {t['recall_sensibilidad']} | especificidad {t['especificidad']} "
          f"| precisión {t['precision_vpp']}")
    print(f"Matriz de confusión: {t['matriz_confusion']}")
    for g, m in resultado["subgrupos_test"].items():
        print(f"  {g:9s} n={m['n']:4d}  recall {m['recall_sensibilidad']}  especificidad {m['especificidad']}")
    print(f"Guardado en {DIR_MODELOS}")


if __name__ == "__main__":
    main()
