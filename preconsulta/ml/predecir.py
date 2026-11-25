"""Carga el modelo entrenado y predice para UN paciente.

Esta función es la que después va a usar el agente como "tool" (paso 3).

Uso de prueba:  python -m preconsulta.ml.predecir
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from preconsulta.config import DIR_MODELOS, FEATURES, RUTA_MODELO


@lru_cache  # carga el modelo una sola vez, aunque se llame muchas veces
def _cargar():
    modelo = XGBClassifier()
    modelo.load_model(RUTA_MODELO)
    umbral = json.loads((DIR_MODELOS / "umbral.json").read_text())["umbral"]
    return modelo, umbral


def predecir(datos: dict) -> dict:
    """Recibe un dict con las variables (las que falten van como None) y devuelve
    la probabilidad, la clase según el umbral y qué variables no se informaron."""
    modelo, umbral = _cargar()
    fila = {k: (np.nan if datos.get(k) is None else float(datos[k])) for k in FEATURES}
    prob = float(modelo.predict_proba(pd.DataFrame([fila])[FEATURES])[0, 1])
    return {
        "probabilidad": round(prob, 3),
        "umbral": umbral,
        "clase": "neumonía" if prob >= umbral else "no neumonía",
        "variables_faltantes": [k for k, v in fila.items() if np.isnan(v)],
    }


if __name__ == "__main__":
    # Los dos casos del prototipo
    caso_a = dict(edad=67, temp=38.9, spo2=91, fr=26, fc=104, tos_prod=1, disnea=1, pleur=1, epoc=1)
    caso_b = dict(edad=34, temp=37.6, spo2=97, fr=18, fc=None, tos_prod=0, disnea=0, pleur=0, epoc=0)
    print("Caso A (P-0217):", predecir(caso_a))
    print("Caso B (P-0388):", predecir(caso_b))
