import json
from functools import lru_cache

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from preconsulta.config import DIR_MODELOS, FEATURES, RUTA_MODELO


@lru_cache
def _cargar():
    modelo = XGBClassifier()
    modelo.load_model(RUTA_MODELO)
    umbral = json.loads((DIR_MODELOS / "umbral.json").read_text())["umbral"]
    return modelo, umbral


def predecir(datos: dict) -> dict:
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
    caso_a = dict(edad=67, temp=38.9, spo2=91, fr=26, fc=104, tos_prod=1, disnea=1, pleur=1, epoc=1)
    caso_b = dict(edad=34, temp=37.6, spo2=97, fr=18, fc=None, tos_prod=0, disnea=0, pleur=0, epoc=0)
    print("Caso A (P-0217):", predecir(caso_a))
    print("Caso B (P-0388):", predecir(caso_b))
