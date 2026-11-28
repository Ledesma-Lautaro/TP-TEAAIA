import numpy as np
import pandas as pd
from xgboost import DMatrix

from preconsulta.config import FEATURES, VARIABLES
from preconsulta.ml.predecir import _cargar


def explicar(datos: dict, top: int = 4) -> dict:
    modelo, _ = _cargar()
    fila = pd.DataFrame([{k: (np.nan if datos.get(k) is None else float(datos[k])) for k in FEATURES}])[FEATURES]
    rango = (0, modelo.best_iteration + 1) if getattr(modelo, "best_iteration", None) is not None else (0, 0)
    contribuciones = modelo.get_booster().predict(DMatrix(fila), pred_contribs=True, iteration_range=rango)[0]
    base = float(contribuciones[-1])
    aportes = []
    for campo, aporte in zip(FEATURES, contribuciones[:-1]):
        valor = fila.iloc[0][campo]
        aportes.append({
            "campo": campo,
            "etiqueta": VARIABLES[campo][0],
            "valor": None if np.isnan(valor) else float(valor),
            "aporte_logodds": round(float(aporte), 3),
            "efecto": "sube el riesgo" if aporte > 0 else "baja el riesgo",
        })
    aportes.sort(key=lambda a: abs(a["aporte_logodds"]), reverse=True)
    logodds = base + float(sum(contribuciones[:-1]))
    return {
        "base_logodds": round(base, 3),
        "probabilidad_base": round(float(1 / (1 + np.exp(-base))), 3),
        "probabilidad": round(float(1 / (1 + np.exp(-logodds))), 3),
        "principales": aportes[:top],
        "todos": aportes,
    }


if __name__ == "__main__":
    caso_a = dict(edad=67, temp=38.9, spo2=91, fr=26, fc=104, tos_prod=1, disnea=1, pleur=1, epoc=1)
    caso_b = dict(edad=34, temp=37.6, spo2=97, fr=18, fc=None, tos_prod=0, disnea=0, pleur=0, epoc=0)
    for nombre, caso in [("P-0217", caso_a), ("P-0388", caso_b)]:
        e = explicar(caso)
        print(f"{nombre}: probabilidad {e['probabilidad']} (base {e['probabilidad_base']})")
        for a in e["principales"]:
            print(f"  {a['etiqueta']:32s} {str(a['valor']):6s} {a['aporte_logodds']:+.2f}  {a['efecto']}")
