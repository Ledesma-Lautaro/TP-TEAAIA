"""Configuración compartida: rutas, variables del modelo y rangos válidos.

Tener esto en un solo lugar evita que el formulario, el validador y el modelo
usen nombres o rangos distintos para la misma variable.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "data"
DIR_MODELOS = RAIZ / "models"

RUTA_DATASET = DIR_DATOS / "consultas_sinteticas.csv"
RUTA_MODELO = DIR_MODELOS / "xgb_neumonia.json"
RUTA_METRICAS = DIR_MODELOS / "metricas.json"

SEMILLA = 42  # fija el azar para que todo sea reproducible

# Variables que el paciente puede informar ANTES de la consulta.
# No incluimos nada que se conozca recién después (radiografía, laboratorio):
VARIABLES = {
    # nombre: (descripción, unidad, mínimo válido, máximo válido)
    "edad": ("Edad", "años", 0, 120),
    "temp": ("Temperatura", "°C", 34.0, 42.0),
    "spo2": ("Saturación de oxígeno (SpO₂)", "%", 70, 100),
    "fr": ("Frecuencia respiratoria", "resp/min", 8, 60),
    "fc": ("Frecuencia cardíaca", "lat/min", 30, 220),
    "tos_prod": ("Tos con flema", "sí/no", 0, 1),
    "disnea": ("Falta de aire", "sí/no", 0, 1),
    "pleur": ("Dolor en el pecho al respirar", "sí/no", 0, 1),
    "epoc": ("EPOC diagnosticada", "sí/no", 0, 1),
}
FEATURES = list(VARIABLES)  # orden fijo de columnas que espera el modelo
OBJETIVO = "neumonia"  # 1 = neumonía confirmada por radiografía dentro de 72 h
