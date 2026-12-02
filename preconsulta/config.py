from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "data"
DIR_MODELOS = RAIZ / "models"

RUTA_DATASET = DIR_DATOS / "consultas_sinteticas.csv"
RUTA_MODELO = DIR_MODELOS / "xgb_neumonia.json"
RUTA_METRICAS = DIR_MODELOS / "metricas.json"

SEMILLA = 42

VARIABLES = {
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
FEATURES = list(VARIABLES)
OBJETIVO = "neumonia"

RUTA_PACIENTES = DIR_DATOS / "pacientes.json"
RUTA_NOTAS = DIR_DATOS / "notas_clinicas.json"
RUTA_CASOS = DIR_DATOS / "benchmark" / "casos.json"
DIR_CHROMA = RAIZ / "chroma_db"
COLECCION_NOTAS = "notas_clinicas"
MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
K_RAG = 5
UMBRAL_RAG = 0.45

LLM_PROVEEDOR_POR_DEFECTO = "gemini"
LLM_MODELO_POR_DEFECTO = {"gemini": "gemini-flash-latest", "groq": "llama-3.3-70b-versatile", "plantilla": "resumen por plantilla, sin LLM"}
