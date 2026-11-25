# Asistente de preconsulta médica · Neumonía

Trabajo práctico del Módulo 6 de la Diplomatura Universitaria en Inteligencia Artificial
(Tecnologías Emergentes para Aprendizaje Automático e IA).

Antes de la consulta, el paciente responde preguntas. El sistema valida los datos, ejecuta un
clasificador de neumonía (ML), recupera notas del historial del paciente (RAG) y genera un resumen
para que lo revise el médico, separando lo que declaró el paciente, el resultado del clasificador
y los antecedentes citados.

> ⚠️ Prueba de concepto **académica**. Todos los datos y las historias clínicas son **simulados**.
> No es un dispositivo médico ni da diagnósticos.

Plan y estado de cada parte: [docs/PLAN.md](docs/PLAN.md).

## Requisitos

- Python 3.11 o superior
- Las dependencias de `requirements.txt`

## Instalación

```bash
git clone https://github.com/Ledesma-Lautaro/TP-TEAAIA.git
cd TP-TEAAIA
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Paso 1 · Modelo de ML

```bash
python -m preconsulta.ml.generar_dataset   # crea data/consultas_sinteticas.csv
python -m preconsulta.ml.entrenar          # entrena y guarda models/ (modelo, métricas, gráfico)
python -m preconsulta.ml.predecir          # prueba los dos casos del prototipo
```

Resultados en test (963 consultas): AUROC **0,922**, recall **0,86**, especificidad **0,85**
con umbral 0,13. Detalle en `models/metricas.json` y `models/evaluacion_test.png`.

## Estructura

```
preconsulta/
  config.py              variables, rangos válidos y rutas
  ml/
    generar_dataset.py   dataset sintético de consultas
    entrenar.py          entrenamiento, umbral, métricas y fairness
    predecir.py          predicción para un paciente (será una tool del agente)
data/                    datos generados
models/                  modelo entrenado y métricas
docs/
  PLAN.md                plan de trabajo
```
