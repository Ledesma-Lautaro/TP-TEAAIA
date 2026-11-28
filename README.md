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

- Python 3.11 a 3.13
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

## Paso 2 · RAG sobre notas clínicas

```bash
python -m preconsulta.rag.indexar     # crea chroma_db/ con las 30 notas (la primera vez descarga ~1 GB)
python -m preconsulta.rag.recuperar   # antecedentes de P-0217, P-0388 y P-0531
python -m preconsulta.rag.evaluar     # precisión y recall contra data/relevancia_rag.json
```

Con k=5 y umbral 0,45: precisión media **0,96** y recall medio **0,90** sobre 6 pacientes.

Si la descarga del modelo se queda trabada, probá con `HF_HUB_DISABLE_XET=1` antes del comando.

## Estructura

```
preconsulta/
  config.py              variables, rangos válidos y rutas
  ml/
    generar_dataset.py   dataset sintético de consultas
    entrenar.py          entrenamiento, umbral, métricas y fairness
    predecir.py          predicción para un paciente (será una tool del agente)
  rag/
    indexar.py           embeddings de las notas e índice Chroma
    recuperar.py         búsqueda filtrada por paciente con umbral
    evaluar.py           precisión y recall de la recuperación
data/                    consultas sintéticas, pacientes, notas clínicas y etiquetas de relevancia
models/                  modelo entrenado y métricas
docs/
  PLAN.md                plan de trabajo
```
