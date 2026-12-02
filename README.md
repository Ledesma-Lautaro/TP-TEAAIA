# Asistente de preconsulta médica · Neumonía

Trabajo práctico del Módulo 6 de la Diplomatura Universitaria en Inteligencia Artificial
(Tecnologías Emergentes para Aprendizaje Automático e IA). Tema 1: asistente para preparar una
consulta médica.

Antes de la consulta, el paciente completa un formulario o conversa con un agente. El sistema
valida los datos, ejecuta un clasificador de neumonía (XGBoost), recupera notas del historial del
paciente (RAG) y genera un resumen para el médico que separa lo declarado por el paciente, el
resultado del clasificador y los antecedentes citados, y señala la información faltante.

> ⚠️ Prueba de concepto **académica**. Todos los datos y las historias clínicas son **simulados**.
> No es un dispositivo médico ni da diagnósticos.

- Informe: [docs/INFORME.md](docs/INFORME.md)
- Resultados de la evaluación: [resultados/](resultados/)

## Requisitos

- **Python 3.13** (versión probada). Las versiones exactas de las bibliotecas están en `requirements.txt`.
- Unos 3 GB de disco (PyTorch y el modelo de embeddings, que se descarga la primera vez).
- Opcional: una API key gratuita de Google AI Studio para usar Gemini. **Sin clave todo funciona en
  modo plantilla**, salvo el chat y el LLM como evaluador.

| Servicio | Para qué | ¿Obligatorio? |
|---|---|---|
| Hugging Face (descarga automática) | Modelo de embeddings `paraphrase-multilingual-mpnet-base-v2` | Sí, solo la primera vez |
| Google AI Studio (Gemini) | Chat con el agente, redacción del resumen, LLM como evaluador | No (modo plantilla) |
| Groq | Alternativa a Gemini | No |

## Instalación desde una copia limpia

```bash
git clone https://github.com/Ledesma-Lautaro/TP-TEAAIA.git
cd TP-TEAAIA
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

En Linux, para no bajar PyTorch con CUDA (varios GB), conviene instalar antes la versión CPU:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### Credenciales (fuera del repositorio)

```bash
cp .env.example .env                 # Windows: copy .env.example .env
```

Editá `.env` y poné tu clave en `GOOGLE_API_KEY` (se saca gratis en
https://aistudio.google.com/apikey). El archivo `.env` está en `.gitignore`. Si no ponés clave, el
sistema usa el **modo plantilla**: el resumen se arma con una plantilla fija en lugar del LLM.

La cuota gratuita de Gemini es chica: algunos modelos permiten unos 20 pedidos por día y una
entrevista por chat usa unos 15. Cuando un modelo se queda sin cuota diaria, el sistema pasa al
siguiente modelo de respaldo y no lo vuelve a intentar hasta reiniciar la app. Si ninguno tiene
cuota, el chat pide esperar un minuto y el formulario arma el resumen con la plantilla.

## Preparar datos, modelo e índice

El repositorio ya incluye el dataset, el modelo entrenado y las notas. El índice RAG se construye
solo la primera vez que se busca un antecedente, pero se puede generar de antemano:

```bash
python -m preconsulta.rag.indexar
```

Para regenerar todo desde cero:

```bash
python -m preconsulta.ml.generar_dataset    # data/consultas_sinteticas.csv
python -m preconsulta.ml.entrenar           # models/: modelo, umbral, métricas y gráfico
python -m preconsulta.rag.indexar           # chroma_db/: índice de las 30 notas
```

## Usar la interfaz

```bash
streamlit run app.py
```

Se abre en http://localhost:8501. En la barra lateral elegís el paciente y el modo (formulario o chat).
Hay tres pestañas: **Paciente**, **Médico** (el resumen) y **Cómo se generó** (las decisiones del agente).

**Caso exitoso:** paciente **P-0217**, modo Formulario (los datos vienen precargados), botón
"Enviar al médico". El resumen muestra una probabilidad alta, cita las notas de su neumonía de 2024
y marca las alergias como dato faltante. Arriba del resumen aparece una señal de alarma por la
saturación de 91 %.

**Caso problemático:** paciente **P-0388**, modo Formulario. La temperatura viene cargada como `3.76`
y la app avisa que está fuera de rango y sugiere 37,6 °C. Corregila a `37.6` y enviá. El resumen
indica que **no hay antecedentes relevantes** y que **falta la frecuencia cardíaca**.

**Otros casos:** los seis pacientes vienen precargados en el formulario con los datos de los casos
del benchmark (`data/benchmark/casos.json`). P-0531 no tiene historial, P-0455 es una neumonía sin
fiebre en un adulto mayor, P-0102 tiene una posible alergia a amoxicilina en el historial y P-0640
no tiene oxímetro ni mediciones de pulso y respiración. El modo **Chat** (requiere clave) sirve con
cualquier paciente.

## Repetir la validación

```bash
python -m pytest -q                          # 40 tests: validación, alarmas, verificador, modelo y RAG
python -m preconsulta.rag.evaluar            # precisión y recall de la recuperación
python -m preconsulta.evaluacion.benchmark   # benchmark de 8 casos con el LLM configurado
python -m preconsulta.evaluacion.juez gemini # LLM como evaluador de los resúmenes (requiere clave)
python -m preconsulta.evaluacion.simular_chat # entrevista por chat simulada con P-0388 (requiere clave)
```

Para comparar con el modo sin LLM: `LLM_PROVEEDOR=plantilla python -m preconsulta.evaluacion.benchmark`
(en Windows PowerShell: `$env:LLM_PROVEEDOR="plantilla"` antes del comando).

Cada corrida guarda en `resultados/` la tabla (`benchmark_<proveedor>.md`), el detalle
(`benchmark_<proveedor>.json`) y los resúmenes generados (`resumenes_<proveedor>.json`).

## Configuración

Variables de `.env` (ver `.env.example`):

| Variable | Valores | Por defecto |
|---|---|---|
| `GOOGLE_API_KEY` | tu clave de Google AI Studio | vacía (modo plantilla) |
| `LLM_PROVEEDOR` | `gemini`, `groq` o `plantilla` | `gemini` si hay clave, si no `plantilla` |
| `LLM_MODELO` | nombre del modelo | `gemini-flash-latest` |
| `GROQ_API_KEY` | tu clave de Groq | vacía |

Si el modelo de Gemini está saturado, el sistema prueba automáticamente con otros modelos Flash.
Si la descarga del modelo de embeddings se traba, probá con `HF_HUB_DISABLE_XET=1` antes del comando.

## Estructura

```
preconsulta/
  config.py                variables, rangos válidos, rutas y parámetros
  ml/
    generar_dataset.py     dataset sintético de consultas
    entrenar.py            entrenamiento, umbral, métricas y fairness
    predecir.py            predicción para un paciente
    explicar.py            explicación de una predicción individual (SHAP)
  rag/
    indexar.py             embeddings de las notas e índice Chroma
    recuperar.py           búsqueda filtrada por paciente con umbral
    evaluar.py             precisión y recall de la recuperación
  agente/
    validacion.py          reglas de validación de cada dato
    herramientas.py        tools del agente
    prompts.py             instrucciones del LLM
    resumen.py             esquema del resumen, plantilla y verificador automático
    grafo.py               flujo del agente con LangGraph
    llm.py                 elección del LLM (Gemini, Groq o plantilla) y modelos de respaldo
  evaluacion/
    benchmark.py           benchmark de casos con chequeos automáticos
    juez.py                LLM como evaluador con rúbrica
    simular_chat.py        conversación simulada con el agente
app.py                     interfaz Streamlit
tests/                     tests automáticos (pytest)
data/                      consultas, pacientes, notas, etiquetas de relevancia y casos del benchmark
models/                    modelo entrenado, umbral y métricas
resultados/                salidas de la evaluación
docs/
  INFORME.md               informe del trabajo
  PLAN.md                  plan de trabajo
```
