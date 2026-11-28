# Informe · Asistente de preconsulta médica para sospecha de neumonía

Trabajo práctico grupal · Módulo 6 · Diplomatura Universitaria en Inteligencia Artificial
Autor: Lautaro Ledesma · Tema 1: asistente para preparar una consulta médica

---

## 1. Problema, usuarios y alcance

**Problema.** En una consulta ambulatoria por tos o fiebre, el médico tiene poco tiempo para reunir
los signos actuales, estimar el riesgo de neumonía y revisar el historial del paciente. Parte de ese
trabajo se puede hacer **antes** de la consulta.

**Usuarios.**
- **Paciente**: responde preguntas desde su casa, en un formulario o en un chat.
- **Médico**: recibe un resumen que puede verificar, con cada afirmación atribuida a su fuente.

**Qué hace el sistema.**
1. Recopila y **valida** los datos del paciente (rangos posibles, unidades, datos que no sabe).
2. Ejecuta un **clasificador de ML** que estima la probabilidad de neumonía confirmada por
   radiografía dentro de las 72 h.
3. **Recupera antecedentes** del historial del paciente seleccionado mediante RAG, citando el
   identificador y la fecha de cada nota.
4. Genera un **resumen para revisión profesional** que separa lo declarado por el paciente, el
   resultado del clasificador y los antecedentes, y señala la información faltante.

**Fuera de alcance.** El sistema no diagnostica, no indica tratamientos y no reemplaza la evaluación
médica. Todos los datos son simulados. Es una prueba de concepto académica.

## 2. Arquitectura y flujo

```mermaid
graph TD
    P[Paciente] -->|formulario| V
    P -->|chat| E[Entrevista · LLM con tools]
    E -->|registrar_dato / marcar_faltante| H[Ejecutar herramientas · validación]
    H -->|faltan datos| E
    H -->|terminar_entrevista aceptado| V[Validar datos]
    V --> C[Clasificar · XGBoost + explicación SHAP]
    C --> R[Recuperar antecedentes · RAG filtrado por paciente]
    R --> S[Redactar resumen · LLM con salida estructurada]
    S --> X{Verificador automático}
    X -->|problemas y quedan intentos| S
    X -->|ok| M[Médico: resumen con fuentes]
```

El flujo está implementado como un grafo de LangGraph (`preconsulta/agente/grafo.py`). Los nodos
de entrevista y redacción usan el LLM. Validación, clasificación, recuperación y verificación son
código determinista. Las decisiones del agente están en las aristas condicionales:

| Decisión | Quién decide | Criterio |
|---|---|---|
| Qué preguntar y cómo interpretar la respuesta libre | LLM | Prompt con campos pendientes en cada turno |
| Qué herramienta usar (registrar, marcar faltante, terminar) | LLM | Respuesta del paciente y resultado de la validación |
| Aceptar o rechazar el cierre de la entrevista | Código | Que no queden campos pendientes |
| Repreguntar un valor fuera de rango | LLM, a partir de la sugerencia del validador | Estado `fuera_de_rango` |
| Declarar "sin antecedentes relevantes" | RAG | Ninguna nota supera el umbral de similitud |
| Reescribir el resumen | Código (verificador) | Probabilidad no reproducida, nota no recuperada, faltante omitido |

### Función de cada framework

| Herramienta | Función |
|---|---|
| **LangChain** | Interfaz común para el LLM (Gemini o Groq), las tools (`@tool`), los mensajes, la salida estructurada y el vector store |
| **LangGraph** | Orquestación del flujo: estado, nodos, aristas condicionales y memoria de la conversación por `thread_id` (checkpointer) |
| **DeepAgents** | No se usó. Está orientado a agentes que planifican tareas largas con sistema de archivos y subagentes. Nuestro flujo es corto y conocido, y necesita pasos deterministas verificables, por lo que un grafo explícito es más simple y controlable |
| **XGBoost / scikit-learn** | Clasificador, modelo base, división de datos y métricas |
| **sentence-transformers + Chroma** | Embeddings multilingües locales y base vectorial persistente |
| **Pydantic** | Esquema del resumen (salida estructurada) y del juez |
| **Streamlit** | Interfaz de prueba para la cátedra |

## 3. Datos y procedencia

Todos los datos son **simulados** y están en `data/`.

| Archivo | Contenido | Origen |
|---|---|---|
| `consultas_sinteticas.csv` | 4.812 consultas con 9 variables y la etiqueta de neumonía | Generado por `ml/generar_dataset.py` (semilla 42) |
| `pacientes.json` | 6 pacientes con edad, sexo, enfermedades crónicas y medicación | Escrito a mano |
| `notas_clinicas.json` | 30 notas clínicas con `id_nota`, `id_paciente`, `fecha`, `tipo` y `texto` | Escritas a mano para cubrir los casos de evaluación |
| `relevancia_rag.json` | Notas relevantes por paciente (gold standard) | Etiquetado manual |
| `benchmark/casos.json` | 7 casos del benchmark con su resultado esperado | Escrito a mano |

**Por qué datos sintéticos.** No existe un dataset público, tabular y en español con síntomas
autodeclarados y neumonía confirmada. El generador sigue una lógica causal: primero el paciente
(edad, sexo, EPOC), después la enfermedad (riesgo mayor con la edad y la EPOC) y por último los signos,
que dependen de la enfermedad. Incluye superposición entre clases, dos interacciones con base clínica
(menos fiebre en mayores de 65; la taquipnea pesa más con hipoxemia), 18 % de pulso faltante, 10 %
de saturación faltante y 1 % de etiquetas erróneas. Los predictores se inspiran en reglas clínicas
conocidas (fiebre, taquicardia, taquipnea, hipoxemia), pero los coeficientes son inventados.

**Almacenamiento.** CSV y JSON versionados en el repositorio; modelo en `models/` (formato JSON de
XGBoost); índice vectorial en `chroma_db/` (se genera localmente, no se versiona). No se usó base
NoSQL: el estado de la conversación se guarda con el checkpointer en memoria de LangGraph, que se
podría reemplazar por uno persistente (SQLite o MongoDB) sin cambiar el grafo.

## 4. Modelo de ML

**Variables disponibles al momento de la consulta:** edad, temperatura, SpO₂, frecuencia
respiratoria, frecuencia cardíaca, tos con flema, falta de aire, dolor pleurítico y EPOC. Se excluyó
todo lo que se conoce después (radiografía, laboratorio) para evitar *data leakage*. El sexo no es
variable del modelo: se usa solo para el análisis de fairness.

**Variable objetivo:** neumonía confirmada por radiografía dentro de las 72 h (prevalencia 16 %).

**Método.** División estratificada 60/20/20 (entrenamiento, validación, test). XGBoost (árboles de
profundidad 3, tasa de aprendizaje 0,05, *early stopping* sobre log-loss en validación, 95 árboles).
Modelo base: regresión logística con imputación por mediana y estandarización. El umbral se eligió
en validación como el más alto con recall ≥ 0,85, porque en una preconsulta perder una neumonía es
más grave que una falsa alarma.

**Resultados en test (963 consultas):**

| Métrica | Valor |
|---|---|
| AUROC XGBoost | **0,922** |
| AUROC regresión logística | 0,924 |
| AUROC en entrenamiento | 0,962 |
| AUPRC | 0,808 |
| Umbral | 0,13 |
| Recall (sensibilidad) | 0,86 |
| Especificidad | 0,85 |
| Precisión (VPP) | 0,52 |
| Matriz de confusión | VN 692 · FP 121 · FN 21 · VP 129 |

**Fairness (test):**

| Grupo | n | Recall | Especificidad |
|---|---|---|---|
| Mujeres | 519 | 0,88 | 0,85 |
| Hombres | 444 | 0,84 | 0,85 |
| < 65 años | 782 | 0,85 | 0,87 |
| ≥ 65 años | 181 | 0,89 | **0,73** |

**Explicación de predicciones individuales.** `ml/explicar.py` calcula las contribuciones SHAP
exactas de XGBoost (`pred_contribs`), que suman la predicción del modelo. La interfaz muestra qué
variables subieron o bajaron el riesgo de cada paciente. Para P-0217, por ejemplo, la saturación de
91 % y la frecuencia respiratoria de 26 son las que más suben el riesgo.

## 5. RAG

**Corpus.** 30 notas de 6 pacientes, escritas para cubrir los casos evaluados: neumonía previa,
paciente sano, posible alergia a amoxicilina, neumonía sin fiebre en un adulto mayor, edema de
pulmón cardíaco como diferencial y un paciente sin historial (P-0531).

**Estrategia.**
- Un chunk por nota (las notas tienen de 1 a 3 oraciones), con `tipo` + `texto` como contenido y
  `id_nota`, `id_paciente`, `fecha`, `tipo` como metadata.
- Embeddings `paraphrase-multilingual-mpnet-base-v2` (locales, gratuitos, en español).
- Chroma con distancia coseno.
- **Filtro por paciente dentro de la búsqueda** y verificación adicional de que cada resultado
  pertenece al paciente.
- k = 5 y umbral de similitud 0,45. Si ninguna nota supera el umbral, `evidencia_suficiente = False`
  y el resumen debe decir que no hay antecedentes relevantes.

**Elección del modelo de embeddings.** Se compararon tres modelos sobre las notas de P-0217. Los
modelos multilingual-e5 (small y base) asignaron similitudes entre 0,79 y 0,88 a todas las notas,
relevantes o no, lo que impide fijar un umbral absoluto. mpnet separó mejor (0,69 la más relevante,
0,16 la menos).

**Evaluación de la recuperación** contra el gold standard (promedio de 6 pacientes):

| Configuración | Precisión | Recall |
|---|---|---|
| **k=5, umbral 0,45 (elegida)** | **0,96** | **0,90** |
| k=3, umbral 0,45 | 1,00 | 0,85 |
| k=8, umbral 0,45 | 0,93 | 0,92 |
| k=5, umbral 0,35 | 0,77 | 0,79 |
| k=5, umbral 0,60 | 1,00 | 0,77 |

## 6. LLM y prompts

- **Proveedor:** Gemini por la API gratuita de Google AI Studio, modelo `gemini-flash-latest`, con
  respaldo automático a `gemini-3-flash-preview` y `gemini-flash-lite-latest` si el servicio está
  saturado. Groq (Llama 3.3 70B) como alternativa configurable. Temperatura 0.
- **Credenciales** fuera del repositorio, en `.env` (ver `.env.example`).
- **Modo plantilla** (`LLM_PROVEEDOR=plantilla`): redacta el resumen con una plantilla fija, sin LLM.
  Permite probar todo el flujo del formulario sin clave y sirve como línea de base en la evaluación.
- **Prompt de entrevista:** rol y límites (no diagnosticar), una pregunta por mensaje, qué hacer con
  cada respuesta de la tool, derivación al 107 ante síntomas graves, y la lista de campos completos y
  pendientes en cada turno.
- **Prompt de resumen:** separar fuentes, reproducir la probabilidad exacta, citar solo las notas
  provistas con su id y fecha, declarar la ausencia de antecedentes, listar faltantes (incluidos los
  pendientes que surgen del historial) y no diagnosticar. Salida estructurada con un esquema Pydantic.

## 7. Evaluación y validación

RESULTADOS_EVALUACION

## 8. Limitaciones

- **Datos sintéticos.** Las métricas del clasificador miden cuánto recupera las reglas del
  generador, no su desempeño clínico. Un modelo real requiere datos reales y validación externa.
- **Corpus chico y etiquetado por el autor.** 30 notas y un gold standard propio sirven para comparar
  configuraciones, no como estimación general del RAG.
- **Benchmark chico.** 7 casos no permiten afirmar que el sistema sea seguro: muestran que cubre los
  casos que el enunciado pide contemplar.
- **Embeddings genéricos.** No captan relaciones clínicas finas (el edema de pulmón como diferencial
  de neumonía) y tienen dificultades con la negación ("sin fiebre").
- **Dependencia de un servicio externo gratuito.** Gemini puede saturarse o cambiar de modelos
  disponibles (durante el desarrollo, `gemini-2.5-flash` dejó de estar disponible para cuentas
  nuevas). Por eso el sistema tiene modelos de respaldo y un modo plantilla.
- **El verificador es por reglas.** Detecta errores verificables (números, citas, faltantes), pero no
  si una interpretación de una nota es incorrecta. Para eso está el LLM juez, que también puede fallar.
- **Sin persistencia entre reinicios.** El estado de la conversación vive en memoria.

## 9. Archivos de la entrega

| Qué | Dónde |
|---|---|
| Código | `preconsulta/`, `app.py` |
| Datos | `data/` |
| Modelo y métricas | `models/` |
| Casos del benchmark | `data/benchmark/casos.json` |
| Resultados de la evaluación | `resultados/` |
| Tests | `tests/` |
| Instrucciones de ejecución | `README.md` |
