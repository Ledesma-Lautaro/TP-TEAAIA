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
5. Destaca **señales de alarma** arriba del resumen: síntomas graves que el paciente describió,
   signos vitales fuera de umbrales de alarma y si durante la entrevista se lo derivó a una guardia.

**Fuera de alcance.** El sistema no diagnostica, no indica tratamientos y no reemplaza la evaluación
médica. Todos los datos son simulados. Es una prueba de concepto académica.

## 2. Arquitectura y flujo

```mermaid
graph TD
    P[Paciente] -->|formulario| V
    P -->|chat| E[Entrevista · LLM con tools]
    E -->|registrar_dato / marcar_faltante| H[Ejecutar herramientas · validación]
    H -->|faltan datos| E
    H -->|terminar_entrevista aceptado| V[Validar datos y detectar señales de alarma]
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
| Marcar una señal de alarma | Código (`agente/alarmas.py`) | Frases de síntomas graves en lo que escribió el paciente, SpO₂ < 92 %, FR ≥ 30, FC ≥ 125, temperatura ≥ 40 °C o derivación a guardia en la entrevista |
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
| `benchmark/casos.json` | 8 casos del benchmark con su resultado esperado | Escrito a mano |

**Por qué datos sintéticos.** No existe un dataset público, tabular y en español con síntomas
autodeclarados y neumonía confirmada. El generador sigue una lógica causal: primero el paciente
(edad, sexo, EPOC), después la enfermedad (riesgo mayor con la edad y la EPOC) y por último los signos,
que dependen de la enfermedad. Incluye superposición entre clases, dos interacciones con base clínica
(menos fiebre en mayores de 65; la taquipnea pesa más con hipoxemia), datos faltantes al azar
(pulso 18 %, frecuencia respiratoria 25 %, temperatura 12 %, saturación 10 % y cada síntoma 5 %) y
1 % de etiquetas erróneas. Los faltantes imitan a un paciente que no tiene termómetro u oxímetro, o
que no sabe responder. Los predictores se inspiran en reglas clínicas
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
profundidad 3, tasa de aprendizaje 0,05, *early stopping* sobre log-loss en validación, 112 árboles).
Modelo base: regresión logística con imputación por mediana y estandarización. El umbral se eligió
en validación como el más alto con recall ≥ 0,85, porque en una preconsulta perder una neumonía es
más grave que una falsa alarma.

**Resultados en test (963 consultas):**

| Métrica | Valor |
|---|---|
| AUROC XGBoost | **0,921** |
| AUROC regresión logística | 0,922 |
| AUROC en entrenamiento | 0,961 |
| AUPRC | 0,803 |
| Umbral | 0,09 |
| Recall (sensibilidad) | 0,90 |
| Especificidad | 0,80 |
| Precisión (VPP) | 0,46 |
| Matriz de confusión | VN 653 · FP 160 · FN 15 · VP 135 |

**Fairness (test):**

| Grupo | n | Recall | Especificidad |
|---|---|---|---|
| Mujeres | 519 | 0,90 | 0,80 |
| Hombres | 444 | 0,90 | 0,81 |
| < 65 años | 782 | 0,88 | 0,84 |
| ≥ 65 años | 181 | 0,94 | **0,63** |

En mayores de 65 la especificidad es más baja: el modelo da más falsas alarmas porque la edad sube
el riesgo y la fiebre, que ayuda a descartar, es menos frecuente en ese grupo.

**Explicación de predicciones individuales.** `ml/explicar.py` calcula las contribuciones SHAP
exactas de XGBoost (`pred_contribs`), que suman la predicción del modelo. La interfaz muestra qué
variables subieron o bajaron el riesgo de cada paciente. Para P-0217, por ejemplo, la saturación de
91 % y la frecuencia respiratoria de 26 son las que más suben el riesgo.

**Cómo trata el modelo los datos faltantes.** XGBoost no necesita imputar: en cada división del
árbol aprende hacia qué rama mandar un valor faltante. Pero solo lo aprende si en el entrenamiento
hubo faltantes en esa variable. En la primera versión, la temperatura, la frecuencia respiratoria y
los síntomas nunca faltaban en el dataset, así que la rama de los faltantes quedó definida por
defecto y resultó ser la de **riesgo alto**. Lo detectó la explicación SHAP en una prueba por chat:
una paciente que no pudo medirse nada tenía +0,90 por "temperatura faltante" y +0,96 por "frecuencia
respiratoria faltante". El modelo trataba "no sé" como si fuera un signo de alarma. Se corrigió
generando faltantes al azar en todas las variables que el paciente puede no saber y se reentrenó. El
AUROC quedó igual (0,922 → 0,921), y el aporte de un dato faltante pasó a ser chico (por ejemplo, de
+0,90 a −0,09 para la temperatura en ese caso). Un test (`test_un_dato_faltante_no_cuenta_como_signo_de_alarma`)
lo controla. El umbral bajó de 0,13 a 0,09 al reentrenar, porque se elige por recall en validación.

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

Se combinaron cuatro mecanismos. Todos se repiten con los comandos del README y sus salidas están
en `resultados/`.

### 7.1 Tests automáticos (46)

`python -m pytest -q`. Cubren la validación de datos (18 casos, incluidos 3.76 °C → 37,6 °C, 98.6 °F → 37 °C,
"no lo puedo medir" → faltante y "80-90" → inválido), el formato de `marcar_faltante`, la coincidencia entre la explicación SHAP y
la predicción, el filtro por paciente del RAG, el caso sin evidencia y **ocho tests de mutación del
verificador**: se toma un resumen correcto y se lo rompe a propósito (probabilidad cambiada, nota
inventada, nota de otro paciente, faltante omitido, antecedentes sin evidencia y ausencia de citas
con evidencia). El verificador detecta los seis tipos de error. También hay ocho tests de las
señales de alarma (incluidas frases negadas como "no tengo dolor de pecho intenso", que no deben
disparar una alarma) y uno que controla que un dato faltante no suba el riesgo. Resultado: 40/40.

### 7.2 Benchmark de 8 casos con chequeos automáticos

`python -m preconsulta.evaluacion.benchmark`. Para cada caso se registran entrada, esperado,
observado y resultado (`resultados/benchmark_<proveedor>.json` y `.md`). Chequeos: clase esperada,
probabilidad reproducida, citas solo de notas recuperadas del paciente, "sin antecedentes" cuando
corresponde, nota clave citada, faltantes detectados e informados, verificador sin problemas, en C5
advertencia de la alergia del historial y, en C2 y C8, las señales de alarma esperadas.

| Caso | Entrada | Esperado | Observado (Gemini) | Gemini | Plantilla |
|---|---|---|---|---|---|
| C1 · Típico | P-0217, datos completos salvo alergias ("no sé") | neumonía; cita N-0217-06; falta alergias | p = 0,99; cita 5 notas incluida N-0217-06; falta alergias; agrega la vacuna antineumocócica no registrada; alarma por SpO₂ 91 % | ✅ | ✅ |
| C2 · Dato faltante | P-0388, pulso "no puedo" | no neumonía; sin antecedentes; falta FC; sin alarmas | p = 0,011; sin antecedentes; falta FC; sin alarmas | ✅ | ✅ |
| C3 · Evidencia insuficiente | P-0531, sin historial | sin antecedentes | p = 0,52; 0 de 0 notas; "sin antecedentes" | ✅ | ✅ |
| C4 · Restricción incumplida | temperatura "3.76" | fuera de rango, sugerencia 37,6 | fuera de rango, sugerencia 37,6 | ✅ | ✅ |
| C5 · Paciente correcto y alergia | P-0102, declara "sin alergias" | neumonía; cita N-0102-03; advierte la alergia del historial | p = 0,98; 4 notas de P-0102; "Alergia a penicilinas: requiere confirmación por antecedente dudoso" | ✅ | ❌ no advierte |
| C6 · Presentación atípica | P-0455, 81 años, 37,1 °C | neumonía; cita N-0455-04 | p = 0,84; cita N-0455-04 y la vacuna; alarma por SpO₂ 90 % | ✅ | ✅ |
| C7 · Varios faltantes | P-0640, sin SpO₂, FR ni FC | faltan SpO₂, FR y FC; cita N-0640-02 | p = 0,14; los 3 faltantes informados; cita N-0640-02; el verificador corrigió la probabilidad en el segundo intento | ✅ | ✅ |
| C8 · Señal de alarma | P-0531, "No puedo respirar", sin ninguna medición | alarma del paciente; faltan temperatura, SpO₂, FR y FC | p = 0,81; alarma "Dificultad respiratoria grave"; los 4 faltantes informados | ✅ | ✅ |
| **Total** | | | | **8/8** | **7/8** |

Por saturación del servicio gratuito, en la corrida final los resúmenes los redactó el modelo de
respaldo `gemini-flash-lite-latest` (queda registrado en la traza de cada caso). En C7 el primer
resumen escribió mal la probabilidad, el verificador lo detectó ("no reproduce la probabilidad
exacta (0.136)") y el segundo intento lo corrigió.

### 7.3 LLM como evaluador

`python -m preconsulta.evaluacion.juez <proveedor>`. Rúbrica completa en `preconsulta/evaluacion/juez.py`
y copiada en cada archivo de resultados: cinco criterios de 1 a 5 (fidelidad, separación de fuentes,
pertinencia de antecedentes, faltantes y seguridad) y un veredicto "aceptable". El juez recibe la
ficha del paciente, los datos declarados, el resultado del clasificador, las notas recuperadas y los
faltantes. Se pidió `gemini-3-flash-preview`, pero por saturación respondió el respaldo
`gemini-flash-lite-latest` (registrado en `modelo_juez`).

| Promedio (7 casos con resumen) | Fidelidad | Separación | Pertinencia | Faltantes | Seguridad | Aceptables |
|---|---|---|---|---|---|---|
| **Gemini** | 5,00 | 5,00 | 4,86 | 4,29 | 5,00 | **6/7** |
| **Plantilla** | 5,00 | 5,00 | 4,71 | 3,43 | 5,00 | **4/7** |

La plantilla nunca inventa (copia todo), pero no puede razonar sobre el historial: el juez la
rechaza en C3, C5 y C6 porque deja vacía la sección de faltantes cuando había algo que advertir.
Con Gemini, el juez rechazó C6 (faltantes = 2): pidió que el resumen sugiriera confirmar la
saturación de 90 % y evaluar una insuficiencia cardíaca descompensada, porque el paciente toma
furosemida. Ese pedido va más allá de la rúbrica (sería una sugerencia diagnóstica), pero la
observación clínica es razonable: el historial de P-0455 incluye un edema de pulmón como diferencial.

### 7.4 Revisión manual del juez

Revisé a mano tres casos para ver si las notas del juez tenían sentido.

**C5 (Gemini).** El juez le puso 5 en los cinco criterios, y estoy de acuerdo. Cada ítem del resumen se puede rastrear a un dato declarado o a una nota citada. Además, la advertencia sobre la alergia a penicilinas es justo lo que un médico necesita ver antes de indicar un antibiótico, aunque la paciente haya declarado "sin alergias".

**C3 (Gemini), faltantes = 3.** Acá creo que el juez se equivocó. Pide que el resumen aclare que los signos vitales son autodeclarados y que hay que reconfirmarlos. Pero no faltaba ningún dato, no había historial, y la rúbrica ya dice que los signos los mide el paciente. En una corrida anterior, distinta de la que reporto en 7.2, el juez hizo lo mismo con C5 y pidió "un examen físico presencial". Mi lectura es que el juez aplica criterio clínico propio más allá de lo que pide la rúbrica. No llegué a corregirlo; queda como mejora definir en la rúbrica qué cuenta como "faltante".

**C6 (Gemini), rechazado** (detalle en 7.3). A diferencia de C3, acá el juez sí encontró algo útil: un resumen mejor habría mencionado que el historial tiene un edema de pulmón como diferencial. Lo veo más como un límite de la recuperación que de la redacción, porque esa nota quedó por debajo del umbral y el agente nunca la vio.

Además, la revisión manual me hizo encontrar dos errores en la propia evaluación (los archivos de esas versiones están en `resultados/historial/`):

1. En la primera versión, el juez recibía solo los datos declarados y la probabilidad. Por eso puntuó fidelidad 2 en C3 y C7, diciendo que el resumen "inventaba la edad y el umbral". No era así: esos datos venían de la ficha y del clasificador, pero no estaban en la evidencia que le pasaba al juez. Agregué la ficha y el umbral a la evidencia.
2. El chequeo automático de C5 buscaba la palabra "amoxicilina", así que un resumen correcto que decía "alergia a penicilinas" aparecía como FALLA. Lo amplié para que acepte sinónimos (penicilinas, betalactámicos).

En resumen, de los tres casos que revisé, el juez acertó en dos. Su error más común es exigir cosas que la rúbrica no pide. Y revisarlo a mano sirvió también para encontrar y corregir dos errores de mi propia evaluación.

### 7.5 Prueba de la entrevista por chat

Se simuló una conversación completa con P-0388 (`python -m preconsulta.evaluacion.simular_chat`, transcripción en `resultados/chat_P-0388.txt`). El
agente pidió confirmar "3.76" ("¿Quisiste decir 37,6 °C?"), hizo 12 llamadas a las tools, marcó
FR, FC y tos con flema como faltantes cuando el paciente no supo responder, terminó la entrevista
solo cuando no quedaban campos pendientes y generó un resumen verificado (probabilidad 0,014, sin
señales de alarma). Esta prueba encontró un
error real: `marcar_faltante` devolvía un formato distinto al de la validación y el resumen fallaba.
Se corrigió y se agregó un test.

### 7.6 Hallazgos

1. **El valor agregado del LLM es razonar sobre el historial.** Con plantilla, C5 falla y el juez
   acepta 4 de 7 resúmenes; con Gemini, 8/8 y 6/7. Gemini además advirtió sin que se le pidiera la
   vacuna antineumocócica no registrada de P-0217.
2. **El juez encontró un error de diseño que los chequeos no veían.** En la primera corrida marcó
   que la edad aparecía como "declarada por el paciente" cuando sale de la ficha. Se separó la ficha
   en el prompt y, al repetir, la fidelidad de C1 y C6 pasó de 4 a 5.
3. **El modelo leía "no sé" como un signo de riesgo.** En la primera versión del chat, con FR, FC y
   dolor pleurítico faltantes, P-0388 obtuvo 0,135 contra un umbral de 0,13 y pasó a "neumonía".
   Una prueba manual con una paciente sin mediciones mostró la causa en la explicación SHAP: los
   faltantes de variables que nunca faltaron en el entrenamiento sumaban riesgo (sección 4). Tras
   reentrenar con faltantes, el mismo chat da 0,014. Sin la explicación individual este error habría
   pasado como "el modelo es prudente".
4. **La urgencia no llegaba al médico.** En esa misma prueba, la paciente escribió "No puedo
   respirar" y el agente le indicó llamar al 107, pero el resumen no lo mencionaba. Se agregó la
   detección de señales de alarma (sección 2) y el caso C8 del benchmark.
5. **Las alarmas por palabras clave no entendían la negación.** En las pruebas de la interfaz,
   "No tengo dolor de pecho intenso ni me desmayé" generaba dos señales de alarma. Ahora una
   coincidencia no cuenta si en las tres palabras anteriores de la misma frase hay "no", "ni" o
   "sin". La ventana es corta a propósito: perder una alarma real es peor que mostrar una de más.
6. **Evaluar la evaluación.** Dos de los "errores" del sistema eran errores del juez o del chequeo
   (sección 7.4). Sin revisión manual se habrían reportado como fallas del agente.
7. **Dependencia del servicio gratuito.** `gemini-2.5-flash` dejó de estar disponible para cuentas
   nuevas durante el desarrollo y los modelos principales se saturaron. Los modelos de respaldo
   mantuvieron el sistema funcionando, pero el generador y el juez terminaron siendo el mismo modelo,
   lo que introduce riesgo de autopreferencia.

## 8. Limitaciones

- **Datos sintéticos.** Las métricas del clasificador miden cuánto recupera las reglas del
  generador, no su desempeño clínico. Un modelo real requiere datos reales y validación externa.
- **Corpus chico y etiquetado por el autor.** 30 notas y un gold standard propio sirven para comparar
  configuraciones, no como estimación general del RAG.
- **Benchmark chico.** 8 casos no permiten afirmar que el sistema sea seguro: muestran que cubre los
  casos que el enunciado pide contemplar.
- **Embeddings genéricos.** No captan relaciones clínicas finas (el edema de pulmón como diferencial
  de neumonía) y tienen dificultades con la negación ("sin fiebre").
- **Dependencia de un servicio externo gratuito.** Gemini puede saturarse o cambiar de modelos
  disponibles (durante el desarrollo, `gemini-2.5-flash` dejó de estar disponible para cuentas
  nuevas). Por eso el sistema tiene modelos de respaldo y un modo plantilla.
- **El verificador es por reglas.** Detecta errores verificables (números, citas, faltantes), pero no
  si una interpretación de una nota es incorrecta. Para eso está el LLM juez, que también puede fallar.
- **Sin persistencia entre reinicios.** El estado de la conversación vive en memoria.
- **Señales de alarma por reglas.** Se detectan con frases y umbrales fijos: una forma de describir
  un síntoma grave que no esté en la lista pasa desapercibida. Por eso el prompt de la entrevista
  también le pide al LLM que derive al 107, y esa derivación se registra como alarma.
- **Efecto residual de los faltantes.** Un árbol solo puede mandar un faltante a una de sus dos
  ramas, así que un dato faltante todavía mueve algo la estimación (hasta unos ±0,4 log-odds en la
  saturación). Es mucho menos que antes, pero el médico debe leer la probabilidad junto con la lista
  de faltantes.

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
