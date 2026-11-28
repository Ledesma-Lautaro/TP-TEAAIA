# Plan de trabajo

Entrega: **6 de diciembre de 2026**. Tema 1: asistente de preconsulta médica (neumonía).

| Paso | Fechas | Qué se entrega | Estado |
|---|---|---|---|
| 1. Datos y modelo ML | 26 al 28 nov | Dataset sintético, XGBoost entrenado, métricas y fairness | ✅ Hecho |
| 2. Notas clínicas y RAG | 29 nov al 1 dic | Notas simuladas con id, fecha y paciente; índice vectorial filtrado por paciente | ✅ Hecho |
| 3. Agente y UI | 1 al 3 dic | Grafo LangGraph con tools (validar, clasificar, recuperar, resumir); app Streamlit | Pendiente |
| 4. Evaluación y entrega | 4 al 6 dic | Benchmark de 6 casos, README reproducible, diagrama e informe | Pendiente |

## Stack (todo gratuito)

| Pieza | Elección | Función |
|---|---|---|
| Modelo ML | XGBoost + scikit-learn | Estimar la probabilidad de neumonía |
| LLM | Gemini Flash (Google AI Studio, gratis); Groq como respaldo | Conversar, decidir qué tool usar, redactar el resumen |
| Embeddings | paraphrase-multilingual-mpnet-base-v2 (sentence-transformers, local) | Convertir notas en vectores sin gastar cuota |
| Base vectorial | Chroma | Guardar y buscar notas, filtrando por paciente |
| Orquestación | LangGraph + LangChain | Flujo del agente, estado y tools |
| Interfaz | Streamlit | Demo para la cátedra (basada en el prototipo) |
