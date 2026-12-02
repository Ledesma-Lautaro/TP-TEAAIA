# Plan de trabajo

Entrega: **6 de diciembre de 2026**. Tema 1: asistente de preconsulta médica (neumonía).

| Paso | Qué se entrega | Estado |
|---|---|---|
| 1. Datos y modelo ML | Dataset sintético, XGBoost, métricas, fairness y explicación SHAP | ✅ Hecho |
| 2. Notas clínicas y RAG | Notas simuladas, índice Chroma filtrado por paciente, evaluación de la recuperación | ✅ Hecho |
| 3. Agente y UI | Grafo LangGraph con tools, verificador y app Streamlit | ✅ Hecho |
| 4. Evaluación y entrega | Benchmark de 8 casos, tests, LLM juez, README e informe | ✅ Hecho |

## Stack (todo gratuito)

| Pieza | Elección | Función |
|---|---|---|
| Modelo ML | XGBoost + scikit-learn | Estimar la probabilidad de neumonía |
| LLM | Gemini Flash (Google AI Studio, gratis); Groq o modo plantilla como alternativas | Conversar, decidir qué tool usar, redactar el resumen, evaluar |
| Embeddings | paraphrase-multilingual-mpnet-base-v2 (sentence-transformers, local) | Convertir notas en vectores sin gastar cuota |
| Base vectorial | Chroma | Guardar y buscar notas, filtrando por paciente |
| Orquestación | LangGraph + LangChain | Flujo del agente, estado y tools |
| Interfaz | Streamlit | Demo para la cátedra (basada en el prototipo) |
