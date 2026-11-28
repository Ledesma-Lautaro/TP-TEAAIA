import json

from langchain_core.messages import AIMessage, HumanMessage

from preconsulta.agente.grafo import construir_grafo
from preconsulta.agente.llm import usa_plantilla
from preconsulta.evaluacion.benchmark import DIR_RESULTADOS

SALUDO = "Hola. Te hago unas preguntas para que el equipo médico tenga tu información antes de verte. ¿Por qué consultás hoy?"
TURNOS = ["tengo tos seca y un poco de fiebre hace 3 días", "3.76", "sí, 37,6", "97", "no", "no sé contarla", "ahora no puedo",
          "no", "no", "no tengo ninguna enfermedad", "no tomo nada", "no soy alérgico a nada", "nada más", "nada más"]


def simular(id_paciente="P-0388", turnos=TURNOS):
    if usa_plantilla():
        raise SystemExit("La simulación del chat necesita un LLM. Configurá GOOGLE_API_KEY en .env.")
    grafo = construir_grafo()
    config = {"configurable": {"thread_id": f"simulacion-{id_paciente}"}}
    lineas = [f"AGENTE: {SALUDO}"]
    estado = {}
    for i, texto in enumerate(turnos):
        entrada = {"messages": [HumanMessage(texto)]}
        if i == 0:
            entrada = {"id_paciente": id_paciente, "messages": [AIMessage(SALUDO), HumanMessage(texto)]}
        estado = grafo.invoke(entrada, config)
        respuesta = [m for m in estado["messages"] if isinstance(m, AIMessage) and m.text][-1].text
        lineas += [f"PACIENTE: {texto}", f"AGENTE: {respuesta}"]
        if estado.get("resumen"):
            break
    lineas += ["", "TRAZA:"] + estado.get("traza", [])
    if estado.get("resumen"):
        lineas += ["", "RESUMEN:", json.dumps(estado["resumen"], ensure_ascii=False, indent=1)]
    texto = "\n".join(lineas)
    DIR_RESULTADOS.mkdir(exist_ok=True)
    (DIR_RESULTADOS / f"chat_{id_paciente}.txt").write_text(texto + "\n", encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    simular()
