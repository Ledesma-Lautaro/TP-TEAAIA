import json
import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from preconsulta.agente import prompts
from preconsulta.agente.alarmas import detectar_alarmas
from preconsulta.agente.herramientas import (
    CAMPOS_ENTREVISTA,
    HERRAMIENTAS_ENTREVISTA,
    buscar_antecedentes,
    clasificar_neumonia,
    ficha_paciente,
)
from preconsulta.agente.llm import CuotaAgotadaError, descripcion_llm, invocar, usa_plantilla
from preconsulta.agente.resumen import Resumen, resumen_plantilla, verificar_resumen
from preconsulta.agente.validacion import BINARIAS, CAMPOS, ETIQUETAS, NUMERICAS, validar_dato
from preconsulta.config import VARIABLES
from preconsulta.ml.explicar import explicar

MAX_INTENTOS_RESUMEN = 2
DESPEDIDA = "Gracias, ya tengo todo lo necesario. El médico va a revisar esta información antes de verte."
MOTIVO_NO_INFORMADO = "No informado por el paciente"


def _unir(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class Estado(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    id_paciente: str
    validacion: Annotated[dict, _unir]
    alarmas: list
    entrevista_terminada: bool
    prediccion: dict
    explicacion: dict
    antecedentes: dict
    resumen: dict
    problemas_verificacion: list
    intentos_resumen: int
    traza: Annotated[list, operator.add]


def _pendientes(validacion):
    return [c for c in CAMPOS_ENTREVISTA if validacion.get(c, {}).get("estado") not in {"ok", "faltante"}]


def preparar(estado: Estado):
    ficha = ficha_paciente(estado["id_paciente"])
    if ficha is None:
        raise ValueError(f"Paciente inexistente: {estado['id_paciente']}")
    if "edad" in estado.get("validacion", {}):
        return {}
    return {
        "validacion": {"edad": validar_dato("edad", ficha["edad"])},
        "traza": [f"Paciente {ficha['id_paciente']} cargado desde la ficha (edad {ficha['edad']})."],
    }


def entrevista(estado: Estado):
    ficha = ficha_paciente(estado["id_paciente"])
    validacion = estado.get("validacion", {})
    completos = {c: v["valor"] if v["estado"] == "ok" else "faltante" for c, v in validacion.items() if v["estado"] in {"ok", "faltante"}}
    sistema = prompts.ENTREVISTA.format(
        nombre=ficha["nombre"],
        id_paciente=ficha["id_paciente"],
        edad=ficha["edad"],
        completos=json.dumps(completos, ensure_ascii=False),
        pendientes=", ".join(f"{c} ({ETIQUETAS[c]})" for c in _pendientes(validacion)) or "ninguno",
    )
    respuesta, _ = invocar(lambda llm: llm.bind_tools(HERRAMIENTAS_ENTREVISTA), [SystemMessage(sistema)] + estado.get("messages", []))
    return {"messages": [respuesta]}


def ejecutar_herramientas(estado: Estado):
    ultimo: AIMessage = estado["messages"][-1]
    validacion = dict(estado.get("validacion", {}))
    mensajes, traza, terminada = [], [], False
    herramientas = {h.name: h for h in HERRAMIENTAS_ENTREVISTA}

    for llamada in ultimo.tool_calls:
        nombre, args = llamada["name"], llamada["args"]
        if nombre == "terminar_entrevista":
            pendientes = _pendientes(validacion)
            if pendientes:
                salida = {"aceptado": False, "error": "Todavía faltan campos", "pendientes": pendientes}
                traza.append(f"Rechacé terminar la entrevista: faltan {', '.join(pendientes)}.")
            else:
                salida = {"aceptado": True}
                terminada = True
                traza.append("Entrevista terminada: todos los campos están registrados o marcados como faltantes.")
        elif nombre in herramientas:
            salida = herramientas[nombre].invoke(args)
            if salida["estado"] != "invalido" or salida["campo"] in CAMPOS:
                validacion[salida["campo"]] = salida
            traza.append(f"{nombre}({args.get('campo')}={args.get('valor', args.get('motivo'))!r}) → {salida['estado']}")
        else:
            salida = {"error": f"Herramienta desconocida: {nombre}"}
        mensajes.append(ToolMessage(json.dumps(salida, ensure_ascii=False), tool_call_id=llamada["id"]))

    if terminada and not ultimo.text:
        mensajes.append(AIMessage(DESPEDIDA))
    return {"messages": mensajes, "validacion": validacion, "entrevista_terminada": terminada, "traza": traza}


def validar(estado: Estado):
    validacion = dict(estado.get("validacion", {}))
    for campo in CAMPOS_ENTREVISTA:
        if campo not in validacion or validacion[campo]["estado"] not in {"ok", "faltante"}:
            previo = validacion.get(campo)
            validacion[campo] = {"campo": campo, "etiqueta": ETIQUETAS[campo], "estado": "faltante", "valor": None,
                                 "mensaje": previo["mensaje"] if previo else "No se informó"}
    faltantes = [c for c, v in validacion.items() if v["estado"] == "faltante"]
    alarmas = detectar_alarmas(validacion, estado.get("messages"))
    traza = [f"Validación final: {len(faltantes)} dato(s) faltante(s): {', '.join(faltantes) or 'ninguno'}."]
    traza.append(f"Señales de alarma: {' | '.join(a['texto'] for a in alarmas)}" if alarmas else "Señales de alarma: ninguna.")
    return {"validacion": validacion, "alarmas": alarmas, "traza": traza}


def clasificar(estado: Estado):
    datos = {c: v["valor"] for c, v in estado["validacion"].items() if v["estado"] == "ok"}
    prediccion = clasificar_neumonia.invoke({"datos": datos})
    explicacion = explicar({c: datos.get(c) for c in NUMERICAS + BINARIAS})
    return {"prediccion": prediccion, "explicacion": explicacion, "traza": [f"Clasificador: probabilidad {prediccion['probabilidad']} (umbral {prediccion['umbral']}) → {'sobre' if prediccion['clase'] == 'neumonía' else 'bajo'} el umbral (clase {prediccion['clase']})."]}


def recuperar(estado: Estado):
    antecedentes = buscar_antecedentes.invoke({"id_paciente": estado["id_paciente"]})
    ids = [n["id_nota"] for n in antecedentes["notas"]]
    mensaje = f"RAG: {len(ids)} de {antecedentes['notas_indexadas_del_paciente']} notas superaron el umbral ({', '.join(ids) or 'ninguna'})."
    return {"antecedentes": antecedentes, "traza": [mensaje]}


def _faltantes(estado):
    return [c for c, v in estado["validacion"].items() if v["estado"] == "faltante"]


def redactar_resumen(estado: Estado):
    validacion, antecedentes = estado["validacion"], estado["antecedentes"]
    declarado = {ETIQUETAS[c]: v["valor"] for c, v in validacion.items() if v["estado"] == "ok" and c != "edad"}
    for c in BINARIAS:
        if c in validacion and validacion[c]["estado"] == "ok":
            declarado[ETIQUETAS[c]] = "sí" if validacion[c]["valor"] else "no"
    for c in ["temp", "spo2", "fr", "fc"]:
        if c in validacion and validacion[c]["estado"] == "ok":
            declarado[ETIQUETAS[c]] = f"{validacion[c]['valor']:g} {VARIABLES[c][1]}"
    faltantes = [f"{validacion[c]['etiqueta']}: {validacion[c]['mensaje']}" for c in _faltantes(estado)]
    problemas = estado.get("problemas_verificacion") or []
    entrada = prompts.RESUMEN_ENTRADA.format(
        edad=validacion.get("edad", {}).get("valor"),
        declarado=json.dumps(declarado, ensure_ascii=False, indent=1),
        prediccion=json.dumps(estado["prediccion"], ensure_ascii=False),
        n_notas=len(antecedentes["notas"]),
        n_indexadas=antecedentes["notas_indexadas_del_paciente"],
        umbral=antecedentes["umbral"],
        notas="\n".join(f"- [{n['id_nota']} · {n['fecha']}] {n['texto']}" for n in antecedentes["notas"]) or "(ninguna)",
        faltantes="\n".join(f"- {f}" for f in faltantes) or "(ninguno)",
        correcciones=prompts.CORRECCIONES.format(problemas="\n".join(f"- {p}" for p in problemas)) if problemas else "",
    )
    intentos = estado.get("intentos_resumen", 0) + 1
    proveedor, modelo = descripcion_llm()
    motivo = validacion.get("motivo", {}).get("valor")
    nota_modelo = ""
    if usa_plantilla():
        resumen = resumen_plantilla(declarado, motivo, estado["prediccion"], antecedentes, faltantes)
    else:
        try:
            resumen, modelo = invocar(lambda llm: llm.with_structured_output(Resumen), [SystemMessage(prompts.RESUMEN), HumanMessage(entrada)])
        except CuotaAgotadaError:
            resumen = resumen_plantilla(declarado, motivo, estado["prediccion"], antecedentes, faltantes)
            modelo, nota_modelo = "plantilla", " porque se agotó la cuota del LLM"
    if validacion.get("motivo", {}).get("estado") != "ok":
        resumen.motivo = MOTIVO_NO_INFORMADO
    return {"resumen": resumen.model_dump(), "intentos_resumen": intentos, "traza": [f"Resumen redactado con {proveedor} ({modelo}){nota_modelo}, intento {intentos}."]}


def verificar(estado: Estado):
    problemas = verificar_resumen(estado["resumen"], estado["prediccion"], estado["antecedentes"], _faltantes(estado))
    if problemas:
        return {"problemas_verificacion": problemas, "traza": [f"Verificación: {len(problemas)} problema(s): " + " | ".join(problemas)]}
    return {"problemas_verificacion": [], "traza": ["Verificación: el resumen reproduce el clasificador, cita solo notas del paciente e incluye los faltantes."]}


def ruta_inicio(estado: Estado) -> Literal["validar", "entrevista"]:
    return "validar" if estado.get("entrevista_terminada") else "entrevista"


def ruta_entrevista(estado: Estado) -> Literal["ejecutar_herramientas", "__end__"]:
    ultimo = estado["messages"][-1]
    return "ejecutar_herramientas" if getattr(ultimo, "tool_calls", None) else END


def ruta_herramientas(estado: Estado) -> Literal["validar", "entrevista"]:
    return "validar" if estado.get("entrevista_terminada") else "entrevista"


def ruta_verificacion(estado: Estado) -> Literal["redactar_resumen", "__end__"]:
    if estado.get("problemas_verificacion") and estado.get("intentos_resumen", 0) < MAX_INTENTOS_RESUMEN:
        return "redactar_resumen"
    return END


def construir_grafo(checkpointer=None):
    g = StateGraph(Estado)
    g.add_node("preparar", preparar)
    g.add_node("entrevista", entrevista)
    g.add_node("ejecutar_herramientas", ejecutar_herramientas)
    g.add_node("validar", validar)
    g.add_node("clasificar", clasificar)
    g.add_node("recuperar", recuperar)
    g.add_node("redactar_resumen", redactar_resumen)
    g.add_node("verificar", verificar)

    g.add_edge(START, "preparar")
    g.add_conditional_edges("preparar", ruta_inicio)
    g.add_conditional_edges("entrevista", ruta_entrevista)
    g.add_conditional_edges("ejecutar_herramientas", ruta_herramientas)
    g.add_edge("validar", "clasificar")
    g.add_edge("clasificar", "recuperar")
    g.add_edge("recuperar", "redactar_resumen")
    g.add_edge("redactar_resumen", "verificar")
    g.add_conditional_edges("verificar", ruta_verificacion)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def desde_formulario(id_paciente: str, datos: dict) -> dict:
    validacion = {c: validar_dato(c, datos.get(c)) for c in CAMPOS_ENTREVISTA}
    return {"id_paciente": id_paciente, "validacion": validacion, "entrevista_terminada": True}
