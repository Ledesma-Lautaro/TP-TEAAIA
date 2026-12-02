import re

from langchain_core.messages import AIMessage, HumanMessage

from preconsulta.agente.resumen import _norm

SINTOMAS_GRAVES = {
    "Dificultad respiratoria grave": r"no (puedo|podes|puede) respirar|me ahogo|me estoy ahogando|me falta mucho el aire|no me entra el aire|no puedo hablar",
    "Dolor de pecho intenso": r"dolor (de|en el) pecho (muy )?(intenso|fuerte|terrible)|me aprieta el pecho",
    "Labios o dedos azulados": r"(labios|dedos|unas) (morados|azul)",
    "Confusión o somnolencia": r"confundid|confusion mental|desorientad|no se donde estoy|me desmaye|desmayo|me cuesta mantenerme despiert",
}

SIGNOS_VITALES = {
    "spo2": (lambda v: v < 92, "Saturación de oxígeno de {v:g} %, por debajo de 92 %"),
    "fr": (lambda v: v >= 30, "Frecuencia respiratoria de {v:g} resp/min, igual o mayor a 30"),
    "fc": (lambda v: v >= 125, "Frecuencia cardíaca de {v:g} lat/min, igual o mayor a 125"),
    "temp": (lambda v: v >= 40, "Temperatura de {v:g} °C, igual o mayor a 40"),
}

NEGACION = r"\b(no|ni|sin|nunca|tampoco|nada de)\b"
SEPARADORES = r"[.;,:!?\n]|\by\b|\bpero\b|\baunque\b"

DERIVACION = r"\b107\b|guardia|emergencia"


def _negado(texto, inicio):
    clausula = re.split(SEPARADORES, texto[:inicio])[-1]
    return bool(re.search(NEGACION, " ".join(clausula.split()[-3:])))


def menciona(patron, texto):
    return any(not _negado(texto, m.start()) for m in re.finditer(patron, texto))


def detectar_alarmas(validacion: dict, mensajes: list | None = None) -> list[dict]:
    mensajes = mensajes or []
    textos = [validacion.get("motivo", {}).get("valor") or ""]
    textos += [m.content for m in mensajes if isinstance(m, HumanMessage) and isinstance(m.content, str)]
    texto_paciente = _norm(". ".join(textos))

    alarmas = []
    for nombre, patron in SINTOMAS_GRAVES.items():
        if menciona(patron, texto_paciente):
            alarmas.append({"origen": "Paciente", "texto": f"{nombre}: el paciente lo describió con sus palabras."})
    for campo, (supera, mensaje) in SIGNOS_VITALES.items():
        dato = validacion.get(campo, {})
        if dato.get("estado") == "ok" and supera(dato["valor"]):
            alarmas.append({"origen": "Signos vitales", "texto": mensaje.format(v=dato["valor"])})
    if any(isinstance(m, AIMessage) and m.text and re.search(DERIVACION, _norm(m.text)) for m in mensajes):
        alarmas.append({"origen": "Agente", "texto": "Durante la entrevista se le indicó al paciente ir a una guardia o llamar al 107."})
    return alarmas
