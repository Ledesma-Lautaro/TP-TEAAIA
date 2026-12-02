import pytest
from langchain_core.messages import AIMessage, HumanMessage

from preconsulta.agente.alarmas import detectar_alarmas
from preconsulta.agente.validacion import validar_dato


def _validacion(**datos):
    return {c: validar_dato(c, v) for c, v in datos.items()}


def test_detecta_sintoma_grave_y_derivacion_del_agente():
    mensajes = [AIMessage("¿Por qué consultás hoy?"), HumanMessage("No puedo respirar"),
                AIMessage("Por favor andá a la guardia más cercana o llamá al 107 ahora mismo.")]
    alarmas = detectar_alarmas(_validacion(motivo="No puedo respirar"), mensajes)
    origenes = [a["origen"] for a in alarmas]
    assert origenes.count("Paciente") == 1
    assert "Agente" in origenes


def test_detecta_signos_vitales_de_alarma():
    alarmas = detectar_alarmas(_validacion(motivo="Tos y fiebre", spo2="89", fr="32", fc="90", temp="38.5"))
    textos = " ".join(a["texto"] for a in alarmas)
    assert "Saturación" in textos and "respiratoria" in textos
    assert "cardíaca" not in textos and "Temperatura" not in textos


def test_consulta_leve_sin_alarmas():
    assert detectar_alarmas(_validacion(motivo="Tos seca desde hace 3 días", spo2="97", fr="18", temp="37.6")) == []


@pytest.mark.parametrize("motivo", ["Tos seca. No tengo dolor de pecho intenso ni me desmayé", "No estoy confundido",
                                    "Perdón por la confusión", "Sin dolor de pecho fuerte"])
def test_sintomas_negados_no_son_alarma(motivo):
    assert detectar_alarmas(_validacion(motivo=motivo)) == []


def test_negacion_de_otra_frase_no_oculta_la_alarma():
    alarmas = detectar_alarmas(_validacion(motivo="No puedo dormir y me ahogo"), [HumanMessage("No"), HumanMessage("Me ahogo")])
    assert [a["origen"] for a in alarmas] == ["Paciente"]
