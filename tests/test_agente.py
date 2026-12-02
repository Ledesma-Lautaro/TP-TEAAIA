import pytest
from langchain_core.messages import AIMessage

from preconsulta.agente import grafo, llm
from preconsulta.agente.herramientas import CAMPOS_ENTREVISTA
from preconsulta.agente.resumen import Resumen
from preconsulta.agente.validacion import validar_dato

ERROR_CUOTA_DIARIA = "429 RESOURCE_EXHAUSTED quota exceeded for metric generate_content_free_tier_requests, limit: 20 per day"


def _estado(**datos):
    validacion = {c: validar_dato(c, datos.get(c)) for c in CAMPOS_ENTREVISTA}
    return {
        "validacion": validacion,
        "antecedentes": {"notas": [], "notas_indexadas_del_paciente": 0, "umbral": 0.45},
        "prediccion": {"probabilidad": 0.11, "umbral": 0.09, "clase": "neumonía"},
    }


def _resumen_inventado():
    return Resumen(motivo="Tos con flema", declarado_por_paciente=["Tos con flema"], resultado_clasificador="p = 0.11",
                   antecedentes=[], sin_antecedentes_relevantes=True, informacion_faltante=[])


def test_el_resumen_no_inventa_el_motivo_si_falta(monkeypatch):
    monkeypatch.setattr(grafo, "usa_plantilla", lambda: False)
    monkeypatch.setattr(grafo, "invocar", lambda armar, mensajes: (_resumen_inventado(), "modelo-falso"))
    salida = grafo.redactar_resumen(_estado(tos_prod="sí"))
    assert salida["resumen"]["motivo"] == grafo.MOTIVO_NO_INFORMADO


def test_sin_cuota_el_resumen_se_arma_con_la_plantilla(monkeypatch):
    def sin_cuota(armar, mensajes):
        raise llm.CuotaAgotadaError(ERROR_CUOTA_DIARIA)

    monkeypatch.setattr(grafo, "usa_plantilla", lambda: False)
    monkeypatch.setattr(grafo, "invocar", sin_cuota)
    salida = grafo.redactar_resumen(_estado(motivo="Fiebre y tos", temp="38.4"))
    assert salida["resumen"]["motivo"] == "Fiebre y tos"
    assert "cuota" in salida["traza"][0]


def test_al_terminar_la_entrevista_el_agente_se_despide():
    datos = dict(motivo="Tos", temp="37.5", spo2="97", fr="18", fc="80", tos_prod="no", disnea="no", pleur="no",
                 epoc="no", medicacion="Ninguna", alergias="Ninguna")
    estado = _estado(**datos)
    estado["messages"] = [AIMessage("", tool_calls=[{"name": "terminar_entrevista", "args": {}, "id": "1"}])]
    salida = grafo.ejecutar_herramientas(estado)
    assert salida["entrevista_terminada"]
    assert salida["messages"][-1].content == grafo.DESPEDIDA


class _LLMFalso:
    def __init__(self, error=None):
        self.error = error

    def invoke(self, mensajes):
        if self.error:
            raise RuntimeError(self.error)
        return "respuesta"


def test_un_modelo_sin_cuota_diaria_se_saltea_en_los_pedidos_siguientes(monkeypatch):
    llamados = []

    def crear(modelo):
        llamados.append(modelo)
        return _LLMFalso(ERROR_CUOTA_DIARIA if modelo == "principal" else None)

    monkeypatch.setattr(llm, "modelos_candidatos", lambda: ["principal", "respaldo"])
    monkeypatch.setattr(llm, "crear_llm", crear)
    monkeypatch.setattr(llm, "AGOTADOS_POR_HOY", set())
    assert llm.invocar(lambda x: x, []) == ("respuesta", "respaldo")
    assert llm.invocar(lambda x: x, []) == ("respuesta", "respaldo")
    assert llamados == ["principal", "respaldo", "respaldo"]


def test_si_todos_los_modelos_estan_sin_cuota_avisa_con_un_error_propio(monkeypatch):
    monkeypatch.setattr(llm, "modelos_candidatos", lambda: ["principal", "respaldo"])
    monkeypatch.setattr(llm, "crear_llm", lambda modelo: _LLMFalso("429 RESOURCE_EXHAUSTED per minute"))
    monkeypatch.setattr(llm, "AGOTADOS_POR_HOY", set())
    with pytest.raises(llm.CuotaAgotadaError):
        llm.invocar(lambda x: x, [])
