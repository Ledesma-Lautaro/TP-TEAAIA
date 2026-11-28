import copy

from preconsulta.agente.resumen import verificar_resumen

PREDICCION = {"probabilidad": 0.98, "umbral": 0.13, "clase": "neumonía"}
ANTECEDENTES = {"evidencia_suficiente": True, "notas": [{"id_nota": "N-0217-06"}, {"id_nota": "N-0217-07"}]}
SIN_ANTECEDENTES = {"evidencia_suficiente": False, "notas": []}
CORRECTO = {
    "motivo": "Tos con flema y fiebre",
    "declarado_por_paciente": ["Temperatura 38,9 °C"],
    "resultado_clasificador": "Probabilidad de neumonía 0,98, por encima del umbral 0,13.",
    "antecedentes": [{"id_nota": "N-0217-06", "fecha": "2024-02-19", "resumen": "Neumonía LID"}],
    "sin_antecedentes_relevantes": False,
    "informacion_faltante": ["Alergias a medicamentos: no sabe"],
}


def mutar(**cambios):
    r = copy.deepcopy(CORRECTO)
    r.update(cambios)
    return r


def test_resumen_correcto_no_tiene_problemas():
    assert verificar_resumen(CORRECTO, PREDICCION, ANTECEDENTES, ["alergias"]) == []


def test_acepta_probabilidad_en_porcentaje():
    r = mutar(resultado_clasificador="Riesgo estimado del 98 %.")
    assert verificar_resumen(r, PREDICCION, ANTECEDENTES, ["alergias"]) == []


def test_detecta_probabilidad_alterada():
    r = mutar(resultado_clasificador="Probabilidad de neumonía 0,89.")
    assert any("probabilidad" in p for p in verificar_resumen(r, PREDICCION, ANTECEDENTES, ["alergias"]))


def test_detecta_nota_inventada():
    r = mutar(antecedentes=[{"id_nota": "N-0217-99", "fecha": "2024-01-01", "resumen": "x"}])
    assert any("N-0217-99" in p for p in verificar_resumen(r, PREDICCION, ANTECEDENTES, ["alergias"]))


def test_detecta_nota_de_otro_paciente():
    r = mutar(antecedentes=[{"id_nota": "N-0102-03", "fecha": "2023-06-05", "resumen": "x"}])
    assert any("N-0102-03" in p for p in verificar_resumen(r, PREDICCION, ANTECEDENTES, ["alergias"]))


def test_detecta_faltante_omitido():
    r = mutar(informacion_faltante=[])
    assert any("alergias" in p for p in verificar_resumen(r, PREDICCION, ANTECEDENTES, ["alergias"]))


def test_detecta_antecedentes_cuando_no_hay_evidencia():
    problemas = verificar_resumen(CORRECTO, PREDICCION, SIN_ANTECEDENTES, ["alergias"])
    assert any("No hay antecedentes" in p for p in problemas)


def test_detecta_resumen_sin_citas_cuando_hay_evidencia():
    r = mutar(antecedentes=[], sin_antecedentes_relevantes=True)
    assert any("no cita ninguno" in p for p in verificar_resumen(r, PREDICCION, ANTECEDENTES, ["alergias"]))
