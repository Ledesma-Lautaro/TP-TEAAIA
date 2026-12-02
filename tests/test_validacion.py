import pytest

from preconsulta.agente.validacion import validar_dato


@pytest.mark.parametrize(
    "campo, valor, estado, esperado",
    [
        ("temp", "38,9", "ok", 38.9),
        ("temp", "3.76", "fuera_de_rango", 37.6),
        ("spo2", "91 %", "ok", 91.0),
        ("spo2", "9.7", "fuera_de_rango", 97.0),
        ("fc", "no puedo", "faltante", None),
        ("fc", "No lo puedo medir", "faltante", None),
        ("temp", "no tengo termómetro", "faltante", None),
        ("temp", "98.6", "fuera_de_rango", 37.0),
        ("temp", "86", "fuera_de_rango", None),
        ("temp", "38 y medio", "ok", 38.5),
        ("fc", "80-90", "invalido", None),
        ("fc", "", "faltante", None),
        ("fr", "abc", "invalido", None),
        ("disnea", "Sí", "ok", 1),
        ("disnea", "no", "ok", 0),
        ("disnea", "a veces", "invalido", None),
        ("alergias", "No sé", "faltante", None),
        ("alergias", "Ninguna", "ok", "Ninguna"),
        ("presion", "120", "invalido", None),
    ],
)
def test_validar_dato(campo, valor, estado, esperado):
    r = validar_dato(campo, valor)
    assert r["estado"] == estado
    assert r["valor"] == esperado


def test_marcar_faltante_devuelve_el_mismo_formato_que_la_validacion():
    from preconsulta.agente.herramientas import marcar_faltante

    r = marcar_faltante.invoke({"campo": "fc", "motivo": "No pudo contarse el pulso"})
    assert r["estado"] == "faltante" and r["etiqueta"] == "Frecuencia cardíaca"
    assert marcar_faltante.invoke({"campo": "presion", "motivo": "x"})["estado"] == "invalido"
