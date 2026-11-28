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
