from preconsulta.ml.explicar import explicar
from preconsulta.ml.predecir import predecir
from preconsulta.rag.recuperar import recuperar_antecedentes

CASO_A = dict(edad=67, temp=38.9, spo2=91, fr=26, fc=104, tos_prod=1, disnea=1, pleur=1, epoc=1)
CASO_B = dict(edad=34, temp=37.6, spo2=97, fr=18, fc=None, tos_prod=0, disnea=0, pleur=0, epoc=0)


def test_prediccion_de_los_casos_del_prototipo():
    assert predecir(CASO_A)["clase"] == "neumonía"
    b = predecir(CASO_B)
    assert b["clase"] == "no neumonía"
    assert b["variables_faltantes"] == ["fc"]


def test_explicacion_coincide_con_la_prediccion():
    for caso in (CASO_A, CASO_B):
        assert abs(explicar(caso)["probabilidad"] - predecir(caso)["probabilidad"]) < 0.002


def test_un_dato_faltante_no_cuenta_como_signo_de_alarma():
    sin_mediciones = dict(CASO_B, temp=None, fr=None, pleur=None)
    aportes = {a["campo"]: a["aporte_logodds"] for a in explicar(sin_mediciones)["todos"]}
    assert all(abs(aportes[c]) < 0.5 for c in ("temp", "fr", "fc", "pleur"))
    assert predecir(sin_mediciones)["clase"] == "no neumonía"


def test_rag_solo_devuelve_notas_del_paciente():
    for pid in ["P-0217", "P-0102", "P-0455", "P-0640"]:
        r = recuperar_antecedentes(pid)
        assert r["notas"]
        assert all(n["id_nota"].startswith("N-" + pid[2:]) for n in r["notas"])


def test_rag_informa_evidencia_insuficiente():
    assert not recuperar_antecedentes("P-0388")["evidencia_suficiente"]
    r = recuperar_antecedentes("P-0531")
    assert r["notas_indexadas_del_paciente"] == 0 and not r["evidencia_suficiente"]
