import json

from langchain_core.tools import tool

from preconsulta.agente.validacion import BINARIAS, CAMPOS, NUMERICAS, resultado, validar_dato
from preconsulta.config import RUTA_PACIENTES
from preconsulta.ml.predecir import predecir
from preconsulta.rag.recuperar import CONSULTA_BASE, recuperar_antecedentes

CAMPOS_ENTREVISTA = ["motivo", "temp", "spo2", "fr", "fc", "tos_prod", "disnea", "pleur", "epoc", "medicacion", "alergias"]


def ficha_paciente(id_paciente):
    pacientes = json.loads(RUTA_PACIENTES.read_text(encoding="utf-8"))
    return next((p for p in pacientes if p["id_paciente"] == id_paciente), None)


@tool(description="Registra un dato que el paciente informó. Devuelve si es válido, si está fuera de rango (con una sugerencia) o si falta. Campos: " + ", ".join(CAMPOS_ENTREVISTA) + ", sintomas_otros, cronicas.")
def registrar_dato(campo: str, valor: str) -> dict:
    return validar_dato(campo, valor)


@tool(description="Marca un dato como faltante cuando el paciente no lo sabe o no lo puede medir. El médico lo va a ver en el resumen.")
def marcar_faltante(campo: str, motivo: str) -> dict:
    if campo not in CAMPOS:
        return resultado(campo, "invalido", mensaje=f"Campo desconocido. Campos válidos: {', '.join(CAMPOS)}")
    return resultado(campo, "faltante", mensaje=motivo)


@tool(description="Termina la entrevista. Solo se acepta cuando todos los campos obligatorios están registrados o marcados como faltantes.")
def terminar_entrevista() -> str:
    return "ok"


@tool(description="Ejecuta el clasificador de neumonía (XGBoost) con los datos validados del paciente y devuelve la probabilidad, el umbral y la clase.")
def clasificar_neumonia(datos: dict) -> dict:
    entrada = {k: datos.get(k) for k in NUMERICAS + BINARIAS}
    return predecir(entrada)


@tool(description="Busca en el historial clínico del paciente las notas relevantes para una sospecha de neumonía. Solo devuelve notas de ese paciente que superan el umbral de similitud.")
def buscar_antecedentes(id_paciente: str, consulta: str = CONSULTA_BASE) -> dict:
    return recuperar_antecedentes(id_paciente, consulta)


HERRAMIENTAS_ENTREVISTA = [registrar_dato, marcar_faltante, terminar_entrevista]
