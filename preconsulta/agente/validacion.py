import re
import unicodedata

from preconsulta.config import VARIABLES

NUMERICAS = ["temp", "spo2", "fr", "fc", "edad"]
BINARIAS = ["tos_prod", "disnea", "pleur", "epoc"]
TEXTO = ["motivo", "sintomas_otros", "cronicas", "medicacion", "alergias"]
CAMPOS = NUMERICAS + BINARIAS + TEXTO

ETIQUETAS = {k: v[0] for k, v in VARIABLES.items()} | {
    "motivo": "Motivo de consulta",
    "sintomas_otros": "Otros síntomas",
    "cronicas": "Enfermedades crónicas",
    "medicacion": "Medicación habitual",
    "alergias": "Alergias a medicamentos",
}

RESPUESTAS_DESCONOCIDAS = {"no se", "no sé", "nose", "ni idea", "no lo se", "no lo sé", "no recuerdo", "no puedo"}
SI = {"si", "sí", "s", "yes", "true", "1", "tengo", "tiene"}
NO = {"no", "n", "false", "0", "ninguno", "ninguna", "nada"}
NO_PUDO_MEDIR = r"\b(no se|nose|ni idea|no lo se|no recuerdo|no puedo|no lo puedo|no pude|no tengo|no lo tengo|no hay)\b"
NUMERO = r"\d+(?:[.,]\d+)?"


def _normalizar_texto(valor):
    texto = unicodedata.normalize("NFKD", str(valor).strip().lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def _a_numero(valor):
    if isinstance(valor, (int, float)):
        return float(valor)
    numeros = re.findall(NUMERO, str(valor))
    if len(numeros) != 1:
        return None
    numero = float(numeros[0].replace(",", "."))
    if re.search(r"\by medio\b", _normalizar_texto(valor)):
        numero += 0.5
    return numero


def _sugerir_correccion(campo, numero):
    minimo, maximo = VARIABLES[campo][2], VARIABLES[campo][3]
    if campo == "temp" and minimo <= round((numero - 32) * 5 / 9, 1) <= maximo:
        return round((numero - 32) * 5 / 9, 1)
    for factor in (10, 0.1, 100, 0.01):
        candidato = round(numero * factor, 1)
        if minimo <= candidato <= maximo:
            return candidato
    return None


def resultado(campo, estado, valor=None, mensaje=""):
    return {"campo": campo, "etiqueta": ETIQUETAS.get(campo, campo), "estado": estado, "valor": valor, "mensaje": mensaje}


def validar_dato(campo, valor):
    if campo not in CAMPOS:
        return resultado(campo, "invalido", mensaje=f"Campo desconocido. Campos válidos: {', '.join(CAMPOS)}")
    if valor is None or str(valor).strip() == "":
        return resultado(campo, "faltante", mensaje="No se informó")
    if _normalizar_texto(valor) in {_normalizar_texto(r) for r in RESPUESTAS_DESCONOCIDAS}:
        return resultado(campo, "faltante", mensaje=f"El paciente respondió: «{valor}»")

    if campo in TEXTO:
        return resultado(campo, "ok", str(valor).strip())

    if campo in BINARIAS:
        texto = _normalizar_texto(valor)
        if texto in SI or valor is True:
            return resultado(campo, "ok", 1)
        if texto in NO or valor is False:
            return resultado(campo, "ok", 0)
        return resultado(campo, "invalido", mensaje="Se espera sí o no")

    numero = _a_numero(valor)
    if numero is None:
        if re.search(NO_PUDO_MEDIR, _normalizar_texto(valor)):
            return resultado(campo, "faltante", mensaje=f"El paciente respondió: «{valor}»")
        if len(re.findall(NUMERO, str(valor))) > 1:
            return resultado(campo, "invalido", mensaje="Ingresá un solo valor, no un rango ni varios números")
        return resultado(campo, "invalido", mensaje="Se espera un número")
    minimo, maximo, unidad = VARIABLES[campo][2], VARIABLES[campo][3], VARIABLES[campo][1]
    if minimo <= numero <= maximo:
        return resultado(campo, "ok", numero)
    sugerencia = _sugerir_correccion(campo, numero)
    mensaje = f"{numero:g} {unidad} está fuera del rango posible ({minimo:g} a {maximo:g})."
    if sugerencia is not None:
        mensaje += f" ¿Quiso decir {sugerencia:g} {unidad}?"
        if campo == "temp" and numero > maximo:
            mensaje += " Parece estar en grados Fahrenheit."
    return resultado(campo, "fuera_de_rango", sugerencia, mensaje)


def validar_formulario(datos):
    return {campo: validar_dato(campo, datos.get(campo)) for campo in CAMPOS}
