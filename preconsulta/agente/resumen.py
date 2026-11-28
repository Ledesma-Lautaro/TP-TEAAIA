import unicodedata

from pydantic import BaseModel, Field


class Antecedente(BaseModel):
    id_nota: str = Field(description="Identificador exacto de la nota citada, por ejemplo N-0217-06")
    fecha: str = Field(description="Fecha de la nota, AAAA-MM-DD")
    resumen: str = Field(description="Qué dice la nota que sea pertinente, en una oración")


class Resumen(BaseModel):
    motivo: str = Field(description="Motivo de consulta en palabras del paciente")
    declarado_por_paciente: list[str] = Field(description="Síntomas, signos y datos que informó el paciente, uno por ítem")
    resultado_clasificador: str = Field(description="Resultado del clasificador: probabilidad exacta, umbral y clase, sin interpretarlo como diagnóstico")
    antecedentes: list[Antecedente] = Field(description="Antecedentes recuperados del historial, solo de las notas provistas")
    sin_antecedentes_relevantes: bool = Field(description="True si no se recuperó ninguna nota relevante")
    informacion_faltante: list[str] = Field(description="Datos que faltan o que el médico debería confirmar")


def resumen_plantilla(declarado: dict, motivo: str, prediccion: dict, antecedentes: dict, faltantes: list[str]) -> Resumen:
    p = prediccion["probabilidad"]
    posicion = "por encima" if p >= prediccion["umbral"] else "por debajo"
    notas = antecedentes["notas"]
    return Resumen(
        motivo=motivo or "No informado",
        declarado_por_paciente=[f"{k}: {v}" for k, v in declarado.items() if k != "Motivo de consulta"],
        resultado_clasificador=(
            f"El clasificador estima una probabilidad de neumonía de {p:.2f}, {posicion} del umbral "
            f"{prediccion['umbral']:.2f} (clase: {prediccion['clase']}). Es una estimación de riesgo, no un diagnóstico."
        ),
        antecedentes=[Antecedente(id_nota=n["id_nota"], fecha=n["fecha"], resumen=n["texto"]) for n in notas],
        sin_antecedentes_relevantes=not notas,
        informacion_faltante=list(faltantes),
    )


PALABRAS_CLAVE = {
    "temp": ["temperatura", "fiebre"],
    "spo2": ["satur", "spo2", "oxigeno"],
    "fr": ["respiratoria"],
    "fc": ["cardiaca", "pulso"],
    "tos_prod": ["tos"],
    "disnea": ["aire", "disnea"],
    "pleur": ["pecho", "pleur", "toracico"],
    "epoc": ["epoc"],
    "motivo": ["motivo"],
    "medicacion": ["medicac"],
    "alergias": ["alergi"],
    "cronicas": ["cronic"],
    "edad": ["edad"],
}


def _norm(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def formatos_probabilidad(p):
    return {f"{p:.2f}", f"{p:.2f}".replace(".", ","), f"{p:.3f}", f"{p:.3f}".replace(".", ","), f"{round(p * 100)} %", f"{round(p * 100)}%"}


def verificar_resumen(resumen: dict, prediccion: dict, antecedentes: dict, faltantes: list[str]) -> list[str]:
    problemas = []

    texto_clasificador = resumen["resultado_clasificador"]
    if not any(f in texto_clasificador for f in formatos_probabilidad(prediccion["probabilidad"])):
        problemas.append(f"El resultado del clasificador no reproduce la probabilidad exacta ({prediccion['probabilidad']}).")

    permitidas = {n["id_nota"] for n in antecedentes["notas"]}
    citadas = [a["id_nota"] for a in resumen["antecedentes"]]
    inventadas = [c for c in citadas if c not in permitidas]
    if inventadas:
        problemas.append(f"Cita notas que no fueron recuperadas para este paciente: {', '.join(inventadas)}.")

    if not antecedentes["evidencia_suficiente"]:
        if citadas or not resumen["sin_antecedentes_relevantes"]:
            problemas.append("No hay antecedentes relevantes recuperados, pero el resumen no lo indica o cita notas.")
    elif not citadas:
        problemas.append("Hay antecedentes relevantes recuperados y el resumen no cita ninguno.")

    texto_faltante = _norm(" ".join(resumen["informacion_faltante"]))
    for campo in faltantes:
        claves = PALABRAS_CLAVE.get(campo, [campo])
        if not any(c in texto_faltante for c in claves):
            problemas.append(f"Falta mencionar el dato faltante «{campo}» en la información faltante.")

    return problemas
