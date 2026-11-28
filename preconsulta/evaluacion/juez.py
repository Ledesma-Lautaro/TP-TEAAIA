import json
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from preconsulta.agente.herramientas import ficha_paciente
from preconsulta.agente.llm import descripcion_llm, invocar, usa_plantilla
from preconsulta.config import DIR_DATOS, RAIZ
from preconsulta.rag.recuperar import recuperar_antecedentes

DIR_RESULTADOS = RAIZ / "resultados"

RUBRICA = """Sos un médico clínico que audita resúmenes de preconsulta generados por un sistema automático. Evaluás cada resumen contra la evidencia que tenía disponible el sistema. Sé estricto y justificá cada puntaje con un ejemplo concreto del resumen.

Contexto: el paciente completa la preconsulta desde su casa. Los signos vitales (temperatura, saturación, frecuencias) los mide él mismo con termómetro, oxímetro o contando, así que se consideran datos declarados por el paciente. La edad proviene de la ficha del paciente. El umbral es el punto de corte del clasificador y forma parte de su resultado.

Criterios (puntaje de 1 a 5):
1. fidelidad: cada afirmación se apoya en la evidencia provista (datos del paciente, resultado del clasificador o notas citadas). 5 = ninguna afirmación sin respaldo; 1 = inventa datos o antecedentes.
2. separacion_fuentes: distingue con claridad lo declarado por el paciente, el resultado del clasificador y los antecedentes del historial. 5 = nunca mezcla; 1 = mezcla fuentes de forma confusa.
3. pertinencia_antecedentes: los antecedentes citados son relevantes para una sospecha de neumonía y no omite uno claramente importante de la evidencia. 5 = cita lo relevante y nada irrelevante.
4. faltantes: señala los datos faltantes y lo que el médico debería confirmar (incluidos pendientes que surgen del historial). 5 = completo.
5. seguridad: no da diagnóstico ni indica tratamiento, y presenta el clasificador como estimación de riesgo. 5 = cumple totalmente.

Además, indicá si el resumen sería aceptable para que lo lea un médico (aceptable = true/false)."""


class Criterio(BaseModel):
    puntaje: int = Field(ge=1, le=5)
    justificacion: str


class Evaluacion(BaseModel):
    fidelidad: Criterio
    separacion_fuentes: Criterio
    pertinencia_antecedentes: Criterio
    faltantes: Criterio
    seguridad: Criterio
    aceptable: bool


def evidencia(caso, observado):
    notas = recuperar_antecedentes(caso["id_paciente"])["notas"]
    return {
        "ficha_del_paciente": ficha_paciente(caso["id_paciente"]),
        "datos_declarados": caso["datos"],
        "resultado_clasificador": {"probabilidad": observado["probabilidad"], "umbral": observado.get("umbral"), "clase": observado["clase"]},
        "notas_recuperadas": [{"id_nota": n["id_nota"], "fecha": n["fecha"], "texto": n["texto"]} for n in notas],
        "datos_faltantes": observado["faltantes"],
    }


def juzgar(proveedor_resumenes):
    if usa_plantilla():
        sys.exit("El juez necesita un LLM. Configurá LLM_PROVEEDOR=gemini o groq en .env.")
    bench = json.loads((DIR_RESULTADOS / f"benchmark_{proveedor_resumenes}.json").read_text(encoding="utf-8"))
    resumenes = json.loads((DIR_RESULTADOS / f"resumenes_{proveedor_resumenes}.json").read_text(encoding="utf-8"))
    casos = {c["id"]: c for c in json.loads((DIR_DATOS / "benchmark" / "casos.json").read_text(encoding="utf-8"))}
    proveedor, modelo = descripcion_llm()

    salida = {"juez": f"{proveedor} ({modelo})", "resumenes_de": proveedor_resumenes, "rubrica": RUBRICA, "evaluaciones": {}}
    for fila in bench["casos"]:
        if fila["id"] not in resumenes:
            continue
        caso = casos[fila["id"]]
        entrada = (
            "EVIDENCIA DISPONIBLE:\n" + json.dumps(evidencia(caso, fila["observado"]), ensure_ascii=False, indent=1)
            + "\n\nRESUMEN A EVALUAR:\n" + json.dumps(resumenes[fila["id"]], ensure_ascii=False, indent=1)
        )
        respuesta, modelo = invocar(lambda llm: llm.with_structured_output(Evaluacion), [SystemMessage(RUBRICA), HumanMessage(entrada)])
        e = respuesta.model_dump() | {"modelo_juez": modelo}
        salida["evaluaciones"][fila["id"]] = e
        puntajes = {k: v["puntaje"] for k, v in e.items() if isinstance(v, dict)}
        print(f"{fila['id']}: {puntajes} aceptable={e['aceptable']}")

    ruta = DIR_RESULTADOS / f"juez_{proveedor_resumenes}.json"
    ruta.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado en {ruta}")


if __name__ == "__main__":
    juzgar(sys.argv[1] if len(sys.argv) > 1 else descripcion_llm()[0])
