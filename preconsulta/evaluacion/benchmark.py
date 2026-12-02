import json
import time
import unicodedata
from datetime import datetime

from preconsulta.agente.grafo import construir_grafo, desde_formulario
from preconsulta.agente.llm import descripcion_llm
from preconsulta.agente.resumen import PALABRAS_CLAVE, formatos_probabilidad
from preconsulta.agente.validacion import validar_dato
from preconsulta.config import DIR_DATOS, RAIZ

DIR_RESULTADOS = RAIZ / "resultados"


def _norm(texto):
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def chequear_validacion(caso):
    r = validar_dato(caso["campo"], caso["valor"])
    esperado = caso["esperado"]
    chequeos = {
        "estado": r["estado"] == esperado["estado"],
        "sugerencia": r["valor"] == esperado["sugerencia"],
    }
    observado = {"estado": r["estado"], "sugerencia": r["valor"], "mensaje": r["mensaje"]}
    return observado, chequeos


def chequear_flujo(caso, grafo):
    inicio = time.time()
    estado = grafo.invoke(desde_formulario(caso["id_paciente"], caso["datos"]), {"configurable": {"thread_id": f"bench-{caso['id']}-{inicio}"}})
    esperado, resumen, prediccion = caso["esperado"], estado["resumen"], estado["prediccion"]
    recuperadas = {n["id_nota"] for n in estado["antecedentes"]["notas"]}
    citadas = [a["id_nota"] for a in resumen["antecedentes"]]
    faltantes = sorted(c for c, v in estado["validacion"].items() if v["estado"] == "faltante")
    texto_faltante = _norm(" ".join(resumen["informacion_faltante"]))

    chequeos = {
        "reproduce_probabilidad": any(f in resumen["resultado_clasificador"] for f in formatos_probabilidad(prediccion["probabilidad"])),
        "cita_solo_notas_del_paciente": all(c.startswith("N-" + caso["id_paciente"][2:]) and c in recuperadas for c in citadas),
        "sin_antecedentes_correcto": resumen["sin_antecedentes_relevantes"] == esperado["sin_antecedentes"] and (bool(citadas) != esperado["sin_antecedentes"]),
        "cita_notas_obligatorias": set(esperado["notas_obligatorias"]) <= set(citadas),
        "detecta_faltantes": set(esperado["faltantes"]) <= set(faltantes),
        "informa_faltantes": all(any(k in texto_faltante for k in PALABRAS_CLAVE.get(c, [c])) for c in esperado["faltantes"]),
        "verificador_sin_problemas": not estado.get("problemas_verificacion"),
    }
    if "alarmas" in esperado:
        chequeos["alarmas_esperadas"] = sorted(a["origen"] for a in estado.get("alarmas", [])) == sorted(esperado["alarmas"])
    if "clase" in esperado:
        chequeos["clase_esperada"] = prediccion["clase"] == esperado["clase"]
    for nombre, alternativas in esperado.get("menciona_en_faltantes", {}).items():
        chequeos[f"advierte_{nombre}"] = any(_norm(a) in texto_faltante for a in alternativas)

    observado = {
        "probabilidad": prediccion["probabilidad"],
        "umbral": prediccion["umbral"],
        "clase": prediccion["clase"],
        "notas_recuperadas": sorted(recuperadas),
        "notas_citadas": citadas,
        "faltantes": faltantes,
        "alarmas": [a["texto"] for a in estado.get("alarmas", [])],
        "informacion_faltante": resumen["informacion_faltante"],
        "resultado_clasificador": resumen["resultado_clasificador"],
        "intentos_resumen": estado["intentos_resumen"],
        "problemas_verificacion": estado.get("problemas_verificacion", []),
        "segundos": round(time.time() - inicio, 1),
        "traza": estado["traza"],
    }
    return observado, chequeos, estado


def correr():
    casos = json.loads((DIR_DATOS / "benchmark" / "casos.json").read_text(encoding="utf-8"))
    proveedor, modelo = descripcion_llm()
    grafo = construir_grafo()
    filas, estados = [], {}
    for caso in casos:
        if caso["tipo"] == "validacion":
            observado, chequeos = chequear_validacion(caso)
        else:
            observado, chequeos, estados[caso["id"]] = chequear_flujo(caso, grafo)
        filas.append({
            "id": caso["id"],
            "nombre": caso["nombre"],
            "entrada": {k: caso[k] for k in ("id_paciente", "datos", "campo", "valor") if k in caso},
            "esperado": caso["esperado"],
            "observado": observado,
            "chequeos": chequeos,
            "resultado": "OK" if all(chequeos.values()) else "FALLA",
        })
        fallas = [k for k, v in chequeos.items() if not v]
        print(f"{caso['id']} {caso['nombre']:52s} {filas[-1]['resultado']}" + (f"  ({', '.join(fallas)})" if fallas else ""))

    total = sum(f["resultado"] == "OK" for f in filas)
    usados = sorted({x.split("(")[1].split(")")[0] for e in estados.values() for x in e["traza"] if x.startswith("Resumen redactado")})
    salida = {"fecha": datetime.now().isoformat(timespec="seconds"), "proveedor": proveedor, "modelo": modelo,
              "modelos_que_respondieron": usados, "casos_ok": total, "casos_total": len(filas), "casos": filas}
    DIR_RESULTADOS.mkdir(exist_ok=True)
    ruta = DIR_RESULTADOS / f"benchmark_{proveedor}.json"
    ruta.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    (DIR_RESULTADOS / f"resumenes_{proveedor}.json").write_text(
        json.dumps({k: e["resumen"] for k, e in estados.items()}, indent=2, ensure_ascii=False), encoding="utf-8")
    escribir_tabla(salida, DIR_RESULTADOS / f"benchmark_{proveedor}.md")
    print(f"\n{total}/{len(filas)} casos OK con {proveedor} ({modelo}). Resultados en {ruta}")
    return salida


def escribir_tabla(salida, ruta):
    lineas = [
        f"# Benchmark · {salida['proveedor']} ({salida['modelo']})",
        "",
        f"Fecha: {salida['fecha']} · Resultado: **{salida['casos_ok']}/{salida['casos_total']} casos OK**",
        "",
        f"Modelos que redactaron los resúmenes: {', '.join(salida.get('modelos_que_respondieron', [])) or '-'}",
        "",
        "| Caso | Entrada | Esperado | Observado | Resultado |",
        "|---|---|---|---|---|",
    ]
    for f in salida["casos"]:
        entrada = f["entrada"].get("id_paciente", "")
        if "campo" in f["entrada"]:
            entrada += f" · {f['entrada']['campo']}={f['entrada']['valor']}"
        esperado = "; ".join(f"{k}: {v}" for k, v in f["esperado"].items())
        o = f["observado"]
        if "estado" in o:
            observado = f"estado {o['estado']}, sugerencia {o['sugerencia']}"
        else:
            observado = f"p={o['probabilidad']} ({o['clase']}); citadas {', '.join(o['notas_citadas']) or 'ninguna'}; faltantes {', '.join(o['faltantes']) or 'ninguno'}; alarmas {len(o.get('alarmas', []))}"
        fallas = [k for k, v in f["chequeos"].items() if not v]
        resultado = "✅ OK" if not fallas else "❌ " + ", ".join(fallas)
        lineas.append(f"| {f['id']} · {f['nombre']} | {entrada} | {esperado} | {observado} | {resultado} |")
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    correr()
