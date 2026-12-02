import json
import sys

from preconsulta.config import K_RAG, UMBRAL_RAG
from preconsulta.rag.indexar import indice_con_notas

CONSULTA_BASE = "neumonía, infección respiratoria, tos, fiebre, radiografía de tórax, vacuna antineumocócica"


def recuperar_antecedentes(id_paciente: str, consulta: str = CONSULTA_BASE, k: int = K_RAG, umbral: float = UMBRAL_RAG) -> dict:
    indice = indice_con_notas()
    total = len(indice.get(where={"id_paciente": id_paciente})["ids"])
    resultados = indice.similarity_search_with_score(consulta, k=k, filter={"id_paciente": id_paciente})

    notas, descartadas = [], []
    for doc, distancia in resultados:
        if doc.metadata["id_paciente"] != id_paciente:
            raise RuntimeError(f"El índice devolvió una nota de otro paciente: {doc.metadata['id_nota']}")
        item = {
            "id_nota": doc.metadata["id_nota"],
            "fecha": doc.metadata["fecha"],
            "tipo": doc.metadata["tipo"],
            "texto": doc.page_content,
            "similitud": round(1 - distancia, 3),
        }
        (notas if item["similitud"] >= umbral else descartadas).append(item)

    notas.sort(key=lambda n: n["fecha"], reverse=True)
    return {
        "id_paciente": id_paciente,
        "consulta": consulta,
        "umbral": umbral,
        "notas_indexadas_del_paciente": total,
        "notas": notas,
        "descartadas_por_umbral": [(n["id_nota"], n["similitud"]) for n in descartadas],
        "evidencia_suficiente": bool(notas),
    }


def main():
    pacientes = sys.argv[1:] or ["P-0217", "P-0388", "P-0531"]
    for pid in pacientes:
        r = recuperar_antecedentes(pid)
        print(f"\n{pid}: {r['notas_indexadas_del_paciente']} notas indexadas, {len(r['notas'])} relevantes")
        for n in r["notas"]:
            print(f"  [{n['id_nota']} · {n['fecha']} · {n['similitud']}] {n['texto'][:90]}…")
        if r["descartadas_por_umbral"]:
            print(f"  Debajo del umbral {r['umbral']}: {r['descartadas_por_umbral']}")
        if not r["evidencia_suficiente"]:
            print("  Sin antecedentes relevantes")


if __name__ == "__main__":
    main()
