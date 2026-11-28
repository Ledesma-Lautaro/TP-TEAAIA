import json

from preconsulta.config import DIR_DATOS, K_RAG, UMBRAL_RAG
from preconsulta.rag.recuperar import recuperar_antecedentes


def evaluar(k=K_RAG, umbral=UMBRAL_RAG):
    etiquetas = json.loads((DIR_DATOS / "relevancia_rag.json").read_text(encoding="utf-8"))
    filas = []
    for pid, relevantes in etiquetas["relevantes"].items():
        r = recuperar_antecedentes(pid, etiquetas["consulta"], k=k, umbral=umbral)
        recuperadas = {n["id_nota"] for n in r["notas"]}
        relevantes = set(relevantes)
        aciertos = len(recuperadas & relevantes)
        filas.append(
            {
                "paciente": pid,
                "recuperadas": len(recuperadas),
                "relevantes": len(relevantes),
                "aciertos": aciertos,
                "precision": aciertos / len(recuperadas) if recuperadas else (1.0 if not relevantes else 0.0),
                "recall": aciertos / len(relevantes) if relevantes else (1.0 if not recuperadas else 0.0),
            }
        )
    return filas


def main():
    for k, umbral in [(K_RAG, UMBRAL_RAG), (3, UMBRAL_RAG), (8, UMBRAL_RAG), (K_RAG, 0.35), (K_RAG, 0.60)]:
        filas = evaluar(k, umbral)
        p = sum(f["precision"] for f in filas) / len(filas)
        r = sum(f["recall"] for f in filas) / len(filas)
        print(f"\nk={k} umbral={umbral}: precisión media {p:.2f} | recall medio {r:.2f}")
        for f in filas:
            print(f"  {f['paciente']}  recuperadas {f['recuperadas']}  relevantes {f['relevantes']}  "
                  f"aciertos {f['aciertos']}  P={f['precision']:.2f}  R={f['recall']:.2f}")


if __name__ == "__main__":
    main()
