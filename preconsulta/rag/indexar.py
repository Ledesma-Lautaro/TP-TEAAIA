import json
import shutil
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from preconsulta.config import COLECCION_NOTAS, DIR_CHROMA, MODELO_EMBEDDINGS, RUTA_NOTAS


@lru_cache
def embeddings():
    return HuggingFaceEmbeddings(
        model_name=MODELO_EMBEDDINGS,
        encode_kwargs={"normalize_embeddings": True},
    )


def abrir_indice():
    return Chroma(
        collection_name=COLECCION_NOTAS,
        embedding_function=embeddings(),
        persist_directory=str(DIR_CHROMA),
        collection_metadata={"hnsw:space": "cosine"},
    )


def nota_a_documento(nota):
    return Document(
        page_content=f"{nota['tipo']}. {nota['texto']}",
        metadata={
            "id_nota": nota["id_nota"],
            "id_paciente": nota["id_paciente"],
            "fecha": nota["fecha"],
            "tipo": nota["tipo"],
        },
        id=nota["id_nota"],
    )


def cargar_documentos():
    notas = json.loads(RUTA_NOTAS.read_text(encoding="utf-8"))
    return [nota_a_documento(n) for n in notas], len({n["id_paciente"] for n in notas})


def indice_con_notas():
    indice = abrir_indice()
    if not indice.get(limit=1)["ids"]:
        documentos, _ = cargar_documentos()
        indice.add_documents(documentos, ids=[d.id for d in documentos])
    return indice


def construir_indice():
    if DIR_CHROMA.exists():
        shutil.rmtree(DIR_CHROMA)
    documentos, n_pacientes = cargar_documentos()
    indice = abrir_indice()
    indice.add_documents(documentos, ids=[d.id for d in documentos])
    return len(documentos), n_pacientes


def main():
    n_notas, n_pacientes = construir_indice()
    print(f"Índice creado en {DIR_CHROMA}: {n_notas} notas de {n_pacientes} pacientes")


if __name__ == "__main__":
    main()
