import os
from functools import lru_cache

from dotenv import load_dotenv

from preconsulta.config import LLM_MODELO_POR_DEFECTO, LLM_PROVEEDOR_POR_DEFECTO, RAIZ

load_dotenv(RAIZ / ".env")

MODELOS_RESPALDO = {
    "gemini": ["gemini-flash-latest", "gemini-3-flash-preview", "gemini-flash-lite-latest"],
    "groq": ["llama-3.3-70b-versatile"],
}


class SinLLMError(RuntimeError):
    pass


def descripcion_llm():
    proveedor = os.getenv("LLM_PROVEEDOR") or (LLM_PROVEEDOR_POR_DEFECTO if os.getenv("GOOGLE_API_KEY") else "plantilla")
    modelo = os.getenv("LLM_MODELO") or LLM_MODELO_POR_DEFECTO[proveedor]
    return proveedor, modelo


def usa_plantilla():
    return descripcion_llm()[0] == "plantilla"


def modelos_candidatos():
    proveedor, modelo = descripcion_llm()
    return [modelo] + [m for m in MODELOS_RESPALDO.get(proveedor, []) if m != modelo]


@lru_cache
def crear_llm(modelo: str | None = None, temperatura: float = 0.0):
    proveedor, por_defecto = descripcion_llm()
    modelo = modelo or por_defecto
    if proveedor == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=modelo, temperature=temperatura, max_retries=2)
    if proveedor == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=modelo, temperature=temperatura, max_retries=2)
    if proveedor == "plantilla":
        raise SinLLMError("El modo plantilla no tiene LLM: el chat necesita Gemini o Groq. Usá el formulario o configurá LLM_PROVEEDOR en .env.")
    raise ValueError(f"Proveedor de LLM desconocido: {proveedor}")


def invocar(armar, mensajes):
    errores = []
    for modelo in modelos_candidatos():
        try:
            return armar(crear_llm(modelo)).invoke(mensajes), modelo
        except SinLLMError:
            raise
        except Exception as error:
            errores.append(f"{modelo}: {str(error)[:160]}")
    raise RuntimeError("Ningún modelo respondió. " + " | ".join(errores))
