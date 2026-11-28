import os
from functools import lru_cache

from dotenv import load_dotenv

from preconsulta.config import LLM_MODELO_POR_DEFECTO, LLM_PROVEEDOR_POR_DEFECTO, RAIZ

load_dotenv(RAIZ / ".env")


def descripcion_llm():
    proveedor = os.getenv("LLM_PROVEEDOR", LLM_PROVEEDOR_POR_DEFECTO)
    modelo = os.getenv("LLM_MODELO", LLM_MODELO_POR_DEFECTO[proveedor])
    return proveedor, modelo


@lru_cache
def crear_llm(temperatura: float = 0.0):
    proveedor, modelo = descripcion_llm()
    if proveedor == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=modelo, temperature=temperatura, max_retries=3)
    if proveedor == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=modelo, temperature=temperatura, max_retries=3)
    raise ValueError(f"Proveedor de LLM desconocido: {proveedor}")
