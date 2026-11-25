"""Genera un dataset SINTÉTICO de consultas ambulatorias por tos o fiebre.

¿Por qué sintético? No hay un dataset público, tabular y en español con
síntomas declarados por el paciente y diagnóstico de neumonía confirmado.
Para una prueba de concepto académica lo simulamos, pero de forma razonada:

1. Primero sorteamos quién es la persona (edad, sexo, EPOC).
2. Con eso calculamos su riesgo de tener neumonía: aumenta con la edad y la EPOC,
   como describe la literatura clínica.
3. Sorteamos si TIENE o NO neumonía (la "verdad" que el modelo tiene que aprender).
4. Recién después generamos los signos y síntomas, que dependen de la enfermedad:
   con neumonía la fiebre, la frecuencia respiratoria y cardíaca suben y la
   saturación baja. Las distribuciones de ambos grupos se superponen a propósito,
   porque en la vida real un resfrío fuerte y una neumonía leve se parecen.
5. Agregamos "ruido" realista: datos faltantes (no todos tienen oxímetro o pueden
   contarse el pulso) y algunas etiquetas erróneas (diagnósticos equivocados).

Los predictores elegidos se inspiran en reglas clínicas conocidas para sospecha de
neumonía (por ejemplo las de Diehr y Heckerling: fiebre, taquicardia, taquipnea,
hipoxemia). Los números exactos son inventados y se documentan como limitación.

Uso:  python -m preconsulta.ml.generar_dataset
"""
import numpy as np
import pandas as pd

from preconsulta.config import RUTA_DATASET, SEMILLA

N_CONSULTAS = 4812


def _sigmoide(x):
    return 1 / (1 + np.exp(-x))


def generar(n: int = N_CONSULTAS, semilla: int = SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)

    # --- 1. Quién consulta -------------------------------------------------
    edad = np.clip(rng.normal(48, 19, n), 18, 95).round()
    sexo = rng.choice(["F", "M"], size=n, p=[0.54, 0.46])
    p_epoc = np.clip((edad - 35) / 300, 0.01, 0.20)  # más frecuente en mayores
    epoc = rng.binomial(1, p_epoc)

    # --- 2 y 3. Riesgo de neumonía y "verdad" ------------------------------
    logit = -2.0 + 0.025 * (edad - 48) + 1.0 * epoc
    neumonia = rng.binomial(1, _sigmoide(logit))  # prevalencia cercana al 15 %

    # --- 4. Signos y síntomas, condicionados a la enfermedad --------------
    # Dato clínico real: en personas mayores la neumonía a menudo da POCA fiebre.
    # Esta interacción (el efecto de la fiebre depende de la edad) es algo que un
    # modelo lineal no capta solo y un modelo de árboles sí.
    suba_fiebre = np.where(edad >= 65, 0.25, 0.9)
    temp = rng.normal(37.4 + suba_fiebre * neumonia, 0.7, n)
    # La saturación baja con la neumonía, con la EPOC y un poco con la edad.
    spo2 = rng.normal(97.0 - 2.6 * neumonia - 2.0 * epoc - 0.02 * (edad - 48), 2.0, n)
    # La taquipnea pesa más cuando además hay hipoxemia (otra interacción).
    fr = rng.normal(17 + 3 * neumonia + 0.6 * np.clip(95 - spo2, 0, None), 3.5, n)
    fc = rng.normal(84 + 0.6 * (temp - 37) * 10 + 6 * neumonia, 11, n)

    def sintoma(base, con_neumonia):
        return rng.binomial(1, np.where(neumonia == 1, con_neumonia, base))

    tos_prod = sintoma(0.30, 0.70)
    disnea = np.maximum(sintoma(0.15, 0.60), rng.binomial(1, 0.4 * epoc))
    pleur = sintoma(0.08, 0.40)

    df = pd.DataFrame(
        {
            "id_consulta": [f"C-{i:05d}" for i in range(1, n + 1)],
            "edad": edad.astype(int),
            "sexo": sexo,  # NO es variable del modelo: se usa para analizar fairness
            "temp": np.clip(temp, 35.0, 41.5).round(1),
            "spo2": np.clip(spo2, 78, 100).round(),
            "fr": np.clip(fr, 10, 45).round(),
            "fc": np.clip(fc, 50, 160).round(),
            "tos_prod": tos_prod,
            "disnea": disnea,
            "pleur": pleur,
            "epoc": epoc,
            "neumonia": neumonia,
        }
    )

    # --- 5. Ruido realista -------------------------------------------------
    # Datos faltantes: XGBoost los maneja de forma nativa (aprende hacia qué rama
    # mandar los NaN), así que no hace falta imputarlos.
    df.loc[rng.random(n) < 0.18, "fc"] = np.nan  # no se pudo contar el pulso
    df.loc[rng.random(n) < 0.10, "spo2"] = np.nan  # no tiene oxímetro
    # 1 % de etiquetas invertidas: errores de diagnóstico o de carga.
    errores = rng.random(n) < 0.01
    df.loc[errores, "neumonia"] = 1 - df.loc[errores, "neumonia"]
    return df


def main():
    df = generar()
    RUTA_DATASET.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RUTA_DATASET, index=False)
    print(f"Dataset guardado en {RUTA_DATASET}")
    print(f"Filas: {len(df)} | prevalencia de neumonía: {df.neumonia.mean():.1%}")
    print("Datos faltantes por columna:")
    print(df.isna().mean().loc[lambda s: s > 0].map("{:.1%}".format).to_string())


if __name__ == "__main__":
    main()
