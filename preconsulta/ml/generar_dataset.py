import numpy as np
import pandas as pd

from preconsulta.config import RUTA_DATASET, SEMILLA

N_CONSULTAS = 4812


def _sigmoide(x):
    return 1 / (1 + np.exp(-x))


def generar(n: int = N_CONSULTAS, semilla: int = SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)

    edad = np.clip(rng.normal(48, 19, n), 18, 95).round()
    sexo = rng.choice(["F", "M"], size=n, p=[0.54, 0.46])
    p_epoc = np.clip((edad - 35) / 300, 0.01, 0.20)
    epoc = rng.binomial(1, p_epoc)

    logit = -2.0 + 0.025 * (edad - 48) + 1.0 * epoc
    neumonia = rng.binomial(1, _sigmoide(logit))

    suba_fiebre = np.where(edad >= 65, 0.25, 0.9)
    temp = rng.normal(37.4 + suba_fiebre * neumonia, 0.7, n)
    spo2 = rng.normal(97.0 - 2.6 * neumonia - 2.0 * epoc - 0.02 * (edad - 48), 2.0, n)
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
            "sexo": sexo,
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

    df.loc[rng.random(n) < 0.18, "fc"] = np.nan
    df.loc[rng.random(n) < 0.10, "spo2"] = np.nan
    errores = rng.random(n) < 0.01
    df.loc[errores, "neumonia"] = 1 - df.loc[errores, "neumonia"]
    df.loc[rng.random(n) < 0.12, "temp"] = np.nan
    df.loc[rng.random(n) < 0.25, "fr"] = np.nan
    for sintoma_binario in ["tos_prod", "disnea", "pleur", "epoc"]:
        df.loc[rng.random(n) < 0.05, sintoma_binario] = np.nan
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
