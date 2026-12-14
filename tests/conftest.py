"""Datos y utilidades compartidas por las pruebas.

Las pruebas unitarias usan un conjunto sintético con las mismas columnas del conjunto de UCI,
de modo que se ejecutan en segundos y sin descargar nada. Las pruebas de reproducción
(marcadas con ``datos``) necesitan el conjunto real; si no está en data/raw y no hay conexión
con UCI, se omiten y pytest lo informa como «skipped».
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import config as cfg

DICCIONARIO = cfg.REPORTS / "diccionario_variables.csv"


def _sintetico(n=600, seed=0):
    """Conjunto sintético con los nombres, tipos y rangos del diccionario de datos (Anexo B)."""
    rng = np.random.default_rng(seed)
    dic = pd.read_csv(DICCIONARIO)
    data = {}
    for _, r in dic.iterrows():
        lo, hi = r["minimo"], r["maximo"]
        if r["tipo"] == "binaria":
            data[r["variable"]] = rng.integers(0, 2, n)
        elif r["tipo"] == "categórica":
            # pocas categorías frecuentes y una rara, para probar la agrupación en «Otras»
            vals = np.array([lo, hi, (lo + hi) // 2])
            col = rng.choice(vals, n, p=[0.5, 0.45, 0.05])
            data[r["variable"]] = col.astype(int)
        elif "grade)" in r["variable"] and "sem" in r["variable"]:
            data[r["variable"]] = rng.uniform(0, 18, n).round(2)
        else:
            data[r["variable"]] = rng.integers(int(lo), int(hi) + 1, n)
    df = pd.DataFrame(data)
    # coherencia mínima entre unidades: aprobadas <= inscritas y nota 0 si no aprobó
    for p in (cfg.SEM1_PREFIX, cfg.SEM2_PREFIX):
        enr, app, grd = (f"{p} ({u})" for u in ("enrolled", "approved", "grade"))
        df[app] = np.minimum(df[app], df[enr])
        df.loc[df[app] == 0, grd] = 0.0
        df.loc[(df[app] > 0) & (df[grd] == 0), grd] = 10.0
    # el objetivo depende de las unidades aprobadas, para que los modelos tengan señal
    riesgo = 1 / (1 + np.exp(0.6 * (df[f"{cfg.SEM2_PREFIX} (approved)"] - 4)))
    u = rng.uniform(size=n)
    df[cfg.TARGET_COL] = np.where(u < riesgo, "Dropout", np.where(u < 0.8, "Graduate", "Enrolled"))
    return df


@pytest.fixture(scope="session")
def df_sintetico():
    return _sintetico()


@pytest.fixture(scope="session")
def df_real():
    """Conjunto real de UCI (4.424 registros). Se omite la prueba si no se puede obtener."""
    from src import data
    try:
        return data.load_raw()
    except Exception as exc:  # sin conexión con UCI ni copia local
        pytest.skip(f"Conjunto de UCI no disponible: {exc}")


@pytest.fixture(scope="session")
def modelo_final():
    return json.loads((cfg.REPORTS / "modelo_final.json").read_text(encoding="utf-8"))
