"""Pruebas unitarias de src/eda.py (pruebas de asociación del objetivo específico 1)."""
import numpy as np
import pandas as pd

from src import config, data, eda


def test_benjamini_hochberg_valores_conocidos():
    """PU-07. El ajuste coincide con el cálculo manual del procedimiento de Benjamini y Hochberg."""
    p = pd.Series([0.01, 0.04, 0.03, 0.20])
    # orden: 0,01 (×4/1) 0,03 (×4/2) 0,04 (×4/3) 0,20 (×4/4) y mínimo acumulado desde el final
    esperado = pd.Series([0.04, 0.05333333, 0.05333333, 0.20])
    assert np.allclose(eda.benjamini_hochberg(p).values, esperado.values)


def test_benjamini_hochberg_no_supera_uno():
    """PU-08. Ningún valor ajustado supera 1 ni queda por debajo del valor original."""
    p = pd.Series(np.linspace(0.3, 0.99, 10))
    adj = eda.benjamini_hochberg(p)
    assert (adj <= 1).all() and (adj >= p).all()


def test_agrupacion_de_categorias_raras():
    """PU-09. Las categorías con menos de 30 registros se agrupan en «Otras»."""
    s = pd.Series([1] * 50 + [2] * 40 + [3] * 5 + [4] * 2)
    g = eda.group_rare(s)
    assert set(g.unique()) == {1, 2, "Otras"}
    assert (g == "Otras").sum() == 7


def test_v_de_cramer_en_rango(df_sintetico):
    """PU-10. La V de Cramér queda entre 0 y 1 y la prueba devuelve un valor p válido."""
    df = data.binarize_target(df_sintetico)
    r = eda.assoc_categorical(df["Course"], df[config.BINARY_TARGET])
    assert 0 <= r["efecto"] <= 1 and 0 <= r["p_valor"] <= 1


def test_mann_whitney_detecta_diferencia(df_sintetico):
    """PU-11. La variable que genera la deserción en los datos sintéticos sale significativa,
    con efecto negativo (menos unidades aprobadas en quienes desertan)."""
    df = data.binarize_target(df_sintetico)
    r = eda.assoc_numeric(df["Curricular units 2nd sem (approved)"], df[config.BINARY_TARGET])
    assert r["p_valor"] < 0.001 and r["r_rango_biserial"] < 0


def test_tabla_de_asociacion_completa(df_sintetico):
    """PU-12. Se evalúan las 36 variables predictoras, cada una con su prueba según su tipo."""
    df = data.binarize_target(df_sintetico)
    t = eda.association_table(df)
    assert len(t) == 36
    assert set(t.loc[t.tipo == "numérica", "prueba"]) == {"U de Mann-Whitney"}
    assert set(t.loc[t.tipo != "numérica", "prueba"]) == {"chi cuadrado"}
