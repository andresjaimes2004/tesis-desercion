"""Pruebas de reproducción con el conjunto real de UCI.

Se omiten si el conjunto no está disponible. En Google Colab se ejecutan desde el cuaderno
06_pruebas.ipynb, que descarga los datos. Las marcadas como ``lenta`` reentrenan el modelo final.
"""
import numpy as np
import pandas as pd
import pytest

from src import config, data, eda, evaluation as ev, prep

pytestmark = pytest.mark.datos


@pytest.fixture(scope="module")
def df(df_real):
    return prep.add_no_enrollment_flags(data.binarize_target(df_real))


def test_conjunto_descargado(df):
    """PR-01. El conjunto tiene 4.424 registros, sin faltantes, y 1.421 casos de deserción."""
    assert len(df) == 4424
    assert df.isna().sum().sum() == 0
    assert df[config.BINARY_TARGET].sum() == 1421


def test_consistencia_logica(df):
    """PR-02. Ningún registro incumple las reglas lógicas de la Fase 3."""
    assert prep.consistency_checks(df)["incumplimientos"].sum() == 0


def test_particion_se_reproduce(df):
    """PR-03. Con la semilla 42 se obtiene exactamente la partición guardada en reports/particion.csv."""
    tr, te = prep.split(df)
    tr0, te0 = prep.load_split()
    assert sorted(tr) == sorted(tr0) and sorted(te) == sorted(te0)


def test_seleccion_de_variables_sin_fuga(df):
    """PR-04. Las pruebas de asociación con solo el entrenamiento dejan las mismas siete variables."""
    tr, _ = prep.load_split()
    base = df.drop(columns=[c for c in df if c.endswith(config.NO_ENROLL_SUFFIX)])
    t = eda.association_table(base.loc[tr])
    assert sorted(t.loc[~t.significativa, "variable"]) == sorted(prep.non_significant())


@pytest.mark.lenta
def test_modelo_final_se_reproduce(df, modelo_final):
    """PR-05. Al reentrenar el modelo final se obtienen las mismas métricas de prueba de la Tabla 10."""
    tr, te = prep.load_split()
    res, _ = ev.evaluate_moments(df, tr, te, modelo_final["algoritmo"], modelo_final["hiperparametros"])
    guardado = pd.read_csv(config.REPORTS / "evaluacion_momentos.csv", encoding="utf-8-sig")
    for col in ("umbral", "sensibilidad", "precision", "auc_roc", "brier"):
        assert np.allclose(res[col].values, guardado[col].values, atol=1e-6), col
