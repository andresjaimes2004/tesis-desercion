"""Pruebas unitarias de src/data.py y src/config.py (carga, variable objetivo y momentos)."""
import pytest

from src import config, data


def test_binarizacion_objetivo(df_sintetico):
    """PU-01. Dropout pasa a 1; Enrolled y Graduate pasan a 0."""
    df = data.binarize_target(df_sintetico)
    esperado = (df_sintetico[config.TARGET_COL] == "Dropout").astype(int)
    assert (df[config.BINARY_TARGET] == esperado).all()
    assert set(df.loc[df[config.TARGET_COL] != "Dropout", config.BINARY_TARGET]) == {0}


def test_binarizacion_no_modifica_original(df_sintetico):
    """PU-02. La función devuelve una copia y no altera el DataFrame de entrada."""
    antes = df_sintetico.columns.tolist()
    data.binarize_target(df_sintetico)
    assert df_sintetico.columns.tolist() == antes


def test_variables_por_momento(df_sintetico):
    """PU-03. Cada momento solo recibe la información disponible hasta ese punto."""
    df = data.binarize_target(df_sintetico)
    mat = data.features_for_moment(df, "matricula")
    s1 = data.features_for_moment(df, "semestre_1")
    s2 = data.features_for_moment(df, "semestre_2")
    assert not any(c.startswith((config.SEM1_PREFIX, config.SEM2_PREFIX)) for c in mat)
    assert not any(c.startswith(config.SEM2_PREFIX) for c in s1)
    assert len(mat) == 24 and len(s1) == 30 and len(s2) == 36
    assert set(mat) < set(s1) < set(s2)
    for cols in (mat, s1, s2):
        assert config.TARGET_COL not in cols and config.BINARY_TARGET not in cols


def test_exclusion_de_variables(df_sintetico):
    """PU-04. El parámetro exclude retira las variables indicadas (conjunto reducido)."""
    df = data.binarize_target(df_sintetico)
    cols = data.features_for_moment(df, "semestre_2", exclude=("GDP", "Inflation rate"))
    assert "GDP" not in cols and "Inflation rate" not in cols
    assert len(cols) == 34


def test_momento_invalido(df_sintetico):
    """PU-05. Un momento que no existe produce un error explícito."""
    with pytest.raises(ValueError):
        data.features_for_moment(df_sintetico, "semestre_3")


@pytest.mark.parametrize("col, esperado", [
    ("Tuition fees up to date", "Matrícula al día"),
    ("Curricular units 2nd sem (approved)", "Unidades aprobadas, 2.º sem."),
    ("Curricular units 1st sem (sin inscripcion)", "Sin unidades inscritas, 1.er sem."),
    ("Age at enrollment", "Edad al ingresar"),
])
def test_etiquetas_en_espanol(col, esperado):
    """PU-06. Las etiquetas que llegan a las figuras y al tablero están en español."""
    assert config.etiqueta(col) == esperado
