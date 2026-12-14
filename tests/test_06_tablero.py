"""Pruebas del libro de Excel que alimenta el tablero de Power BI (powerbi/tablero_desercion.xlsx)."""
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config, prep

XLSX = config.POWERBI / "tablero_desercion.xlsx"
HOJAS = ["Estudiantes", "Predicciones", "Calibracion", "Metricas", "ImportanciaSHAP", "Asociacion", "Control"]


@pytest.fixture(scope="module")
def libro():
    return pd.read_excel(XLSX, sheet_name=None)


def test_siete_hojas(libro):
    """PT-01. El libro tiene las siete hojas que leen las consultas de Power Query."""
    assert list(libro) == HOJAS


def test_un_registro_por_estudiante(libro):
    """PT-02. Estudiantes tiene 4.424 filas con ID único y 1.421 desertores."""
    e = libro["Estudiantes"]
    assert len(e) == 4424 and e["ID"].is_unique and e["Desertó"].sum() == 1421


def test_un_puntaje_por_estudiante_y_momento(libro):
    """PT-03. Predicciones tiene 13.272 filas: cada estudiante en cada uno de los tres momentos."""
    p = libro["Predicciones"]
    assert len(p) == 13272
    assert (p.groupby("Momento")["ID"].nunique() == 4424).all()


def test_origen_respeta_la_particion(libro):
    """PT-04. Los estudiantes de prueba se puntúan con «Prueba» y los de entrenamiento con
    «Validación cruzada»: ningún estudiante recibe el puntaje de un modelo que lo vio."""
    tr, te = prep.load_split()
    p = libro["Predicciones"]
    assert set(p.loc[p.Origen == "Prueba", "ID"]) == set(te)
    assert set(p.loc[p.Origen == "Validación cruzada", "ID"]) == set(tr)


def test_puntaje_en_rango(libro):
    """PT-05. El puntaje de riesgo está entre 0 y 100."""
    s = libro["Predicciones"]["Puntaje de riesgo"]
    assert s.between(0, 100).all()


def test_alerta_coherente_con_umbral(libro):
    """PT-06. La alerta se emite cuando el puntaje alcanza el umbral del momento (tolerancia de
    redondeo de una décima)."""
    p = libro["Predicciones"]
    si, no = p[p.Alerta == "Sí"], p[p.Alerta == "No"]
    assert (si["Puntaje de riesgo"] >= si["Umbral"] - 0.1).all()
    assert (no["Puntaje de riesgo"] <= no["Umbral"] + 0.1).all()


def test_metricas_recalculadas_desde_las_predicciones(libro):
    """PT-07. Con las alertas de la prueba se reconstruyen VP, FP, FN y VN de la hoja Metricas."""
    p = libro["Predicciones"]
    m = libro["Metricas"].set_index("Momento")
    for mom, g in p[p.Origen == "Prueba"].groupby("Momento"):
        a, y = g.Alerta == "Sí", g["Desertó"] == 1
        assert (a & y).sum() == m.loc[mom, "Verdaderos positivos"]
        assert (a & ~y).sum() == m.loc[mom, "Falsos positivos"]
        assert (~a & y).sum() == m.loc[mom, "Falsos negativos"]
        assert (~a & ~y).sum() == m.loc[mom, "Verdaderos negativos"]
        auc = roc_auc_score(g["Desertó"], g["Puntaje de riesgo"])
        assert auc == pytest.approx(m.loc[mom, "AUC-ROC"], abs=0.002)  # el puntaje está redondeado


def test_hoja_de_control(libro):
    """PT-08. Las cifras de control coinciden con las que se recalculan del propio libro."""
    c = libro["Control"].set_index("Indicador")["Valor esperado"]
    e, p = libro["Estudiantes"], libro["Predicciones"]
    assert c["Estudiantes"] == len(e) and c["Desertores"] == e["Desertó"].sum()
    assert c["Tasa de deserción (%)"] == round(100 * e["Desertó"].mean(), 1)
    for mom, g in p[p.Origen == "Prueba"].groupby("Momento"):
        assert c[f"{mom} | alertas en prueba"] == (g.Alerta == "Sí").sum()


def test_calibracion_cubre_la_prueba(libro):
    """PT-09. Los diez rangos de la hoja Calibracion suman los 885 estudiantes de prueba por momento."""
    cal = libro["Calibracion"]
    assert (cal.groupby("Momento")["Estudiantes"].sum() == 885).all()


def test_factores_explicativos(libro):
    """PT-10. Cada alerta trae al menos un factor explicativo con su etiqueta de modificable o no."""
    p = libro["Predicciones"]
    a = p[p.Alerta == "Sí"]
    assert a["Factor 1"].notna().all()
    assert a["Factor 1"].str.contains(r"\((?:no )?modificable\)").all()
