"""Pruebas de integración sobre los resultados guardados en reports/ (lo que cita el documento)."""
import json

import pandas as pd
import pytest

from src import config, prep

R = config.REPORTS


def leer(nombre):
    return pd.read_csv(R / nombre, encoding="utf-8-sig")


def test_particion_guardada():
    """PI-01. La partición guardada tiene 3.539 y 885 registros, sin solapamiento."""
    tr, te = prep.load_split()
    assert len(tr) == 3539 and len(te) == 885
    assert not set(tr) & set(te) and len(set(tr) | set(te)) == 4424


def test_particion_conserva_la_prevalencia():
    """PI-02. Entrenamiento y prueba conservan la tasa de deserción de 32,1 %."""
    r = leer("particion_resumen.csv").set_index("conjunto")
    assert (r["pct_desercion"] == 32.1).all()
    assert r.loc["prueba", "desercion"] == 284 and r.loc["total", "desercion"] == 1421


def test_siete_variables_no_significativas():
    """PI-03. Las pruebas de asociación dejan siete variables candidatas a excluir."""
    assert len(prep.non_significant()) == 7


def test_seleccion_por_pliegue_coincide_con_entrenamiento():
    """PI-04. La selección repetida solo con el entrenamiento produce las mismas siete variables."""
    s = json.loads((R / "seleccion_pliegues.json").read_text(encoding="utf-8"))
    entrenamiento = next(v for k, v in s.items() if "entrenamiento" in k.lower())
    assert sorted(entrenamiento) == sorted(prep.non_significant())


def test_noventa_combinaciones_de_modelos_base():
    """PI-05. La Fase 4 evaluó 5 algoritmos × 3 estrategias × 3 momentos × 2 conjuntos = 90."""
    r = leer("modelos_base_resumen.csv")
    assert len(r) == 90
    assert r.groupby(["momento", "conjunto", "modelo", "estrategia"]).ngroups == 90


def test_smote_nunca_mejora_auc_ni_brier():
    """PI-06. SMOTE-NC tuvo menor AUC-ROC y mayor Brier que «sin balanceo» en los 15 casos."""
    r = leer("modelos_base_resumen.csv")
    r = r[r.conjunto == "completo"].set_index(["momento", "modelo", "estrategia"])
    casos = r.index.droplevel(2).unique()
    assert len(casos) == 15
    for m, mod in casos:
        assert r.loc[(m, mod, "SMOTE-NC"), "auc_roc_media"] < r.loc[(m, mod, "sin balanceo"), "auc_roc_media"]
        assert r.loc[(m, mod, "SMOTE-NC"), "brier_media"] > r.loc[(m, mod, "sin balanceo"), "brier_media"]


def test_regla_de_parsimonia_en_conjuntos():
    """PI-07. El conjunto reducido se acepta en 14 de 15 casos; la excepción es XGBoost, 1.er semestre."""
    c = leer("comparacion_conjuntos.csv")
    assert c["reducido_aceptable"].sum() == 14
    exc = c[~c["reducido_aceptable"]]
    assert exc[["momento", "modelo"]].values.tolist() == [["semestre_1", "XGBoost"]]
    recal = (c["diferencia"] >= -c["ee_completo"])
    assert (recal == c["reducido_aceptable"]).all()


def test_seleccion_del_modelo_final():
    """PI-08. XGBoost tiene el mayor AUC en validación y supera a la regresión logística por más de un EE."""
    o = leer("optimizacion.csv").sort_values("auc_cv", ascending=False)
    top = o.iloc[0]
    lr = o[o.modelo == "Regresión logística"].iloc[0]
    assert top["modelo"] == "XGBoost"
    assert top["auc_cv"] - lr["auc_cv"] > top["auc_ee"]


def test_especificacion_coincide_con_la_evaluacion(modelo_final):
    """PI-09. Los umbrales y el número de variables de modelo_final.json son los de la evaluación."""
    e = leer("evaluacion_momentos.csv").set_index("momento")
    for m, info in modelo_final["momentos"].items():
        assert info["umbral"] == pytest.approx(e.loc[m, "umbral"], abs=1e-12)
        assert len(info["variables"]) == e.loc[m, "variables"]


def test_metricas_coinciden_con_la_matriz_de_confusion():
    """PI-10. Sensibilidad y precisión reportadas se reconstruyen desde VP, FP y FN."""
    e = leer("evaluacion_momentos.csv")
    assert ((e.vp + e.fn) == 284).all() and ((e.vp + e.fp + e.fn + e.vn) == 885).all()
    assert e["sensibilidad"].round(10).equals((e.vp / (e.vp + e.fn)).round(10))
    assert e["precision"].round(10).equals((e.vp / (e.vp + e.fp)).round(10))


def test_criterios_de_exito_guardados():
    """PI-11. Al cierre del 2.º semestre se cumplen sensibilidad ≥ 0,80, precisión ≥ 0,70 y Brier < 0,218."""
    c = leer("criterios_exito.csv")
    assert c["cumple"].all()
    s2 = leer("evaluacion_momentos.csv").set_index("momento").loc["semestre_2"]
    assert s2.sensibilidad >= 0.80 and s2.precision >= 0.70 and s2.brier < 0.218


def test_auc_final_supera_a_la_referencia():
    """PI-12. En la prueba, XGBoost supera el AUC-ROC de la regresión logística de referencia."""
    a = leer("auc_prueba_modelos.csv").set_index("modelo")["auc_prueba"]
    assert a["XGBoost"] > a["Regresión logística"]
