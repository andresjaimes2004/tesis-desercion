"""Pruebas unitarias de src/evaluation.py (umbral, métricas y regla de selección del modelo)."""
import numpy as np
import pandas as pd

from src import evaluation as ev


def _datos(seed=1, n=400):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.35 * y + rng.uniform(0, 0.65, n), 0, 1)
    return y, p


def test_umbral_cumple_la_sensibilidad_objetivo():
    """PU-20. El umbral elegido mantiene una sensibilidad de al menos 0,80."""
    y, p = _datos()
    thr, _, rec = ev.choose_threshold(y, p)
    assert rec >= 0.80
    assert ev.metrics(y, p, thr)["sensibilidad"] >= 0.80


def test_umbral_es_el_mas_alto_posible():
    """PU-21. Subir el umbral un poco más haría caer la sensibilidad por debajo de 0,80."""
    y, p = _datos()
    thr, _, _ = ev.choose_threshold(y, p)
    siguiente = np.min(p[p > thr])
    assert ev.metrics(y, p, siguiente)["sensibilidad"] < 0.80


def test_metricas_con_caso_calculado_a_mano():
    """PU-22. Matriz de confusión, sensibilidad, precisión y Brier coinciden con el cálculo manual."""
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.6, 0.2, 0.7, 0.1, 0.3, 0.4, 0.8])
    m = ev.metrics(y, p, 0.5)
    assert (m["vp"], m["fp"], m["fn"], m["vn"]) == (3, 1, 1, 3)
    assert m["sensibilidad"] == 0.75 and m["precision"] == 0.75
    assert np.isclose(m["brier"], np.mean((p - y) ** 2))


def _tabla(auc_xgb, ee_xgb, auc_lr):
    return pd.DataFrame({"modelo": ["XGBoost", "Regresión logística"],
                         "auc_cv": [auc_xgb, auc_lr], "auc_ee": [ee_xgb, 0.004]})


def test_regla_de_parsimonia_elige_el_mejor():
    """PU-23. Con los valores reales de la Tabla 7 (diferencia 0,0034 > EE 0,0022) gana XGBoost."""
    assert ev.select(_tabla(0.9206, 0.0022, 0.9172)) == "XGBoost"


def test_regla_de_parsimonia_prefiere_el_simple():
    """PU-24. Si la regresión logística queda a menos de un error estándar, se elige por simple."""
    assert ev.select(_tabla(0.9206, 0.0040, 0.9172)) == "Regresión logística"


def test_criterios_de_exito():
    """PU-25. La tabla de criterios marca correctamente lo que cumple y lo que no."""
    ok = ev.success_table({"sensibilidad": 0.845, "precision": 0.779, "brier": 0.090})
    no = ev.success_table({"sensibilidad": 0.79, "precision": 0.65, "brier": 0.25})
    assert ok["cumple"].all() and not no["cumple"].any()


def test_intervalo_bootstrap_contiene_la_estimacion():
    """PU-26. El intervalo de confianza bootstrap contiene la estimación puntual."""
    y, p = _datos(n=300)
    thr, _, _ = ev.choose_threshold(y, p)
    m = ev.metrics(y, p, thr)
    ic = ev.bootstrap_ci(y, p, thr, n=200)
    for k in ("sensibilidad", "precision", "auc_roc"):
        assert ic[k][0] <= m[k] <= ic[k][1]
