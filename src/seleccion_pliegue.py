"""Tercera revisión (v26): selección de variables sin exposición de la prueba y robustez conjunta.

1. Repite las pruebas de asociación de la Fase 2 solo con el entrenamiento y dentro de cada pliegue.
2. Recalcula la comparación completo/reducido de la Fase 4 con la selección hecha en cada pliegue.
3. Repite la búsqueda de hiperparámetros de la Fase 5 (cierre del 2.º semestre) con esa selección.
4. Robustez conjunta: sin Matrícula al día ni Deudor y sin casos con unidades inscritas y cero evaluaciones.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, ParameterSampler

from . import config, eda, evaluation as ev, models, prep, robustez as rb
from .data import features_for_moment


def non_significant_in(base, idx):
    """Variables sin asociación significativa calculadas solo con los registros idx."""
    a = eda.association_table(base.loc[idx].reset_index(drop=True))
    return set(a.loc[~a.significativa, "variable"])


def fold_selection(base, df, idx_train):
    train = df.loc[idx_train]
    folds = list(ev.cv().split(train, train[config.BINARY_TARGET]))
    fijo = set(prep.non_significant())
    ns_train = non_significant_in(base, idx_train)
    ns_fold = [non_significant_in(base, train.index[i]) for i, _ in folds]
    info = {"no_signif_4424": sorted(fijo), "no_signif_entrenamiento": sorted(ns_train),
            "entrenamiento_igual_4424": ns_train == fijo,
            "pliegues": [{"pliegue": k + 1, "no_signif": sorted(s), "difiere_en": sorted(s ^ fijo)}
                         for k, s in enumerate(ns_fold)]}
    return info, folds, ns_fold


def _cv_auc(df, train, folds, ns_fold, make_pipe, moment, use_decision=False):
    y = train[config.BINARY_TARGET]; aucs = []
    for k, (i, j) in enumerate(folds):
        cols = features_for_moment(df, moment, ns_fold[k])
        pipe = make_pipe(cols)
        pipe.fit(train.iloc[i][cols], y.iloc[i])
        X = train.iloc[j][cols]
        s = pipe.decision_function(X) if use_decision else pipe.predict_proba(X)[:, 1]
        aucs.append(roc_auc_score(y.iloc[j], s))
    return float(np.mean(aucs)), float(np.std(aucs))


def phase4_by_fold(df, idx_train, folds, ns_fold):
    train = df.loc[idx_train]; y = train[config.BINARY_TARGET]
    pw = float((y == 0).sum() / (y == 1).sum())
    res = pd.read_csv(config.REPORTS / "modelos_base_resumen.csv")
    rows = []
    for m in config.MOMENTS:
        for name in models.MODEL_NAMES:
            for st in models.STRATEGIES:
                auc, sd = _cv_auc(df, train, folds, ns_fold,
                                  lambda c: models.make_pipeline(df, c, name, st, pw), m)
                o = res.query("momento == @m and modelo == @name and estrategia == @st and conjunto == 'sin no significativas'")
                rows.append({"momento": m, "modelo": name, "estrategia": st,
                             "auc_reducido_fijo": float(o.auc_roc_media.iloc[0]),
                             "auc_reducido_pliegue": auc, "auc_de_pliegue": sd})
    f4 = pd.DataFrame(rows)
    comp = pd.read_csv(config.REPORTS / "comparacion_conjuntos.csv")
    best = f4.loc[f4.groupby(["momento", "modelo"])["auc_reducido_pliegue"].idxmax()]
    c = comp.merge(best[["momento", "modelo", "auc_reducido_pliegue"]], on=["momento", "modelo"])
    c["diferencia_pliegue"] = c.auc_reducido_pliegue - c.auc_completo
    c["reducido_aceptable_pliegue"] = c.diferencia_pliegue >= -c.ee_completo
    return f4, c


def tune_by_fold(df, idx_train, folds, ns_fold, moment="semestre_2"):
    train = df.loc[idx_train]; y = train[config.BINARY_TARGET]
    pw = float((y == 0).sum() / (y == 1).sum()); rows = []
    for name in ev.CANDIDATES:
        space = ev.search_space(name, pw)
        cands = (list(ParameterGrid(space)) if name == "Regresión logística"
                 else list(ParameterSampler(space, n_iter=ev.N_ITER[name], random_state=config.SEED)))
        best = (-1, 0, None)
        for p in cands:
            def mk(c, p=p):
                pipe = ev.base_pipeline(df, c, name, for_search=True); pipe.set_params(**p); return pipe
            auc, sd = _cv_auc(df, train, folds, ns_fold, mk, moment, use_decision=(name == "SVM"))
            if auc > best[0]: best = (auc, sd, p)
        rows.append({"modelo": name, "auc_cv": best[0], "auc_de": best[1], "auc_ee": best[1] / config.CV_FOLDS ** 0.5,
                     "mejores_parametros": json.dumps({k.replace("modelo__", ""): ev._plain(v) for k, v in best[2].items()},
                                                      ensure_ascii=False)})
    t = pd.DataFrame(rows).sort_values("auc_cv", ascending=False).reset_index(drop=True)
    return t, ev.select(t)


def joint_robustness(df, idx_train, idx_test, name, params):
    """Sin Matrícula al día ni Deudor y sin casos con unidades inscritas y cero evaluaciones, en el mismo corte."""
    T, Te = df.loc[idx_train], df.loc[idx_test]
    ytr, yte = T[config.BINARY_TARGET], Te[config.BINARY_TARGET]; rows = []
    for m in ("semestre_1", "semestre_2"):
        cols = [c for c in ev.columns(df, name, m) if c not in (rb.TUITION, rb.DEBTOR)]
        keep = ~rb.withdrawn_mask(Te, m).to_numpy()
        pipe = ev.final_pipeline(df, cols, name, params)
        thr, _, _ = ev.choose_threshold(ytr, ev.oof_probabilities(pipe, T[cols], ytr))
        pipe.fit(T[cols], ytr); p = pipe.predict_proba(Te[cols])[:, 1]
        r = {"momento": m, "variante": "sin financieras; prueba sin cero evaluaciones", "variables": len(cols),
             "excluidos_prueba": int((~keep).sum()), **ev.metrics(yte[keep], p[keep], thr)}
        ci = ev.bootstrap_ci(yte[keep].to_numpy(), p[keep], thr)
        r.update({f"{k}_ic95": v for k, v in ci.items() if k in ("sensibilidad", "precision", "auc_roc")})
        rows.append(r)
        T2 = T[~rb.withdrawn_mask(T, m)]; y2 = T2[config.BINARY_TARGET]
        pipe2 = ev.final_pipeline(df, cols, name, params)
        thr2, _, _ = ev.choose_threshold(y2, ev.oof_probabilities(pipe2, T2[cols], y2))
        pipe2.fit(T2[cols], y2); p2 = pipe2.predict_proba(Te[cols])[:, 1]
        rows.append({"momento": m, "variante": "sin financieras; reentrenado y evaluado sin cero evaluaciones",
                     "variables": len(cols), "excluidos_prueba": int((~keep).sum()), **ev.metrics(yte[keep], p2[keep], thr2)})
    return pd.DataFrame(rows)
