"""Pruebas unitarias de src/prep.py (consistencia, partición y preprocesamiento sin fuga)."""
import numpy as np
import pandas as pd

from src import config, data, prep
from src.models import make_model


def _df(df_sintetico):
    return prep.add_no_enrollment_flags(data.binarize_target(df_sintetico))


def test_reglas_de_consistencia_detectan_errores(df_sintetico):
    """PU-13. Las reglas lógicas detectan registros incoherentes introducidos a propósito."""
    df = df_sintetico.copy()
    ap, en = "Curricular units 1st sem (approved)", "Curricular units 1st sem (enrolled)"
    df.loc[0, ap] = df.loc[0, en] + 3               # aprobadas > inscritas
    df.loc[1, "Curricular units 2nd sem (grade)"] = 25  # nota fuera de 0 a 20
    t = prep.consistency_checks(df).set_index(["semestre", "regla"])["incumplimientos"]
    assert t[("1.er semestre", "Unidades aprobadas mayores que las inscritas")] >= 1
    assert t[("2.º semestre", "Nota promedio fuera de la escala 0 a 20")] >= 1


def test_reglas_de_consistencia_sin_errores(df_sintetico):
    """PU-14. Un conjunto coherente no reporta incumplimientos en las reglas de unidades."""
    t = prep.consistency_checks(df_sintetico)
    assert t.loc[t.regla == "Unidades aprobadas mayores que las inscritas", "incumplimientos"].sum() == 0


def test_indicador_sin_unidades_inscritas(df_sintetico):
    """PU-15. El indicador vale 1 solo cuando el semestre no tiene unidades inscritas."""
    df = prep.add_no_enrollment_flags(df_sintetico)
    for p in (config.SEM1_PREFIX, config.SEM2_PREFIX):
        flag = df[p + config.NO_ENROLL_SUFFIX]
        assert ((flag == 1) == (df[f"{p} (enrolled)"] == 0)).all()


def test_particion_estratificada_y_reproducible(df_sintetico):
    """PU-16. La partición es 80/20, sin solapamiento, conserva la proporción y se repite igual."""
    df = _df(df_sintetico)
    tr, te = prep.split(df)
    tr2, te2 = prep.split(df)
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == len(df)
    assert abs(len(te) / len(df) - config.TEST_SIZE) < 0.01
    y = df[config.BINARY_TARGET]
    assert abs(y.loc[tr].mean() - y.loc[te].mean()) < 0.02
    assert list(tr) == list(tr2) and list(te) == list(te2)


def test_preprocesador_se_ajusta_solo_con_entrenamiento(df_sintetico):
    """PU-17. El escalado usa la media del entrenamiento: la prueba no influye en la transformación."""
    df = _df(df_sintetico)
    tr, te = prep.split(df)
    cols = data.features_for_moment(df, "matricula")
    pre = prep.build_preprocessor(df, cols).fit(df.loc[tr, cols])
    esc = pre.named_transformers_["numericas"]
    num = prep.column_groups(df, cols)["numérica"]
    assert np.allclose(esc.mean_, df.loc[tr, num].mean().values)


def test_categoria_nueva_en_prueba_no_rompe(df_sintetico):
    """PU-18. Una categoría que no apareció en el entrenamiento no produce error al predecir."""
    df = _df(df_sintetico)
    tr, te = prep.split(df)
    cols = data.features_for_moment(df, "matricula")
    pre = prep.build_preprocessor(df, cols).fit(df.loc[tr, cols])
    X = df.loc[te, cols].copy()
    X.iloc[0, X.columns.get_loc("Course")] = 123456
    assert pre.transform(X).shape[0] == len(X)


def test_smote_nc_solo_actua_al_entrenar(df_sintetico):
    """PU-19. SMOTE-NC equilibra las clases dentro del pipeline, pero no crea registros al predecir."""
    df = _df(df_sintetico)
    tr, te = prep.split(df)
    cols = data.features_for_moment(df, "semestre_2")
    pipe = prep.build_pipeline(df, cols, make_model("Regresión logística"), balance="smote")
    pipe.fit(df.loc[tr, cols], df.loc[tr, config.BINARY_TARGET])
    X_res, y_res = pipe.named_steps["smote"].fit_resample(df.loc[tr, cols], df.loc[tr, config.BINARY_TARGET])
    assert pd.Series(y_res).value_counts().nunique() == 1          # proporción 1:1
    assert pipe.predict_proba(df.loc[te, cols]).shape[0] == len(te)  # una predicción por estudiante
