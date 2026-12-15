"""Figuras del capítulo «Proceso de modelado y toma de decisiones» (correcciones del segundo jurado).

Todas las cifras salen de los archivos ya guardados en reports/ y del libro de Excel del tablero;
este módulo no reentrena ningún modelo. Uso:

    from src import figuras_decisiones as fd
    fd.todas()

Convención de color, igual en todas las figuras: azul para la opción elegida, gris para las
alternativas descartadas y rojo solo para la clase de deserción.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from . import config

AZUL = "#4C72B0"      # opción elegida
ROJO = "#C44E52"      # deserción
GRIS = "#8C8C8C"      # alternativa descartada o contexto
GRIS_CLARO = "#E6E6E6"
TINTA = "#262626"
R = config.REPORTS
MOMENTOS = {"matricula": "Matrícula", "semestre_1": "Cierre 1.er sem.", "semestre_2": "Cierre 2.º sem."}
MODELOS = ["Regresión logística", "Árbol de decisión", "Random Forest", "XGBoost", "SVM"]

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.edgecolor": "#555555", "axes.labelcolor": TINTA,
                     "xtick.color": "#444444", "ytick.color": "#444444"})


def _leer(nombre):
    return pd.read_csv(R / nombre, encoding="utf-8-sig")


def _coma(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def _miles(x):
    return f"{int(x):,}".replace(",", ".")


def _limpiar(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _guardar(fig, nombre):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES / f"{nombre}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _caja(ax, x, y, w, h, texto, color=AZUL, relleno=None, tam=9, negrita=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=relleno or "white", ec=color, lw=1.6))
    ax.text(x, y, texto, ha="center", va="center", fontsize=tam, color=TINTA,
            fontweight="bold" if negrita else "normal", linespacing=1.25)


def _flecha(ax, x0, y0, x1, y1, color="#555555"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 color=color, lw=1.3, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- 1. mapa del proceso
def mapa_proceso():
    """Las fases del trabajo en orden y, sobre cada una, la decisión que se tomó (D1 a D8)."""
    fases = [("Datos\n4.424\nestudiantes", "D1  Variable objetivo\nbinaria"),
             ("Momentos de\npredicción", "D2  Tres momentos\nde corte"),
             ("Partición y\nvalidación", "D3  80/20 y\nvalidación cruzada"),
             ("Modelos\nbase", "D4  Desbalance\nD5  Algoritmos\nD6  Variables"),
             ("Optimización", "D7  Modelo final\n(XGBoost)"),
             ("Umbral y\npuntaje", "D8  Umbral por\nmomento y\npuntaje 0–100"),
             ("Tablero\nPower BI", "Uso por las\nunidades de\nacompañamiento")]
    fig, ax = plt.subplots(figsize=(12.5, 3.9))
    ax.set_xlim(-0.35, 14)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    xs = np.linspace(1, 13, len(fases))
    for i, (x, (fase, dec)) in enumerate(zip(xs, fases)):
        ultimo = i == len(fases) - 1
        _caja(ax, x, 1.0, 1.7, 1.05, fase, color=GRIS if ultimo else AZUL,
              relleno=GRIS_CLARO if ultimo else "#EAF0F8", negrita=True, tam=8.6)
        _caja(ax, x, 3.05, 1.8, 1.25, dec, color=GRIS if ultimo else AZUL, tam=7.8)
        _flecha(ax, x, 2.42, x, 1.55, color=GRIS)
        if not ultimo:
            _flecha(ax, x + 0.83, 1.0, xs[i + 1] - 0.83, 1.0)
    ax.text(-0.2, 3.05, "Decisión", rotation=90, va="center", ha="center", fontsize=9, color="#555555")
    ax.text(-0.2, 1.0, "Fase", rotation=90, va="center", ha="center", fontsize=9, color="#555555")
    return _guardar(fig, "fig_d01_mapa_decisiones")


# ---------------------------------------------------------------- 2. D1 variable objetivo
def variable_objetivo():
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    total = 4424
    partes = [("Desertó (Dropout)", 1421, ROJO), ("Graduado (Graduate)", 2209, GRIS),
              ("Matriculado (Enrolled)", 794, "#B5B5B5")]
    izq = 0
    for nombre, n, c in partes:
        ax.barh(1, n, left=izq, color=c, height=0.5, edgecolor="white", linewidth=2)
        ax.text(izq + n / 2, 1, f"{nombre}\n{_miles(n)}", ha="center", va="center", fontsize=8.5,
                color="white" if c != "#B5B5B5" else TINTA)
        izq += n
    ax.barh(0, 1421, color=ROJO, height=0.5, edgecolor="white", linewidth=2)
    ax.barh(0, 3003, left=1421, color=AZUL, height=0.5, edgecolor="white", linewidth=2)
    ax.text(1421 / 2, 0, "1 = Deserción\n1.421 (32,1 %)", ha="center", va="center", color="white", fontsize=9)
    ax.text(1421 + 3003 / 2, 0, "0 = Sin deserción registrada al corte\n3.003 (67,9 %)", ha="center",
            va="center", color="white", fontsize=9)
    ax.set_yticks([1, 0], ["Conjunto original\n(tres clases)", "Variable objetivo\n(dos clases)"])
    ax.set_xticks([])
    ax.set_xlim(0, total)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(left=False)
    return _guardar(fig, "fig_d02_variable_objetivo")


# ---------------------------------------------------------------- 3. D2 momentos
def momentos():
    e = _leer("evaluacion_momentos.csv").set_index("momento")
    disponibles = {"matricula": 24, "semestre_1": 31, "semestre_2": 38}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-1.75, 1.5)
    ax.axis("off")
    ax.plot([-0.4, 2.45], [0.45, 0.45], color=GRIS, lw=2)
    _flecha(ax, 2.35, 0.45, 2.55, 0.45, color=GRIS)
    ax.text(2.55, 0.68, "Tiempo", ha="right", fontsize=8.5, color="#555555")
    textos = {"matricula": "Solo datos de ingreso", "semestre_1": "+ resultados del 1.er semestre",
              "semestre_2": "+ resultados del 2.º semestre"}
    for i, m in enumerate(MOMENTOS):
        r = e.loc[m]
        ax.scatter(i, 0.45, s=230, color=AZUL, zorder=3)
        ax.text(i, 1.05, MOMENTOS[m].replace(" sem.", " semestre"), ha="center", fontsize=10.5,
                fontweight="bold", color=TINTA)
        ax.text(i, 0.78, textos[m], ha="center", fontsize=8.5, color="#444444")
        cuerpo = (f"Variables disponibles: {disponibles[m]}\nVariables del modelo: {int(r.variables)}\n"
                  f"AUC-ROC: {_coma(r.auc_roc)}\nSensibilidad: {_coma(r.sensibilidad)}\n"
                  f"Precisión: {_coma(r.precision)}")
        cumple = r.sensibilidad >= 0.80 and r.precision >= 0.70
        _caja(ax, i, -0.6, 0.86, 1.45, cuerpo, color=AZUL if cumple else GRIS,
              relleno="#EAF0F8" if cumple else "white", tam=8.6)
    ax.text(1, -1.68, "Recuadro azul: cumple a la vez sensibilidad ≥ 0,80 y precisión ≥ 0,70 en la prueba",
            ha="center", fontsize=8, color="#555555")
    return _guardar(fig, "fig_d03_momentos")


# ---------------------------------------------------------------- 4. D3 partición y validación
def particion():
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.2, 2.35), 7.6, 0.75, boxstyle="round,pad=0.01", fc="#EAF0F8", ec=AZUL, lw=1.5))
    ax.text(4.0, 2.72, "Entrenamiento: 3.539 estudiantes (80 %)", ha="center", va="center", fontsize=10,
            fontweight="bold")
    ax.add_patch(FancyBboxPatch((7.95, 2.35), 1.85, 0.75, boxstyle="round,pad=0.01", fc=GRIS_CLARO, ec=GRIS, lw=1.5))
    ax.text(8.875, 2.72, "Prueba: 885 (20 %)\nreservada", ha="center", va="center", fontsize=9)
    ancho = 7.6 / 5
    for k in range(5):
        y = 1.75 - k * 0.32
        for j in range(5):
            x = 0.2 + j * ancho
            val = j == k
            ax.add_patch(plt.Rectangle((x + 0.02, y), ancho - 0.04, 0.24, fc=ROJO if val else AZUL,
                                       alpha=0.9 if val else 0.35, ec="white"))
        ax.text(0.1, y + 0.12, f"Pliegue {k + 1}", ha="right", va="center", fontsize=8)
    ax.text(4.0, 0.05, "En cada vuelta se entrena con cuatro partes (azul) y se evalúa en la quinta (rojo)",
            ha="center", fontsize=8.5, color="#444444")
    ax.text(8.875, 1.25, "Se usa una sola vez,\nal final, para medir\nel modelo elegido", ha="center",
            va="center", fontsize=8.5, color="#444444")
    _flecha(ax, 8.875, 2.3, 8.875, 1.75, color=GRIS)
    ax.text(0.2, 3.35, "Partición estratificada con semilla 42: las dos partes conservan el 32,1 % de deserción",
            fontsize=8.5, color="#444444")
    return _guardar(fig, "fig_d04_particion_validacion")


# ---------------------------------------------------------------- 5. D4 desbalance
def desbalance():
    r = _leer("modelos_base_resumen.csv")
    r = r[(r.conjunto == "completo")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    estrategias = [("sin balanceo", GRIS, "o", "Sin balanceo"), ("ponderación", AZUL, "s", "Ponderación"),
                   ("SMOTE-NC", ROJO, "^", "SMOTE-NC")]
    casos = [(m, mod) for m in MOMENTOS for mod in MODELOS]
    y = np.arange(len(casos))[::-1]
    for ax, met, titulo in ((axes[0], "auc_roc_media", "AUC-ROC (mayor es mejor)"),
                            (axes[1], "brier_media", "Brier (menor es mejor)")):
        for est, c, mk, nombre in estrategias:
            v = [r[(r.momento == m) & (r.modelo == mod) & (r.estrategia == est)][met].iloc[0] for m, mod in casos]
            ax.scatter(v, y, color=c, marker=mk, s=34, label=nombre, zorder=3)
        ax.set_title(titulo)
        ax.grid(axis="x", color="#EEEEEE")
        _limpiar(ax)
    axes[0].set_yticks(y, [f"{MOMENTOS[m]} · {mod}" for m, mod in casos], fontsize=7.5)
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    return _guardar(fig, "fig_d05_desbalance")


# ---------------------------------------------------------------- 6. D5 algoritmos
def algoritmos():
    r = _leer("modelos_base_resumen.csv")
    r = r[(r.momento == "semestre_2") & (r.conjunto == "completo")]
    mejor = r.loc[r.groupby("modelo")["auc_roc_media"].idxmax()].set_index("modelo").reindex(MODELOS)
    orden = mejor.sort_values("auc_roc_media").index
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, mod in enumerate(orden):
        v, de = mejor.loc[mod, "auc_roc_media"], mejor.loc[mod, "auc_roc_de"]
        c = GRIS if mod == "Árbol de decisión" else AZUL
        ax.barh(i, v, color=c, height=0.55)
        ax.errorbar(v, i, xerr=de, color=TINTA, capsize=3, lw=1)
        ax.text(v + de + 0.006, i, _coma(v), va="center", fontsize=9)
    ax.set_yticks(range(len(orden)), orden)
    ax.set_xlim(0.70, 0.96)
    ax.set_xlabel("AUC-ROC en validación cruzada, cierre del 2.º semestre")
    ax.legend(handles=[Patch(color=AZUL, label="Pasa a la optimización"),
                       Patch(color=GRIS, label="Se descarta")], loc="lower right", frameon=False, fontsize=8.5)
    _limpiar(ax)
    return _guardar(fig, "fig_d06_algoritmos_base")


# ---------------------------------------------------------------- 7. D6 conjunto de variables
def conjunto_variables():
    c = _leer("comparacion_conjuntos.csv")
    c = c.assign(orden=c.momento.map({m: i for i, m in enumerate(MOMENTOS)})).sort_values(["orden", "modelo"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(c))[::-1]
    for yi, (_, r) in zip(y, c.iterrows()):
        ax.plot([-r.ee_completo, 0], [yi, yi], color=GRIS_CLARO, lw=7, solid_capstyle="butt", zorder=1)
        ok = bool(r.reducido_aceptable)
        ax.scatter(r.diferencia, yi, color=AZUL if ok else ROJO, s=40, zorder=3,
                   marker="o" if ok else "X")
        if not ok:
            ax.text(r.diferencia - 0.0002, yi, "Pierde más de un EE", ha="right", va="center",
                    fontsize=8, color=ROJO)
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(y, [f"{MOMENTOS[r.momento]} · {r.modelo}" for _, r in c.iterrows()], fontsize=7.5)
    ax.set_xlabel("AUC-ROC del conjunto reducido menos el del completo")
    ax.legend(handles=[Patch(color=GRIS_CLARO, label="Margen de un error estándar"),
                       plt.Line2D([], [], marker="o", color=AZUL, lw=0, label="Se usa el conjunto reducido"),
                       plt.Line2D([], [], marker="X", color=ROJO, lw=0, label="Se usa el conjunto completo")],
              loc="upper right", frameon=False, fontsize=8)
    _limpiar(ax)
    return _guardar(fig, "fig_d07_conjunto_variables")


# ---------------------------------------------------------------- 8. D7 selección del modelo final
def seleccion_final():
    o = _leer("optimizacion.csv").sort_values("auc_cv")
    a = _leer("auc_prueba_modelos.csv").set_index("modelo")["auc_prueba"]
    top = o.iloc[-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    ax = axes[0]
    ax.axvspan(top.auc_cv - top.auc_ee, top.auc_cv, color=GRIS_CLARO, zorder=0)
    for i, (_, r) in enumerate(o.iterrows()):
        c = AZUL if r.modelo == "XGBoost" else GRIS
        ax.errorbar(r.auc_cv, i, xerr=r.auc_ee, fmt="o", color=c, capsize=3, ms=7)
        ax.text(r.auc_cv, i + 0.22, _coma(r.auc_cv, 4), ha="center", fontsize=8)
    ax.set_yticks(range(len(o)), o.modelo)
    ax.set_title("1) Validación cruzada: decide")
    ax.set_xlabel("AUC-ROC (media ± error estándar)")
    ax.text(top.auc_cv - top.auc_ee / 2, -0.75, "margen de\nun EE", ha="center", fontsize=7.5, color="#555555")
    ax.set_ylim(-0.95, len(o) - 0.4)
    _limpiar(ax)
    ax = axes[1]
    for i, (_, r) in enumerate(o.iterrows()):
        c = AZUL if r.modelo == "XGBoost" else GRIS
        ax.scatter(a[r.modelo], i, color=c, s=45, marker="D")
        ax.text(a[r.modelo], i + 0.22, _coma(a[r.modelo]), ha="center", fontsize=8)
    ax.set_title("2) Prueba: confirma")
    ax.set_xlabel("AUC-ROC en el conjunto de prueba")
    _limpiar(ax)
    fig.tight_layout()
    return _guardar(fig, "fig_d08_seleccion_modelo")


# ---------------------------------------------------------------- 9. D8 umbral
def umbral(xlsx=None):
    p = pd.read_excel(xlsx or config.POWERBI / "tablero_desercion.xlsx", sheet_name="Predicciones")
    g = p[(p.Origen == "Validación cruzada") & (p.Momento == "Cierre 2.º semestre")]
    y, s = g["Desertó"].to_numpy(), g["Puntaje de riesgo"].to_numpy() / 100
    thr = np.linspace(0.05, 0.95, 181)
    sens = [((s >= t) & (y == 1)).sum() / (y == 1).sum() for t in thr]
    prec = [((s >= t) & (y == 1)).sum() / max((s >= t).sum(), 1) for t in thr]
    spec = json.loads((R / "modelo_final.json").read_text(encoding="utf-8"))
    elegido = spec["momentos"]["semestre_2"]["umbral"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(thr, sens, color=ROJO, lw=2, label="Sensibilidad")
    ax.plot(thr, prec, color=AZUL, lw=2, label="Precisión")
    ax.axhline(0.80, color=ROJO, lw=0.8, ls=":")
    ax.text(0.06, 0.81, "sensibilidad mínima 0,80", fontsize=8, color=ROJO, va="bottom")
    ax.axvline(elegido, color=TINTA, lw=1.2)
    ax.axvline(0.5, color=GRIS, lw=1, ls="--")
    ax.text(elegido - 0.01, 0.33, f"Umbral elegido\n{_coma(elegido, 2)}", ha="right", fontsize=8.5)
    ax.text(0.51, 0.33, "Umbral\nconvencional 0,5", ha="left", fontsize=8.5, color="#555555")
    ax.set_xlabel("Umbral de decisión")
    ax.set_ylabel("Valor de la métrica")
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="center right", frameon=False)
    _limpiar(ax)
    return _guardar(fig, "fig_d09_umbral")


# ---------------------------------------------------------------- 10. puntaje y calibración
def puntaje(xlsx=None):
    c = pd.read_excel(xlsx or config.POWERBI / "tablero_desercion.xlsx", sheet_name="Calibracion")
    c = c[c.Momento == "Cierre 2.º semestre"].sort_values("Orden rango")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(c))
    ax.bar(x - 0.2, c["Puntaje promedio"], width=0.38, color=GRIS, label="Puntaje promedio del rango")
    ax.bar(x + 0.2, c["Deserción observada (%)"], width=0.38, color=AZUL, label="Deserción observada (%)")
    for xi, n in zip(x, c["Estudiantes"]):
        ax.text(xi, -9, f"n = {n}", ha="center", fontsize=7, color="#555555")
    ax.set_xticks(x, c["Rango de puntaje"], fontsize=8)
    ax.set_ylim(-12, 105)
    ax.set_ylabel("Puntos / porcentaje")
    ax.set_xlabel("Rango de puntaje de riesgo (conjunto de prueba, cierre del 2.º semestre)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    _limpiar(ax)
    return _guardar(fig, "fig_d10_puntaje_calibracion")


# ---------------------------------------------------------------- 11. herramientas y flujo
def herramientas():
    """Flujo de trabajo entre las herramientas de desarrollo, de los datos al tablero."""
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 3.7)
    ax.axis("off")
    pasos = [(1.1, "UCI Machine\nLearning Repository", "Conjunto de datos\n(CC BY 4.0)"),
             (3.6, "Google Colab\nPython 3.13", "Cuadernos 00 a 05\npandas · scikit-learn\nXGBoost · SHAP"),
             (6.2, "GitHub", "Código, resultados,\npruebas y versión fija"),
             (8.7, "Libro de Excel", "tablero_desercion.xlsx\n7 hojas"),
             (11.2, "Power BI Desktop", "Tablero de 4 páginas\n(.pbix y PDF)")]
    for i, (x, titulo, det) in enumerate(pasos):
        _caja(ax, x, 2.35, 2.0, 0.85, titulo, relleno="#EAF0F8", negrita=True, tam=9)
        ax.text(x, 1.4, det, ha="center", va="center", fontsize=8.3, color="#444444", linespacing=1.3)
        if i < len(pasos) - 1:
            _flecha(ax, x + 1.02, 2.35, pasos[i + 1][0] - 1.02, 2.35)
    ax.text(6.2, 3.45, "Las flechas indican el sentido en que viaja la información", ha="center",
            fontsize=8.3, color="#555555")
    ax.annotate("", xy=(3.6, 0.55), xytext=(6.2, 0.55),
                arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=1.2, connectionstyle="arc3,rad=0"))
    ax.text(4.9, 0.3, "Colab clona el repositorio en cada ejecución", ha="center", fontsize=8, color="#555555")
    ax.text(10.0, 0.3, "Zotero gestionó las citas y referencias del documento (APA 7)", ha="center", fontsize=8,
            color="#555555")
    return _guardar(fig, "fig_d11_herramientas")


# ---------------------------------------------------------------- 12. pruebas
def pruebas():
    t = _leer("pruebas_resultados.csv")
    orden = ["Unitaria", "Integración (resultados)", "Tablero (libro de Excel)", "Reproducción con datos reales"]
    casos = t.groupby("nivel")["codigo"].nunique().reindex(orden)
    aprob = t[t.resultado == "Aprobada"].groupby("nivel")["codigo"].nunique().reindex(orden).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    y = np.arange(len(orden))[::-1]
    ax.barh(y, casos, color=GRIS_CLARO, height=0.55)
    ax.barh(y, aprob, color=AZUL, height=0.55)
    for yi, c, a in zip(y, casos, aprob):
        ax.text(c + 0.4, yi, f"{int(a)} de {int(c)} aprobadas", va="center", fontsize=9)
    ax.set_yticks(y, orden)
    ax.set_xlabel("Casos de prueba automáticos")
    ax.set_xlim(0, max(casos) + 9)
    _limpiar(ax)
    return _guardar(fig, "fig_d12_pruebas")


def todas():
    return [f() for f in (mapa_proceso, variable_objetivo, momentos, particion, desbalance, algoritmos,
                          conjunto_variables, seleccion_final, umbral, puntaje, herramientas, pruebas)]


if __name__ == "__main__":
    for p in todas():
        print(p)
