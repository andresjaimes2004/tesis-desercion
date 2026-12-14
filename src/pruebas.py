"""Ejecuta las pruebas automáticas y guarda el resultado en reports/pruebas_resultados.csv.

Uso desde la raíz del repositorio (o desde el cuaderno 06_pruebas.ipynb):

    python -m src.pruebas

Cada prueba se identifica con el código que abre su docstring (PU, PI, PT o PR), que es el que
se cita en el capítulo de pruebas del documento.
"""
import importlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import pandas as pd

from . import config

NIVELES = {"PU": "Unitaria", "PI": "Integración (resultados)", "PT": "Tablero (libro de Excel)",
           "PR": "Reproducción con datos reales"}


def ejecutar(xml_path=None, extra=()):
    xml_path = xml_path or config.REPORTS / "pruebas_junit.xml"
    cmd = [sys.executable, "-m", "pytest", "tests", "-q", f"--junitxml={xml_path}", *extra]
    proc = subprocess.run(cmd, cwd=config.ROOT, capture_output=True, text=True)
    print(proc.stdout[-3000:])
    return resumen(xml_path)


def _doc(classname, name):
    mod = importlib.import_module(classname)
    func = getattr(mod, name.split("[")[0])
    return (func.__doc__ or "").strip().split("\n")[0]


def resumen(xml_path):
    sys.path.insert(0, str(config.ROOT))
    rows = []
    for tc in ET.parse(xml_path).getroot().iter("testcase"):
        doc = _doc(tc.get("classname"), tc.get("name"))
        m = re.match(r"(P[UITR]-\d+)\.\s*(.*)", doc)
        codigo, descripcion = (m.group(1), m.group(2)) if m else ("", doc)
        estado = "Aprobada"
        if tc.find("failure") is not None or tc.find("error") is not None:
            estado = "Fallida"
        elif tc.find("skipped") is not None:
            estado = "Omitida"
        rows.append({"codigo": codigo, "nivel": NIVELES.get(codigo[:2], ""), "archivo": tc.get("classname"),
                     "prueba": tc.get("name"), "descripcion": descripcion, "resultado": estado,
                     "segundos": float(tc.get("time", 0))})
    t = pd.DataFrame(rows)
    t.to_csv(config.REPORTS / "pruebas_resultados.csv", index=False, encoding="utf-8-sig")
    return t


if __name__ == "__main__":
    t = ejecutar()
    print(t.groupby(["nivel", "resultado"]).size())
