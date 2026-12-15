# Manual técnico: instalación, ejecución y pruebas del código

Este manual explica cómo ejecutar el código del trabajo de grado *Sistema de detección temprana del
riesgo de deserción estudiantil*, cómo comprobar que funciona con las pruebas automáticas y cómo
regenerar los archivos que usa el tablero. El uso del tablero está en el manual del tablero, en Word
([`Manual_tablero_desercion_PowerBI.docx`](Manual_tablero_desercion_PowerBI.docx)) y en PDF
([`manual_tablero.pdf`](manual_tablero.pdf)).

## 1. Requisitos

| Para qué | Qué se necesita |
| --- | --- |
| Ejecutar los cuadernos | Una cuenta de Google para usar Google Colab. No hace falta instalar nada en el equipo |
| Ejecutar en un equipo propio (opcional) | Python 3.13, Git y las bibliotecas de `requirements.txt` |
| Descargar los datos | Conexión con el repositorio de UCI (archive.ics.uci.edu). El código lo descarga solo la primera vez |
| Abrir el tablero | Power BI Desktop en Windows 10 u 11 |

## 2. Estructura del repositorio

| Carpeta | Contenido |
| --- | --- |
| `notebooks/` | Cuadernos numerados del 00 al 06, en el orden en que se ejecutan |
| `src/` | Funciones que usan los cuadernos, una por fase de CRISP-DM |
| `tests/` | Pruebas automáticas (pytest) |
| `reports/` | Tablas de resultados (CSV y JSON), figuras y resultado de las pruebas |
| `powerbi/` | Tablero (.pbix y PDF), libro de Excel de entrada y tema de colores |
| `docs/` | Este manual y el manual del tablero |
| `data/` | Se crea al ejecutar. Guarda el conjunto descargado; no se sube a GitHub |

## 3. Ejecutar en Google Colab

1. Abra https://github.com/andresjaimes2004/tesis-desercion y entre a `notebooks/`.
2. Abra `00_configuracion_entorno.ipynb` y pulse el botón **Open in Colab** que aparece al inicio.
3. En Colab, use **Entorno de ejecución > Ejecutar todas**. La primera celda clona el repositorio en
   `/content/tesis-desercion` e instala las bibliotecas. Si Colab pide reiniciar la sesión, acepte y
   vuelva a ejecutar todas las celdas.
4. Repita con los cuadernos 01, 02, 03, 04, 04b, 04c y 05, en ese orden. Cada uno prepara su propio
   entorno en la primera celda.
5. Los cuadernos 03, 04 y 05 terminan descargando un .zip. Su contenido se copia a `reports/` (y a
   `powerbi/`, en el caso del 05) para dejar el repositorio al día.

| Cuaderno | Fase | Tiempo estimado en Colab |
| --- | --- | --- |
| 00 | Configuración y descarga de datos | — |
| 01 | Comprensión de los datos (OE1) | — |
| 02 | Preparación de los datos (OE2) | — |
| 03 | Modelado: 90 combinaciones (OE2) | 10 a 20 minutos |
| 04 | Evaluación, umbral y SHAP (OE3) | 10 a 25 minutos |
| 04b | Robustez (OE3) | 5 a 15 minutos |
| 04c | Selección de variables por pliegue (OE3) | Varios minutos |
| 05 | Exportación para Power BI (OE4) | 3 a 8 minutos |
| 06 | Pruebas automáticas y figuras del proceso de decisiones | 1 a 3 minutos |

Los tiempos son los que indica cada cuaderno al inicio; los cuadernos 00 a 02 no lo indican.

## 4. Ejecutar en un equipo propio (opcional)

```bash
git clone https://github.com/andresjaimes2004/tesis-desercion.git
cd tesis-desercion
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/      # o abra los cuadernos en VS Code
```

Para reproducir exactamente las versiones usadas en el trabajo, instale `requirements-lock.txt` en
lugar de `requirements.txt`.

## 5. Pruebas automáticas

Las pruebas comprueban que el código hace lo que el documento dice y que los resultados guardados
son coherentes entre sí. Hay cuatro niveles:

| Código | Nivel | Archivo | Qué verifica |
| --- | --- | --- | --- |
| PU | Unitaria | `test_01` a `test_04` | Funciones de `src/` con un conjunto sintético: variable objetivo, momentos, pruebas estadísticas, partición, preprocesamiento sin fuga, umbral, métricas y regla de selección |
| PI | Integración | `test_05_resultados.py` | Que los archivos de `reports/` sean coherentes: partición, 90 combinaciones, regla de parsimonia, modelo final y criterios de éxito |
| PT | Tablero | `test_06_tablero.py` | Que el Excel de Power BI tenga sus 7 hojas y que sus cifras coincidan con la evaluación |
| PR | Reproducción | `test_07_reproduccion.py` | Con los datos reales: descarga, consistencia, partición, selección de variables y métricas del modelo final |

**En Colab:** abra `notebooks/06_pruebas.ipynb` y ejecute todas las celdas. Al final verá una tabla
con cada prueba y su resultado, y se descargará un .zip con `reports/pruebas_resultados.csv`.

**En un equipo propio:**

```bash
python -m src.pruebas            # ejecuta todo y guarda reports/pruebas_resultados.csv
pytest -m "not lenta"            # omite la prueba que reentrena el modelo
pytest tests/test_06_tablero.py  # solo las pruebas del tablero
```

Las pruebas de reproducción (PR) se omiten, con el aviso `skipped`, si no hay conexión con UCI.
Resultado de la última ejecución (14/12/2026): 56 ejecuciones (53 casos), todas aprobadas, en unos
10 segundos.

## 6. Actualizar el tablero con datos nuevos

1. Ejecute el cuaderno 05. Genera `powerbi/tablero_desercion.xlsx` y verifica sus cifras.
2. Ejecute el cuaderno 06 y confirme que las pruebas PT siguen aprobadas.
3. Copie el Excel en la carpeta del tablero y pulse **Actualizar** en Power BI Desktop (detalle en el
   manual del tablero).
4. Compare las cifras del tablero con la hoja **Control** del Excel.

Para usar datos de otra institución no basta con cambiar el Excel: hay que adaptar `src/data.py` a
las columnas nuevas y ejecutar de nuevo los cuadernos 01 a 05, porque el modelo debe reentrenarse.

## 7. Problemas frecuentes

| Problema | Causa probable | Solución |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'src'` | El cuaderno no se ejecutó desde la raíz del repositorio | Ejecute la primera celda del cuaderno, que cambia a la carpeta correcta |
| Las pruebas PR aparecen como `skipped` | No hay conexión con UCI | Ejecute en Colab o copie el CSV del conjunto en `data/raw/students_dropout.csv` |
| Una prueba PT falla después de regenerar el Excel | El Excel no corresponde al modelo de `reports/modelo_final.json` | Ejecute de nuevo el cuaderno 05 sin cambiar `reports/` |
| Colab pide reiniciar la sesión | Se actualizaron bibliotecas ya cargadas | Acepte y ejecute todas las celdas otra vez |
| Las cifras de PR-05 difieren en el sexto decimal | Versiones distintas de las bibliotecas | Instale `requirements-lock.txt` |
