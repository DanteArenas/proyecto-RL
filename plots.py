"""Presentación de resultados y figuras de políticas de parada.

Uso: python plots.py results/baselines_val.npz
Por ahora solo carga el NPZ indicado y muestra sus dimensiones.
Los cálculos numéricos pertenecen a analisis.py; las figuras están pendientes.
"""

import argparse
from pathlib import Path

from analisis import cargar_resultados


def graficar_curvas(resultados, resumen, fronteras,
                    carpeta="figuras"):
    """Dibujará las dos curvas de error frente al costo con el análisis recibido.

    Mostrará desacuerdo con la referencia y error frente a GSM8K contra E[N],
    con puntos de todas las configuraciones y líneas para las fronteras,
    sin bandas de incertidumbre. Los intervalos pareados se reportarán en
    la tabla de factores, calculados por analisis.py.
    Las fronteras seleccionadas por desacuerdo conservarán su identidad al
    reportar la segunda métrica; no se elegirá otra política por su etiqueta real.
    """
    raise NotImplementedError("Pendiente generar las figuras de políticas.")


def main():
    """Carga los resultados; todavía no ejecuta el análisis pendiente."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resultados", type=Path, help="archivo NPZ de resultados")
    args = parser.parse_args()
    resultados = cargar_resultados(args.resultados)
    configuraciones, preguntas, secuencias = resultados["N"].shape
    print(f"Resultados cargados: {configuraciones} configuraciones × "
          f"{preguntas} preguntas × {secuencias} secuencias")


if __name__ == "__main__":
    main()
