"""Presentación de resultados y figuras de políticas de parada.

Uso: python plots.py results/baselines_val.npz
Carga la selección de validación ya guardada y genera PNG y PDF.
No recalcula fronteras ni pesos; los cálculos pertenecen a analisis.py.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, cargar_seleccion


def graficar_curvas(resultados, resumen, fronteras,
                    carpeta="figuras"):
    """Dibuja las dos curvas de error frente al costo con el análisis recibido.

    Mostrará desacuerdo con la referencia y error frente a GSM8K contra E[N],
    con puntos de todas las configuraciones y líneas para las fronteras,
    sin bandas de incertidumbre. Los intervalos pareados se reportarán en
    la tabla de factores, calculados por analisis.py.
    Las fronteras seleccionadas por desacuerdo conservarán su identidad al
    reportar la segunda métrica; no se elegirá otra política por su etiqueta real.
    fronteras mapea cada familia a índices globales del archivo de resultados.
    Devuelve rutas PNG y PDF por métrica; reemplaza figuras existentes.
    """
    familias_por_punto = np.asarray(resultados["familia"])
    if familias_por_punto.ndim != 1 or familias_por_punto.size == 0:
        raise ValueError("familia debe identificar las configuraciones en un vector no vacío.")
    valores = {}
    for campo in ("costos", "desacuerdos", "errores_gsm8k"):
        valores[campo] = np.asarray(resumen[campo], dtype=float)
        if valores[campo].shape != familias_por_punto.shape or not np.isfinite(valores[campo]).all():
            raise ValueError(f"El resumen {campo} debe ser finito y coincidir con las configuraciones.")
    if (valores["costos"] <= 0).any():
        raise ValueError("Los costos deben ser positivos.")
    for campo in ("desacuerdos", "errores_gsm8k"):
        if ((valores[campo] < 0) | (valores[campo] > 1)).any():
            raise ValueError(f"{campo} debe contener proporciones entre 0 y 1.")
    familias = list(dict.fromkeys(familias_por_punto.tolist()))
    if set(fronteras) != set(familias):
        raise ValueError("Se debe proporcionar la frontera de cada familia.")
    puntos_frontera = {}
    for nombre in familias:
        puntos = np.asarray(fronteras[nombre])
        if (puntos.ndim != 1 or puntos.size == 0
                or not np.issubdtype(puntos.dtype, np.integer)
                or ((puntos < 0) | (puntos >= len(familias_por_punto))).any()):
            raise ValueError(f"Índices de frontera inválidos para {nombre}.")
        if (familias_por_punto[puntos] != nombre).any():
            raise ValueError(f"La frontera de {nombre} contiene políticas de otra familia.")
        puntos_frontera[nombre] = puntos

    # Backend sin ventana para ejecutar en WSL o desde la terminal. Matplotlib
    # se importa al dibujar, no al cargar las funciones de análisis numérico.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    nombres = {"sc": "SC fijo", "margen": "Margen", "asc": "ASC", "dp": "DP"}
    colores = {"sc": "#257de0", "margen": "#c86b15", "asc": "#16836a", "dp": "#8647b3"}
    _, preguntas, n_secuencias = np.asarray(resultados["N"]).shape
    conjunto = str(np.asarray(resultados["conjunto"]).item())
    etiqueta_conjunto = {"val": "Validación", "test": "Prueba"}.get(conjunto, conjunto)
    modelo = str(np.asarray(resultados["modelo"]).item())
    dataset = str(np.asarray(resultados["dataset"]).item())
    horizonte = int(np.asarray(resultados["nmax"]).item())
    semillas = ", ".join(str(s) for s in np.atleast_1d(resultados["semillas"]))
    reemplazo = "con reemplazo" if np.asarray(resultados["con_reemplazo"]).item() else "sin reemplazo"
    subtitulo = (f"{etiqueta_conjunto} · {modelo} / {dataset} · "
                 f"{preguntas} preguntas × {n_secuencias} secuencias · horizonte {horizonte}")
    pie = (
        f"Banco: {np.asarray(resultados['muestras_banco']).item()} muestras · {reemplazo} · "
        f"semillas: generación {semillas}, división {np.asarray(resultados['semilla_division']).item()}, "
        f"muestreo {np.asarray(resultados['semilla_muestreo']).item()}\n"
        "Inválidas: cuestan y no votan · empate: primera en alcanzar el conteo\n"
        "Líneas: políticas de la frontera seleccionada por desacuerdo · sin bandas"
    )

    paneles = (
        ("desacuerdos", "Desacuerdo con la referencia", "curva_desacuerdo"),
        ("errores_gsm8k", "Error frente a GSM8K", "curva_error_gsm8k"),
    )
    archivos = {}
    for campo, titulo, nombre_archivo in paneles:
        fig, ax = plt.subplots(figsize=(9, 5.8), dpi=160)
        try:
            fig.suptitle(titulo, x=0.08, y=0.97, ha="left", fontsize=15, fontweight="bold")
            fig.text(0.08, 0.91, subtitulo, fontsize=8.5, color="#555555")
            for f, nombre in enumerate(familias):
                color = colores.get(nombre, plt.get_cmap("tab10")(f % 10))
                todos = familias_por_punto == nombre
                puntos = puntos_frontera[nombre]
                # Se muestran todas las configuraciones, incluso las dominadas.
                ax.scatter(valores["costos"][todos], valores[campo][todos],
                           color=color, s=24, alpha=0.25, zorder=2)
                # La lista de índices recibida es la misma en ambas figuras.
                # El dibujo no selecciona, interpola ni reordena políticas.
                ax.plot(valores["costos"][puntos], valores[campo][puntos],
                        color=color, marker="o", markersize=4, linewidth=1.7,
                        label=nombres.get(nombre, nombre), zorder=3)
            ax.set_xlabel("Muestras promedio, E[N]")
            ax.set_ylabel(titulo)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.set_ylim(0, min(1, valores[campo].max() * 1.12 + 0.01))
            ax.set_xlim(max(0, valores["costos"].min() - 0.4), valores["costos"].max() + 0.4)
            ax.grid(color="#e6e6e6", linewidth=0.7)
            ax.set_axisbelow(True)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            ax.legend(frameon=False, fontsize=9)
            fig.text(0.08, 0.035, pie, fontsize=7.5, color="#555555", va="bottom")
            fig.subplots_adjust(left=0.10, right=0.97, bottom=0.23, top=0.85)
            archivos[campo] = {}
            for formato in ("png", "pdf"):
                ruta = carpeta / f"{nombre_archivo}.{formato}"
                fig.savefig(ruta, dpi=160)
                archivos[campo][formato] = ruta
        finally:
            plt.close(fig)
    return archivos


def main():
    """Dibuja usando exclusivamente los resúmenes y fronteras guardados."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resultados", type=Path, help="archivo NPZ de resultados")
    parser.add_argument("--seleccion", type=Path,
                        help="NPZ de selección; por defecto <resultados>_seleccion.npz")
    parser.add_argument("--carpeta-figuras", type=Path, default=Path("figuras"))
    args = parser.parse_args()
    ruta_seleccion = args.seleccion or args.resultados.with_name(args.resultados.stem + "_seleccion.npz")
    if not ruta_seleccion.is_file():
        parser.error(f"No existe la selección {ruta_seleccion}; créala primero con analisis.py.")
    seleccion = cargar_seleccion(ruta_seleccion)
    # Los índices y resúmenes congelados solo se aplican al archivo exacto que
    # originó esta selección. La CLI actual dibuja validación, no recalibra prueba.
    huella = hashlib.sha256(args.resultados.read_bytes()).hexdigest()
    if huella != seleccion["sha256_resultados"].item():
        parser.error("El archivo de resultados no coincide con el hash de la selección.")
    resultados = cargar_resultados(args.resultados)
    for campo in ("familia", "parametro", "indices", "idx_original"):
        if not np.array_equal(resultados[campo], seleccion[campo]):
            parser.error(f"La selección no coincide con los resultados en {campo}.")
    resumen = {c: seleccion[c] for c in ("costos", "desacuerdos", "errores_gsm8k")}
    offsets = seleccion["frontera_offsets"]
    fronteras = {
        str(nombre): seleccion["frontera_indices"][offsets[f]:offsets[f + 1]]
        for f, nombre in enumerate(seleccion["familias"])
    }
    archivos = graficar_curvas(resultados, resumen, fronteras, carpeta=args.carpeta_figuras)
    for formatos in archivos.values():
        for ruta in formatos.values():
            print(f"Figura guardada: {ruta}")


if __name__ == "__main__":
    main()
