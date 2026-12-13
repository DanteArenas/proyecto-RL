"""Figuras finales con fronteras y mezclas congeladas en validación.

Uso: python plots_prueba.py
Lee los resultados existentes; no selecciona ni recalibra mezclas.
Versiona las figuras como *_v2 y densifica el trazado en costo lineal.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, cargar_seleccion, verificar_pareados
from evaluar_prueba import huella


# Paleta Okabe–Ito: cada familia conserva su color en las tres figuras.
COLORES = {"sc": "#0072B2", "asc": "#009E73", "dp": "#D55E00", "dp_n3": "#CC79A7"}
NOMBRES = {"sc": "SC fijo", "asc": "ASC", "dp": "DP base", "dp_n3": "DP n3"}
MARCAS = {"sc": "o", "asc": "^", "dp": "D", "dp_n3": "s"}
GRUPOS = {"sc": "baselines", "asc": "baselines", "dp": "dp", "dp_n3": "dp_n3"}


def cargar_entradas(carpeta):
    """Verifica hashes del análisis, selecciones y fuentes antes de dibujar."""
    carpeta = Path(carpeta)
    mezclas = cargar_resultados(carpeta / "mezclas_test.npz")
    factores = cargar_resultados(carpeta / "factores_test.npz")
    fuentes = json.loads(mezclas["fuentes_json"].item())
    if fuentes != json.loads(factores["fuentes_json"].item()):
        raise ValueError("Mezclas y factores proceden de fuentes distintas.")
    for informe in (mezclas, factores):
        if informe["conjunto"].item() != "test":
            raise ValueError("Se requieren informes de prueba.")
        for nombre in ("preflight", "finalizacion"):
            if huella(carpeta / f"{nombre}.json") != informe[nombre + "_sha256"].item():
                raise ValueError(f"Cambió el manifiesto {nombre}.")
    for entrada in fuentes.values():
        if huella(entrada["ruta"]) != entrada["sha256"]:
            raise ValueError(f"Cambió una fuente congelada: {entrada['ruta']}")

    resultados, selecciones = {}, {}
    for grupo in ("baselines", "dp", "dp_n3"):
        r = cargar_resultados(fuentes[grupo + "_test"]["ruta"])
        s = cargar_seleccion(fuentes[grupo + "_seleccion"]["ruta"])
        # La selección identifica la fuente de validación; el resultado de
        # prueba registra además el hash exacto de esa selección.
        if (s["sha256_resultados"].item() != fuentes[grupo + "_val"]["sha256"]
                or r[grupo + "_seleccion_sha256"].item() != fuentes[grupo + "_seleccion"]["sha256"]):
            raise ValueError(f"Selección incompatible para {grupo}.")
        if r["conjunto"].item() != "test" or s["conjunto"].item() != "val":
            raise ValueError("Se requieren prueba y selección de validación.")
        for campo in ("familia", "parametro"):
            if not np.array_equal(r[campo], s[campo]):
                raise ValueError(f"Cambió la identidad de las políticas: {campo}.")
        for informe in (mezclas, factores):
            for campo in ("indices", "idx_original"):
                if not np.array_equal(r[campo], informe[campo]):
                    raise ValueError("Los informes corresponden a otras preguntas.")
        if resultados:
            verificar_pareados(resultados["baselines"], r)
        resultados[grupo], selecciones[grupo] = r, s
    return resultados, selecciones, mezclas, factores


def indices_frontera(seleccion, familia):
    """Extrae los índices congelados en su orden original, sin ordenarlos."""
    f = int(np.flatnonzero(seleccion["familias"] == familia)[0])
    inicio, fin = seleccion["frontera_offsets"][f:f + 2]
    return seleccion["frontera_indices"][inicio:fin]


def curva_frontera(costos, desacuerdos, frontera, indices_mezclas, pesos):
    """Densifica cada segmento en costo lineal, conservando el orden congelado.

    Incluye los pesos ya fijados como vértices del trazado para que el símbolo
    de cada mezcla caiga exactamente sobre la polilínea aun en un eje log.
    Esto solo aproxima la curva en pantalla; no elige nuevas políticas o pesos.
    """
    x, y = [], []
    def mismo_punto(a, b):
        # Las fronteras guardadas retienen políticas duplicadas. Una mezcla
        # puede referirse a otra copia del mismo extremo, sin ser adyacente.
        return costos[a] == costos[b] and desacuerdos[a] == desacuerdos[b]

    for a, b in zip(frontera[:-1], frontera[1:]):
        t = list(np.linspace(0, 1, 50))
        for idx, w in zip(indices_mezclas, pesos):
            if mismo_punto(idx[0], a) and mismo_punto(idx[1], b):
                t.append(w[1])
            elif mismo_punto(idx[0], b) and mismo_punto(idx[1], a):
                t.append(w[0])
        t = np.unique(t)
        x.extend((1 - t) * costos[a] + t * costos[b])
        y.extend((1 - t) * desacuerdos[a] + t * desacuerdos[b])
    if len(frontera) == 1:
        return costos[frontera].copy(), desacuerdos[frontera].copy()
    return np.asarray(x), np.asarray(y)


def graficar(resultados, selecciones, mezclas, factores, carpeta):
    """Dibuja los resultados recibidos; guarda seis archivos nuevos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, ScalarFormatter, PercentFormatter

    carpeta = Path(carpeta)
    nombres = ("h1_curvas_test_v2", "h2_curvas_test_v2", "factores_test_v2")
    destinos = [carpeta / f"{n}.{ext}" for n in nombres for ext in ("png", "pdf")]
    if any(r.exists() for r in destinos):
        raise FileExistsError("Las seis figuras deben ser nuevas; no se sobrescriben archivos.")
    carpeta.mkdir(parents=True, exist_ok=True)

    def ejes(ax, etiqueta_x, categorias=False):
        if categorias:
            ax.set_xticks([0, 1, 2], labels=["2", "4", "8"])
            ax.set_xlim(-.4, 2.4)
        else:
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlim(.95, 17)
        ax.set_xlabel(etiqueta_x)
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)

    def guardar(fig, nombre):
        try:
            for ext in ("png", "pdf"):
                # Apertura exclusiva: también protege frente a otro proceso.
                with (carpeta / f"{nombre}.{ext}").open("xb") as archivo:
                    fig.savefig(archivo, format=ext, dpi=200)
        finally:
            plt.close(fig)

    with plt.rc_context({"font.size": 17, "axes.labelsize": 20, "legend.fontsize": 16,
                         "xtick.labelsize": 17, "ytick.labelsize": 17,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        for familias, nombre in ((["sc", "asc", "dp"], nombres[0]),
                                  (["dp", "dp_n3"], nombres[1])):
            fig, ax = plt.subplots(figsize=(13, 7.6))
            for familia in familias:
                grupo = GRUPOS[familia]
                r, s = resultados[grupo], selecciones[grupo]
                costos = r["N"].mean(axis=(1, 2))
                desacuerdos = 1 - r["acuerdo"].mean(axis=(1, 2))
                todos = r["familia"] == familia
                frontera = indices_frontera(s, familia)
                color = COLORES[familia]
                ax.scatter(costos[todos], desacuerdos[todos], color=color, alpha=.22,
                           s=65, zorder=2)
                f = int(np.flatnonzero(mezclas["familias"] == familia)[0])
                cubierto = mezclas["cubierto"][f]
                x_linea, y_linea = curva_frontera(
                    costos, desacuerdos, frontera,
                    mezclas["indices_politicas"][f, cubierto], mezclas["pesos"][f, cubierto])
                ax.plot(x_linea, y_linea, color=color,
                        linewidth=2.8, linestyle="--" if familia == "dp_n3" else "-",
                        label=NOMBRES[familia], zorder=3)
                ax.scatter(mezclas["costos"][f, cubierto], mezclas["desacuerdos"][f, cubierto],
                           marker=MARCAS[familia], s=150, edgecolors=color,
                           facecolors="white" if familia == "dp_n3" else color,
                           linewidths=2.3, zorder=5)
                # Etiquetas con guía para distinguir las curvas superpuestas.
                i = frontera[-1]
                desplazamiento = {"sc": (-105, 100), "asc": (-60, -38),
                                  "dp": (-105, 32), "dp_n3": (-95, -40)}[familia]
                ax.annotate(NOMBRES[familia], (costos[i], desacuerdos[i]),
                            xytext=desplazamiento, textcoords="offset points", color=color,
                            fontsize=18, weight="bold",
                            arrowprops={"arrowstyle": "-", "color": color},
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85}, zorder=6)
            ejes(ax, "Costo observado en prueba, E[N]")
            ax.set_ylabel("Desacuerdo con la referencia")
            ax.yaxis.set_major_locator(FixedLocator([.10, .15, .20, .25]))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.set_ylim(bottom=.07)
            ax.legend(frameon=False, loc="upper right")
            pie = ("Líneas: frontera congelada en validación · Puntos claros: todas las políticas\n"
                   "Símbolos grandes: mezclas fijas a presupuestos 2, 4 y 8, ubicadas en su costo observado.")
            if nombre == nombres[0]:
                pie += "\nMargen se omite por su superposición con ASC."
            fig.text(.10, .025, pie, fontsize=12.5, color="#444444", va="bottom")
            fig.subplots_adjust(left=.10, right=.97, top=.97, bottom=.24)
            guardar(fig, nombre)

        fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), sharex=True)
        for h, ax in enumerate(axes):
            hipotesis = str(factores["hipotesis"][h])
            color = COLORES["dp" if hipotesis == "H1" else "dp_n3"]
            cubierto = factores["cubierto"][h]
            if not np.array_equal(factores["presupuestos"], [2, 4, 8]):
                raise ValueError("Los paneles categóricos requieren presupuestos 2, 4 y 8.")
            x = np.arange(3)[cubierto]
            y = factores["delta"][h, cubierto] * 100
            ic = factores["intervalos_95"][h, cubierto] * 100
            # Se dibujan los extremos guardados, sin recalcular el bootstrap.
            ax.vlines(x, ic[:, 0], ic[:, 1], color=color, linewidth=2.5)
            ax.errorbar(x, (ic[:, 0] + ic[:, 1]) / 2,
                        yerr=(ic[:, 1] - ic[:, 0]) / 2, fmt="none", color=color,
                        capsize=7, elinewidth=2.5, capthick=2)
            ax.scatter(x, y, s=100, marker="D" if h == 0 else "s", color=color, zorder=4)
            ax.axhline(0, color="#555555", linewidth=1.4)
            if hipotesis == "H2":
                ax.axhline(1, color="#555555", linestyle="--", linewidth=1.4)
                ax.text(-.25, 1.03, "Umbral: 1 pp", fontsize=14, color="#555555")
            ejes(ax, "Presupuesto fijado en validación", categorias=True)
            ax.set_ylabel(f"Δ {hipotesis} (puntos porcentuales)")
            ax.set_ylim(-.16, 1.9 if h == 0 else 1.2)
        fig.text(.09, .04,
                 "H1: desacuerdo ASC − DP base · H2: desacuerdo DP base − DP n3\n"
                 "Δ positivo favorece a la segunda política · IC pareado del 95 %, 2.000 réplicas; selección fija.",
                 fontsize=13, color="#444444")
        fig.subplots_adjust(left=.09, right=.98, bottom=.24, top=.96, wspace=.30)
        guardar(fig, nombres[2])
    return destinos


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--carpeta", type=Path, default=Path("results/prueba"))
    p.add_argument("--salida", type=Path, default=Path("figuras/prueba"))
    args = p.parse_args()
    entradas = cargar_entradas(args.carpeta)
    for ruta in graficar(*entradas, args.salida):
        print(ruta)


if __name__ == "__main__":
    main()
