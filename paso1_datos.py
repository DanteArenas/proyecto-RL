"""Paso 1 del proyecto: preparar el banco de respuestas desde las salidas del repo de ASC.

Uso (desde proyecto-RL, con las salidas de ASC ya descargadas en
../AdaptiveConsistency/adaptive_consistency_outputs):

    python paso1_datos.py inspeccionar
    python paso1_datos.py construir --modelo code-davinci-002 --dataset gsm --semillas 1

`inspeccionar` lista modelos y datasets, muestra el formato de las filas y compara
las semillas entre sí (sin inferir independencia estadística).
`construir` genera bank.npz, imprime los números de control y guarda los dos
histogramas de dificultad.

Convenciones (las mismas de la propuesta v2):
- Las respuestas se comparan como float, con igualdad exacta para agrupar (como
  ASC) y tolerancia 1e-3 contra la respuesta correcta.
- Una muestra que no se puede leer como número es "inválida" (id -1): cuesta una
  muestra pero no vota, igual que en eval_outputs.py de ASC.
- Las preguntas sin respuestas válidas se excluyen antes de dividir los datos;
  idx_original y excluidas conservan los índices del archivo de entrada.
- En el simulador, n cuenta también las inválidas. Sin votos válidos se continúa
  hasta obtener una líder o llegar a Nmax, donde la respuesta cuenta como error.
- Respuesta líder: la de mayor conteo; empate -> la que llegó primero a ese conteo.
  La referencia `ref` es la líder después de recorrer todo el banco en su orden.
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TOL = 1e-3
INVALIDA = -1


# ---------------------------------------------------------------- lectura

def leer_jsonl(ruta):
    with open(ruta) as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def archivos_semilla(carpeta):
    return sorted(Path(carpeta).glob("*seed*.jsonl"))


def a_float(x):
    """Convierte una respuesta a float; None si no es un número finito."""
    if x is None:
        return None
    if isinstance(x, str) and x.strip() == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v + 0.0  # normaliza -0.0 a 0.0


# ---------------------------------------------------------------- regla de la líder

def lider_secuencial(ids):
    """Recorre ids (enteros, -1 = inválida) y devuelve (lider, n1, n2, empate_final).

    Líder = mayor conteo; ante empate, la que llegó primero a ese conteo.
    Esto equivale a cambiar de líder solo cuando otra respuesta la supera
    estrictamente.
    """
    conteo = Counter()
    lider, n_lider = None, 0
    for a in ids:
        if a == INVALIDA:
            continue
        conteo[a] += 1
        if conteo[a] > n_lider:
            lider, n_lider = a, conteo[a]
    if lider is None:
        return INVALIDA, 0, 0, False
    otros = [c for r, c in conteo.items() if r != lider]
    n2 = max(otros) if otros else 0
    return lider, n_lider, n2, n2 == n_lider


# ---------------------------------------------------------------- inspeccionar

def accuracy_como_asc(bases, k=40):
    """Control SC con todas las preguntas y el desempate original de ASC."""
    correctas = 0
    for i in range(len(bases[0])):
        crudas = [x for b in bases for x in b[i]["answers"]]
        validas = []
        for x in crudas[:k]:
            try:
                validas.append(float(x))
            except (TypeError, ValueError):
                pass
        if validas:
            mayoria = Counter(validas).most_common(1)[0][0]
            if abs(mayoria - float(bases[0][i]["target"])) < TOL:
                correctas += 1
    return correctas / len(bases[0])


def inspeccionar(args):
    raiz = Path(args.outputs)
    if not raiz.is_dir():
        sys.exit(f"No encuentro la carpeta {raiz}. ¿Corriste bash download_outputs.sh?")

    print("Modelos y datasets disponibles (solo los que parecen GSM8K):")
    for modelo in sorted(p for p in raiz.iterdir() if p.is_dir()):
        dsets = sorted(p.name for p in modelo.iterdir() if p.is_dir())
        gsm = [d for d in dsets if "gsm" in d.lower()]
        print(f"  {modelo.name}: {gsm if gsm else '(sin carpetas gsm)'}  [{len(dsets)} datasets en total]")

    if not args.modelo:
        print("\nPara ver el formato de un archivo, repite con --modelo y --dataset.")
        return

    carpeta = raiz / args.modelo / args.dataset
    archivos = archivos_semilla(carpeta)
    if not archivos:
        sys.exit(f"No hay archivos *seed*.jsonl en {carpeta}")
    print(f"\nArchivos en {carpeta}: {[a.name for a in archivos]}")

    filas = leer_jsonl(archivos[0])
    x = filas[0]
    print(f"\n{archivos[0].name}: {len(filas)} preguntas. Claves de la primera fila:")
    for k, v in x.items():
        desc = f"lista de {len(v)}" if isinstance(v, list) else repr(v)[:80]
        print(f"  {k}: {desc}")
    if "answers" in x:
        print(f"  primeras respuestas: {x['answers'][:8]}")
    largos = Counter(len(f.get("answers", [])) for f in filas)
    print(f"Largo de 'answers' (largo: n.º de preguntas): {dict(sorted(largos.items()))}")

    if len(archivos) > 1:
        print(f"\nComparación de semillas con {archivos[0].name}:")
        base = filas
        for otro in archivos[1:]:
            filas2 = leer_jsonl(otro)
            mismas_preg = sum(a.get("input") == b.get("input") for a, b in zip(base, filas2))
            identicas = sum(a.get("answers") == b.get("answers") for a, b in zip(base, filas2))
            print(f"  {otro.name}: {len(filas2)} preguntas, misma pregunta en la misma fila: "
                  f"{mismas_preg}/{min(len(base), len(filas2))}, listas de respuestas idénticas: {identicas}")
        print("  Listas distintas indican que no son copias; no prueban independencia."
              " Este proyecto usa una sola semilla.")


# ---------------------------------------------------------------- construir

def construir(args):
    carpeta = Path(args.outputs) / args.modelo / args.dataset
    archivos = archivos_semilla(carpeta)
    por_semilla = {}
    for a in archivos:
        for s in args.semillas:
            if a.stem.endswith(f"seed{s}"):
                por_semilla[s] = leer_jsonl(a)
    faltan = [s for s in args.semillas if s not in por_semilla]
    if faltan:
        sys.exit(f"No encontré las semillas {faltan} en {carpeta} ({[a.name for a in archivos]})")

    bases = [por_semilla[s] for s in args.semillas]
    Q = len(bases[0])
    if Q == 0:
        sys.exit("El archivo de entrada no contiene preguntas.")
    if any(len(b) != Q for b in bases):
        sys.exit("Las semillas tienen distinto número de preguntas; revisa con 'inspeccionar'.")
    for clave in ("answers", "target"):
        if clave not in bases[0][0]:
            sys.exit(f"Las filas no tienen la clave '{clave}'. Claves: {list(bases[0][0])}")
    if len(bases) > 1:
        distintas = sum(b[i].get("input") != bases[0][i].get("input") for b in bases[1:] for i in range(Q))
        if distintas:
            sys.exit(f"{distintas} filas no corresponden a la misma pregunta entre semillas.")

    largos = Counter(sum(len(b[i]["answers"]) for b in bases) for i in range(Q))
    if len(largos) != 1:
        sys.exit(f"Largos de 'answers' distintos entre preguntas: {dict(sorted(largos.items()))}.")
    K = next(iter(largos))
    if K == 0:
        sys.exit("El banco no contiene muestras.")
    respuestas = np.full((Q, K), INVALIDA, dtype=np.int32)
    correcta = np.zeros((Q, K), dtype=bool)
    gold = np.zeros(Q, dtype=np.float64)
    ref = np.full(Q, INVALIDA, dtype=np.int32)
    ref_ok = np.zeros(Q, dtype=bool)
    n1_banco = np.zeros(Q, dtype=np.int32)
    n2_banco = np.zeros(Q, dtype=np.int32)
    empate = np.zeros(Q, dtype=bool)

    for i in range(Q):
        crudas = []
        for b in bases:
            crudas.extend(b[i]["answers"])
        g = a_float(bases[0][i]["target"])
        if g is None:
            sys.exit(f"La respuesta correcta de la pregunta {i} no es numérica: {bases[0][i]['target']!r}")
        gold[i] = g

        valor_a_id = {}
        for j, x in enumerate(crudas):
            v = a_float(x)
            if v is None:
                continue
            if v not in valor_a_id:
                valor_a_id[v] = len(valor_a_id)
            respuestas[i, j] = valor_a_id[v]
            correcta[i, j] = abs(v - g) < TOL

        lider, n1, n2, emp = lider_secuencial(respuestas[i])
        ref[i], n1_banco[i], n2_banco[i], empate[i] = lider, n1, n2, emp
        if lider != INVALIDA:
            j = int(np.argmax(respuestas[i] == lider))
            ref_ok[i] = correcta[i, j]

    acc_asc = accuracy_como_asc(bases, k=40)
    q_total = Q
    excluidas = np.flatnonzero(ref == INVALIDA)
    idx_original = np.flatnonzero(ref != INVALIDA)
    if len(idx_original) == 0:
        sys.exit("Ninguna pregunta tiene respuestas válidas; no se puede construir el banco.")
    respuestas, correcta, gold, ref, ref_ok = (
        a[idx_original] for a in (respuestas, correcta, gold, ref, ref_ok)
    )
    n1_banco, n2_banco, empate = (
        a[idx_original] for a in (n1_banco, n2_banco, empate)
    )
    Q = len(idx_original)

    rng = np.random.default_rng(args.semilla_division)
    perm = rng.permutation(Q)
    n_tr, n_va = int(round(0.6 * Q)), int(round(0.2 * Q))
    idx_train, idx_val, idx_test = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

    salida = Path(args.salida)
    np.savez_compressed(
        salida,
        answers=respuestas, correcta=correcta, gold=gold, ref=ref, ref_ok=ref_ok,
        n1_banco=n1_banco, n2_banco=n2_banco, tie_flag=empate,
        idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
        idx_original=idx_original, excluidas=excluidas,
        semilla_division=args.semilla_division,
        modelo=args.modelo, dataset=args.dataset, semillas=np.array(args.semillas),
    )

    print(f"Guardado {salida}: {Q} preguntas × {K} muestras ({args.modelo}/{args.dataset}, semillas {args.semillas})")
    print(f"Excluidas por no tener respuestas válidas: {len(excluidas)} de {q_total} (índices {excluidas.tolist()})")
    print(f"División 60/20/20 (semilla {args.semilla_division}): {len(idx_train)} / {len(idx_val)} / {len(idx_test)}")
    print("\nNúmeros de control")
    print(f"  Accuracy de la mayoría con {K} muestras: {ref_ok.mean():.2%}")
    print(f"  Control ASC (primeras 40, todas las {q_total} preguntas): {acc_asc:.2%}")
    print(f"  Preguntas con la moda empatada:        {empate.mean():.2%} ({int(empate.sum())})")
    print(f"  Muestras inválidas en las {Q} preguntas del banco: {(respuestas == INVALIDA).mean():.2%}")
    print(f"  Proporción media de la moda (n1/K):     {(n1_banco / K).mean():.3f}")

    if not args.sin_graficos:
        graficar(n1_banco, n2_banco, K, Path(args.figuras), f"{args.modelo} · {args.dataset} · {K} muestras")


# ---------------------------------------------------------------- histogramas

def graficar(n1, n2, K, carpeta, subtitulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carpeta.mkdir(parents=True, exist_ok=True)
    azul, tinta, tenue, grilla = "#257de0", "#191919", "#666666", "#e6e6e6"
    paneles = [
        (n1 / K, "Proporción de la moda en el banco", "n1 / K", "hist_moda.png"),
        ((n1 - n2) / K, "Margen de la moda en el banco", "(n1 − n2) / K", "hist_margen.png"),
    ]
    bordes = np.arange(K + 2) / K - 0.5 / K  # una barra por valor posible de conteo
    from matplotlib.ticker import MaxNLocator
    for valores, titulo, eje_x, nombre in paneles:
        fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
        ax.hist(valores, bins=bordes, color=azul, edgecolor="white", linewidth=0.8)
        fig.text(0.02, 0.96, titulo, fontsize=12, color=tinta, fontweight="bold", va="top")
        fig.text(0.02, 0.89, subtitulo, fontsize=9, color=tenue, va="top")
        ax.set_xlabel(eje_x, color=tenue, fontsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Preguntas", color=tenue, fontsize=9)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(axis="y", color=grilla, linewidth=0.8)
        ax.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color(tenue)
        ax.tick_params(colors=tenue, labelsize=8, length=0)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(carpeta / nombre)
        plt.close(fig)
    print(f"\nHistogramas guardados en {carpeta}/hist_moda.png y {carpeta}/hist_margen.png")


# ---------------------------------------------------------------- CLI

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default="../AdaptiveConsistency/adaptive_consistency_outputs",
                   help="carpeta con las salidas descargadas del repo de ASC")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspeccionar")
    pi.add_argument("--modelo")
    pi.add_argument("--dataset", default="gsm")
    pi.set_defaults(fn=inspeccionar)

    pc = sub.add_parser("construir")
    pc.add_argument("--modelo", required=True)
    pc.add_argument("--dataset", default="gsm")
    pc.add_argument("--semillas", type=int, nargs="+", default=[1])
    pc.add_argument("--semilla-division", type=int, default=0)
    pc.add_argument("--salida", default="bank.npz")
    pc.add_argument("--figuras", default="figuras")
    pc.add_argument("--sin-graficos", action="store_true")
    pc.set_defaults(fn=construir)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
