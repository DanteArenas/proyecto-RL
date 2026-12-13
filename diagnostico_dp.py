"""Brecha de la DP base sobre secuencias nuevas de entrenamiento.

Uso: python diagnostico_dp.py
Recupera las políticas existentes, sin reestimar el modelo ni tocar prueba.
Brecha = predicho - observado: positivo significa sobreestimación del modelo.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np

from analisis import cargar_resultados
from dp import CAMPOS_BASE, politica_dp
from sim import SEMILLAS, cargar_banco, generar_secuencias, trayectorias, evaluar


def diagnosticar_brecha(banco, politicas, n_secuencias=50):
    """Devuelve tabla por lambda y observaciones usadas para poder auditarla.

    Evalúa los mismos estados nuevos para todas las políticas. El modelo y
    sus valores iniciales se recuperan del NPZ de DP, no se vuelven a estimar.
    La cobertura mide respaldo en N-1, no estados potenciales tras la parada.
    """
    if (not isinstance(n_secuencias, Integral) or isinstance(n_secuencias, bool)
            or n_secuencias < 1):
        raise ValueError("n_secuencias debe ser un entero positivo.")
    lambdas = np.asarray(politicas["parametro"], dtype=float)
    if lambdas.ndim != 1 or lambdas.size == 0 or not np.isfinite(lambdas).all() or (lambdas < 0).any():
        raise ValueError("Los costos deben ser un vector finito no vacío y no negativo.")
    p = len(lambdas)
    if (politicas["familia"].shape != (p,) or not (politicas["familia"] == "dp").all()
            or politicas["campos_estado"].shape != (p, 3)
            or not (politicas["campos_estado"] == np.array(CAMPOS_BASE)).all()):
        raise ValueError("El diagnóstico requiere exclusivamente políticas de DP base.")
    for campo in ("modelo", "dataset", "semillas", "semilla_division"):
        if not np.array_equal(banco[campo], politicas[campo]):
            raise ValueError(f"Las políticas no corresponden al banco en {campo}.")
    indices = np.asarray(banco["idx_train"]).copy()
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("El banco debe contener preguntas de entrenamiento.")
    if (politicas["indices_train"].shape != (p, len(indices))
            or not (politicas["indices_train"] == indices[None, :]).all()):
        raise ValueError("Las preguntas no coinciden con las que estimaron el modelo.")
    if np.any(politicas["semilla_modelo"] == SEMILLAS["train_eval"]):
        raise ValueError("La semilla de diagnóstico debe ser distinta de la de estimación.")
    if banco["answers"].shape[1] != politicas["muestras_banco"].item():
        raise ValueError("El tamaño del banco no corresponde al de las políticas.")
    nmax = int(politicas["nmax"].item())

    # Nuevos sorteos con reemplazo, exclusivamente desde idx_train. Compartimos
    # las secuencias entre lambdas; ninguna decisión usa las etiquetas de prueba.
    secuencias = generar_secuencias(banco, indices, n_secuencias=n_secuencias,
                                   nmax=nmax, semilla=SEMILLAS["train_eval"])
    estados = trayectorias(secuencias)
    Ns, acuerdos, respaldos = [], [], []
    for i, costo in enumerate(lambdas):
        claves = politicas["estados_modelo"][i]
        acciones = politicas["acciones_modelo"][i]
        inicial = np.flatnonzero((claves == np.array([0, 0, 0])).all(axis=1))
        if len(inicial) != 1 or not np.isclose(
                politicas["valores_modelo"][i, inicial[0]], politicas["valor_inicial"][i]):
            raise ValueError("El valor inicial no coincide con la tabla guardada.")
        solucion = {
            "campos": CAMPOS_BASE, "nmax": nmax,
            "acciones": {tuple(s.tolist()): a for s, a in zip(claves, acciones)},
        }
        paradas, sin_datos = politica_dp(estados, solucion)
        metricas = evaluar(banco, indices, estados, paradas)
        Ns.append(metricas["N"])
        acuerdos.append(metricas["acuerdo"])
        # Solo se observa el indicador donde la ejecución realmente terminó.
        respaldos.append(np.take_along_axis(
            sin_datos, (metricas["N"] - 1)[..., None], axis=-1
        )[..., 0])

    N, acuerdo, sin_datos = np.stack(Ns), np.stack(acuerdos), np.stack(respaldos)
    predicho = np.asarray(politicas["valor_inicial"], dtype=float).copy()
    # El retorno incluye todas las muestras pagadas, desde la primera. Las
    # trayectorias sin líder al horizonte tienen acuerdo=False y recompensa -1.
    observado = (2 * acuerdo.astype(float) - 1 - lambdas[:, None, None] * N).mean(axis=(1, 2))
    return {
        "lambda": lambdas, "predicho": predicho, "observado": observado,
        "brecha": predicho - observado,
        "cobertura_sin_datos": sin_datos.mean(axis=(1, 2)),
        "paradas_sin_datos": sin_datos.sum(axis=(1, 2)),
        "N": N, "acuerdo": acuerdo, "sin_datos": sin_datos,
        "indices": indices, "idx_original": banco["idx_original"][indices],
        "secuencias": secuencias, "conjunto": "train_eval",
        "semilla_muestreo": SEMILLAS["train_eval"], "semilla_modelo": politicas["semilla_modelo"],
        "n_secuencias": n_secuencias, "nmax": nmax, "con_reemplazo": True,
        "n_secuencias_modelo": politicas["n_secuencias_train"],
        "definicion_brecha": "predicho - observado; positivo significa sobreestimacion",
        **{c: banco[c] for c in ("modelo", "dataset", "semillas", "semilla_division")},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banco", type=Path, default=Path("bank.npz"))
    p.add_argument("--politicas", type=Path, default=Path("results/dp_val.npz"))
    p.add_argument("--n-secuencias", type=int, default=50)
    p.add_argument("--salida", type=Path, default=Path("results/dp_brecha_train.npz"))
    args = p.parse_args()
    csv_salida = args.salida.with_suffix(".csv")
    if args.salida.suffix != ".npz" or args.salida.exists() or csv_salida.exists():
        p.error("El NPZ y su CSV de salida deben ser nuevos; no se sobrescriben.")
    fuentes = {"banco": args.banco, "politicas": args.politicas}
    huellas = {k: hashlib.sha256(r.read_bytes()).hexdigest() for k, r in fuentes.items()}
    banco = cargar_banco(args.banco)
    politicas = cargar_resultados(args.politicas)
    print(f"Evaluando DP base: {len(banco['idx_train'])} preguntas de entrenamiento × "
          f"{args.n_secuencias} secuencias nuevas; semilla {SEMILLAS['train_eval']}...", flush=True)
    resultado = diagnosticar_brecha(banco, politicas, args.n_secuencias)
    for k, ruta in fuentes.items():
        if hashlib.sha256(ruta.read_bytes()).hexdigest() != huellas[k]:
            raise RuntimeError(f"Cambió la fuente {ruta} durante el diagnóstico.")
        resultado[k + "_ruta"] = str(ruta.resolve())
        resultado[k + "_sha256"] = huellas[k]
    resultado["creada_utc"] = datetime.now(timezone.utc).isoformat()
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("xb") as f:
        np.savez_compressed(f, **resultado)
    with csv_salida.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        campos = ("lambda", "predicho", "observado", "brecha", "cobertura_sin_datos")
        writer.writerow(campos)
        for fila in zip(*(resultado[c] for c in campos)):
            writer.writerow(fila)
            print(f"lambda={fila[0]:.8g} predicho={fila[1]:+.6f} observado={fila[2]:+.6f} "
                  f"brecha={fila[3]:+.6f} sin_datos={fila[4]:.4%}")
    print(f"Diagnóstico guardado: {args.salida} y {csv_salida}")


if __name__ == "__main__":
    main()
