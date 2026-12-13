"""H2 en validación: DP base menos DP+n3, con selecciones congeladas.

Uso: python comparar_h2.py
Bootstrap percentil pareado sobre preguntas, 2000 réplicas, semilla 0.
El intervalo es puntual y condicional a las políticas y pesos ya seleccionados.
No se reestiman modelos, no se modifican selecciones ni se usa prueba.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, cargar_seleccion, comparar_selecciones


def veredictos_h2(intervalos):
    """Clasifica IC del 95 % frente al umbral prefijado de 0.01 (1 pp).

    La igualdad con 1 pp también es inconclusa. Un delta negativo se reporta
    por separado: no se oculta que ampliar el estado pueda empeorar el resultado.
    """
    intervalos = np.asarray(intervalos, dtype=float)
    if (intervalos.ndim != 2 or intervalos.shape[1] != 2
            or not np.isfinite(intervalos).all()
            or (intervalos[:, 0] > intervalos[:, 1]).any()):
        raise ValueError("Se requieren intervalos finitos ordenados [presupuestos, 2].")
    return np.where(intervalos[:, 1] < .01, "respaldada",
                    np.where(intervalos[:, 0] > .01, "rechazada", "inconclusa"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("results/dp_val.npz"))
    p.add_argument("--n3", type=Path, default=Path("results/dp_n3_val.npz"))
    p.add_argument("--seleccion-base", type=Path, default=Path("results/dp_val_seleccion.npz"))
    p.add_argument("--seleccion-n3", type=Path, default=Path("results/dp_n3_val_seleccion.npz"))
    p.add_argument("--salida", type=Path, default=Path("results/h2_val.npz"))
    args = p.parse_args()
    csv_salida = args.salida.with_suffix(".csv")
    if args.salida.suffix != ".npz" or args.salida.exists() or csv_salida.exists():
        p.error("Se requieren salidas NPZ y CSV nuevas; no se sobrescriben.")
    fuentes = {"resultados_base": args.base, "resultados_n3": args.n3,
               "seleccion_base": args.seleccion_base, "seleccion_n3": args.seleccion_n3}
    huellas = {k: hashlib.sha256(r.read_bytes()).hexdigest() for k, r in fuentes.items()}
    base, n3 = cargar_resultados(args.base), cargar_resultados(args.n3)
    sb, sn = cargar_seleccion(args.seleccion_base), cargar_seleccion(args.seleccion_n3)
    for s, k in ((sb, "resultados_base"), (sn, "resultados_n3")):
        if s["sha256_resultados"].item() != huellas[k]:
            raise ValueError("Los resultados no corresponden a la selección guardada.")
    # El motor reutiliza las mismas preguntas y los mismos índices y pesos
    # congelados para cada réplica. No se ejecuta Pareto ni interpolación aquí.
    r = comparar_selecciones(base, n3, sb, sn, familias=("dp", "dp_n3"))
    veredictos = np.full(len(r["presupuestos"]), "sin_cobertura", dtype="U16")
    veredictos[r["cubierto"]] = veredictos_h2(r["intervalos_95"][r["cubierto"]])
    r.update(veredicto=veredictos, umbral_h2=.01,
             n3_empeora=r["delta"] < 0,
             definicion_delta="desacuerdo_base - desacuerdo_n3",
             lambdas_n3=n3["parametro"],
             cobertura_n3=n3["sin_datos"].mean(axis=(1, 2)),
             paradas_sin_datos_n3=n3["sin_datos"].sum(axis=(1, 2)),
             creada_utc=datetime.now(timezone.utc).isoformat())
    for k, ruta in fuentes.items():
        if hashlib.sha256(ruta.read_bytes()).hexdigest() != huellas[k]:
            raise RuntimeError(f"Cambió la fuente {ruta}.")
        r[k + "_ruta"] = str(ruta.resolve())
        r[k + "_sha256"] = huellas[k]
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("xb") as f:
        np.savez_compressed(f, **r)
    with csv_salida.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["presupuesto", "costo_base", "costo_n3", "desacuerdo_base",
                         "desacuerdo_n3", "delta_pp", "ic95_inferior_pp", "ic95_superior_pp", "veredicto"])
        for b, presupuesto in enumerate(r["presupuestos"]):
            fila = [presupuesto, *r["costos"][b], *r["desacuerdos"][b],
                    r["delta"][b] * 100, *(r["intervalos_95"][b] * 100), r["veredicto"][b]]
            writer.writerow(fila)
            print(f"E[N]={presupuesto:g}: base={fila[3]:.6%}; n3={fila[4]:.6%}; "
                  f"delta={fila[5]:+.6f} pp; IC95=[{fila[6]:+.6f}, {fila[7]:+.6f}] pp; {fila[8]}")
    print(f"Guardado: {args.salida} y {csv_salida}")


if __name__ == "__main__":
    main()
