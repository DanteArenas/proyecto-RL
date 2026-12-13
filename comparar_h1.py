"""H1 en validación con selecciones congeladas y bootstrap pareado.

Uso: python comparar_h1.py
Delta = desacuerdo_ASC - desacuerdo_DP; positivo favorece a DP.
No recalcula fronteras ni pesos, no entrena y no utiliza prueba.
Los intervalos son percentiles puntuales del 95 %, condicionales a la selección.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, cargar_seleccion, comparar_selecciones
from plots import graficar_curvas


def comparar_h1(base, dp, seleccion_base, seleccion_dp, n_replicas=2000, semilla=0):
    """Compara ASC menos DP con el motor genérico de selecciones congeladas."""
    resultado = comparar_selecciones(base, dp, seleccion_base, seleccion_dp,
                                     familias=("asc", "dp"), n_replicas=n_replicas, semilla=semilla)
    resultado["definicion_delta"] = "desacuerdo_ASC - desacuerdo_DP"
    return resultado


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baselines", type=Path, default=Path("results/baselines_val.npz"))
    p.add_argument("--dp", type=Path, default=Path("results/dp_val.npz"))
    p.add_argument("--seleccion-baselines", type=Path, default=Path("results/baselines_val_seleccion.npz"))
    p.add_argument("--seleccion-dp", type=Path, default=Path("results/dp_val_seleccion.npz"))
    p.add_argument("--salida", type=Path, default=Path("results/h1_val.npz"))
    p.add_argument("--carpeta-figuras", type=Path, default=Path("figuras/comparacion_dp_val"))
    args = p.parse_args()
    csv_salida = args.salida.with_suffix(".csv")
    if args.salida.suffix != ".npz" or args.salida.exists() or csv_salida.exists():
        p.error("La salida debe ser un NPZ nuevo; tampoco se sobrescribe su CSV.")
    fuentes = {
        "resultados_baselines": args.baselines, "resultados_dp": args.dp,
        "seleccion_baselines": args.seleccion_baselines, "seleccion_dp": args.seleccion_dp,
    }
    huellas = {k: hashlib.sha256(r.read_bytes()).hexdigest() for k, r in fuentes.items()}
    base, dp = cargar_resultados(args.baselines), cargar_resultados(args.dp)
    sb, sd = cargar_seleccion(args.seleccion_baselines), cargar_seleccion(args.seleccion_dp)
    for s, nombre in ((sb, "resultados_baselines"), (sd, "resultados_dp")):
        if s["sha256_resultados"].item() != huellas[nombre]:
            raise ValueError("Los resultados no corresponden al hash de la selección congelada.")
    comparacion = comparar_h1(base, dp, sb, sd)
    for k, r in fuentes.items():
        comparacion[k + "_ruta"] = str(r.resolve())
        comparacion[k + "_sha256"] = huellas[k]
    comparacion["creada_utc"] = datetime.now(timezone.utc).isoformat()

    # Combinación solo para dibujar: trasladamos los índices DP por el offset
    # del primer archivo y usamos literalmente las fronteras guardadas.
    combinado = dict(base)
    for campo in ("familia", "parametro", "N", "acuerdo", "acierto"):
        combinado[campo] = np.concatenate([base[campo], dp[campo]], axis=0)
    resumen = {k: np.concatenate([sb[k], sd[k]]) for k in ("costos", "desacuerdos", "errores_gsm8k")}
    fronteras = {}
    for seleccion, offset in ((sb, 0), (sd, len(base["familia"]))):
        limites = seleccion["frontera_offsets"]
        for f, nombre in enumerate(seleccion["familias"]):
            fronteras[str(nombre)] = seleccion["frontera_indices"][limites[f]:limites[f + 1]] + offset
    figuras = graficar_curvas(combinado, resumen, fronteras, carpeta=args.carpeta_figuras)
    for campo, formatos in figuras.items():
        for formato, ruta in formatos.items():
            comparacion[f"figura_{campo}_{formato}"] = str(ruta.resolve())
    # Las fuentes, incluidas ambas selecciones, permanecen byte por byte iguales.
    for k, ruta in fuentes.items():
        if hashlib.sha256(ruta.read_bytes()).hexdigest() != huellas[k]:
            raise RuntimeError(f"Cambió una fuente durante la comparación: {ruta}")
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("xb") as f:
        np.savez_compressed(f, **comparacion)
    with csv_salida.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["presupuesto", "costo_asc", "costo_dp", "desacuerdo_asc",
                         "desacuerdo_dp", "delta_pp", "ic95_inferior_pp", "ic95_superior_pp"])
        for b, presupuesto in enumerate(comparacion["presupuestos"]):
            fila = [presupuesto, *comparacion["costos"][b], *comparacion["desacuerdos"][b],
                    comparacion["delta"][b] * 100, *(comparacion["intervalos_95"][b] * 100)]
            writer.writerow(fila)
            print(f"E[N]={presupuesto:g}: ASC={fila[3]:.6%}; DP={fila[4]:.6%}; "
                  f"delta={fila[5]:.6f} pp; IC95=[{fila[6]:.6f}, {fila[7]:.6f}] pp")
    print(f"Comparación guardada: {args.salida} y {csv_salida}")
    for formatos in figuras.values():
        for ruta in formatos.values():
            print(f"Figura: {ruta}")


if __name__ == "__main__":
    main()
