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

from analisis import cargar_resultados, cargar_seleccion, verificar_pareados, bootstrap_pareado
from plots import graficar_curvas


def comparar_h1(base, dp, seleccion_base, seleccion_dp, n_replicas=2000, semilla=0):
    """Devuelve métricas por presupuesto usando los pesos ya seleccionados.

    costos/desacuerdos tienen ejes [presupuesto, método], orden ASC, DP.
    indices_politicas es local al archivo de cada método, no al combinado.
    Cada réplica usa las mismas preguntas de ASC y DP. Se reutiliza la semilla
    por presupuesto para tener también los mismos remuestreos entre presupuestos.
    """
    verificar_pareados(base, dp)
    for r, s in ((base, seleccion_base), (dp, seleccion_dp)):
        if np.asarray(r["conjunto"]).item() != "val" or np.asarray(s["conjunto"]).item() != "val":
            raise ValueError("Este análisis se limita a validación.")
        for campo in ("familia", "parametro", "indices", "idx_original"):
            if not np.array_equal(r[campo], s[campo]):
                raise ValueError(f"La selección no coincide con los resultados en {campo}.")

    presupuestos = np.array([2., 4., 8.])
    forma = (len(presupuestos), 2)
    costos = np.full(forma, np.nan)
    desacuerdos = np.full(forma, np.nan)
    indices = np.full((*forma, 2), -1, dtype=np.int64)
    pesos = np.full((*forma, 2), np.nan)
    cubierto = np.zeros(len(presupuestos), dtype=bool)
    delta = np.full(len(presupuestos), np.nan)
    intervalos = np.full(forma, np.nan)
    replicas = np.full((len(presupuestos), n_replicas), np.nan)
    delta_pregunta = np.full((len(presupuestos), len(base["indices"])), np.nan)

    # Primero se promedian secuencias, conservando las preguntas como unidades
    # de remuestreo. No se consideran las 26.300 secuencias independientes.
    errores_q = [1 - r["acuerdo"].mean(axis=2) for r in (base, dp)]
    costos_q = [r["N"].mean(axis=2) for r in (base, dp)]
    for b, presupuesto in enumerate(presupuestos):
        posiciones = []
        for s, familia in ((seleccion_base, "asc"), (seleccion_dp, "dp")):
            f = np.flatnonzero(s["familias"] == familia)
            p = np.flatnonzero(s["presupuestos"] == presupuesto)
            if len(f) != 1 or len(p) != 1:
                raise ValueError(f"Falta {familia} o el presupuesto {presupuesto} en la selección.")
            posiciones.append((int(f[0]), int(p[0])))
        if not all(s["cubierto"][f, p] for s, (f, p) in zip((seleccion_base, seleccion_dp), posiciones)):
            continue
        cubierto[b] = True
        for m, (s, (f, p)) in enumerate(zip((seleccion_base, seleccion_dp), posiciones)):
            indices[b, m] = s["indices_interpolacion"][f, p]
            pesos[b, m] = s["pesos_interpolacion"][f, p]
            costos[b, m] = pesos[b, m] @ costos_q[m][indices[b, m]].mean(axis=1)
            desacuerdos[b, m] = pesos[b, m] @ errores_q[m][indices[b, m]].mean(axis=1)

        # Solo cuatro filas: las dos políticas fijadas de cada método. Los pesos
        # no se recalibran en las réplicas, incluso si su costo remuestreado cambia.
        valores = np.concatenate([errores_q[m][indices[b, m]] for m in range(2)], axis=0)
        w_asc, w_dp = pesos[b, 0].copy(), pesos[b, 1].copy()

        def diferencia(muestra):
            medias = muestra.mean(axis=1)
            return float(w_asc @ medias[:2] - w_dp @ medias[2:])

        informe = bootstrap_pareado(valores, diferencia, n_replicas=n_replicas, semilla=semilla)
        delta[b] = informe["estimacion"]
        intervalos[b] = informe["intervalo_95"]
        replicas[b] = informe["replicas"]
        delta_pregunta[b] = w_asc @ valores[:2] - w_dp @ valores[2:]
    return {
        "presupuestos": presupuestos, "metodos": np.array(["asc", "dp"]),
        "cubierto": cubierto, "costos": costos, "desacuerdos": desacuerdos,
        "delta": delta, "intervalos_95": intervalos, "replicas_delta": replicas,
        "delta_por_pregunta": delta_pregunta,
        "indices_politicas": indices, "pesos": pesos,
        "n_replicas": n_replicas, "semilla_bootstrap": semilla,
        "conjunto": "val", "indices": base["indices"], "idx_original": base["idx_original"],
        "definicion_delta": "desacuerdo_ASC - desacuerdo_DP",
        "tipo_intervalo": "percentil puntual 95%, condicional a seleccion congelada",
    }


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
