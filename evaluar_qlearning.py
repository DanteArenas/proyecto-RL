"""Factor 3 en validación: Q-learning congelado frente a DP en el mismo lambda.

Uso: python evaluar_qlearning.py
Reutiliza las secuencias de dp_val.npz; no entrena, selecciona ni usa prueba.
"""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, verificar_pareados, bootstrap_pareado
from dp import CAMPOS_BASE, politica_dp
from evaluar_prueba import huella
from sim import trayectorias, evaluar
from tabular import acciones_codiciosas


def politica_qlearning(estados, entrenamiento, i):
    """Greedy con restricciones DP; omite estados nunca visitados del mapa.

    Tener Q=0 no implica falta de datos: se consulta visitas_sa. Solo los
    estados sin ninguna visita usan el respaldo común de politica_dp.
    """
    nmax = int(entrenamiento["nmax"])
    if tuple(entrenamiento["campos"].tolist()) != CAMPOS_BASE:
        raise ValueError("Q-learning debe utilizar CAMPOS_BASE.")
    claves, q, visitas = entrenamiento["estados"], entrenamiento["Q"][i], entrenamiento["visitas_sa"][i]
    if q.shape != (len(claves), 2) or visitas.shape != q.shape or (visitas < 0).any():
        raise ValueError("Tablas Q y visitas incompatibles.")
    acciones = acciones_codiciosas(q, claves, nmax)
    conocidas = visitas.sum(axis=1) > 0
    solucion = {"campos": CAMPOS_BASE, "nmax": nmax,
                "acciones": {tuple(s): a for s, a, vista in zip(claves, acciones, conocidas) if vista}}
    return politica_dp(estados, solucion)


def evaluar_guardadas(banco, dp, entrenamiento):
    """Ejecuta las seis greedy sobre las secuencias de validación guardadas."""
    if dp["conjunto"].item() != "val" or entrenamiento["conjunto"].item() != "train":
        raise ValueError("Se requieren DP de validación y Q de entrenamiento.")
    if int(dp["nmax"]) != int(entrenamiento["nmax"]):
        raise ValueError("Horizontes incompatibles.")
    if not np.array_equal(dp["indices"], banco["idx_val"]):
        raise ValueError("Las preguntas no corresponden a idx_val.")
    if not np.array_equal(dp["idx_original"], banco["idx_original"][dp["indices"]]):
        raise ValueError("Los índices originales no corresponden al banco.")
    for campo in ("modelo", "dataset", "semillas", "semilla_division"):
        if not np.array_equal(dp[campo], banco[campo]):
            raise ValueError(f"Banco incompatible en {campo}.")
    if (not np.array_equal(entrenamiento["indices_train"], banco["idx_train"])
            or np.intersect1d(dp["indices"], entrenamiento["indices_train"]).size):
        raise ValueError("Particiones incompatibles con el entrenamiento.")
    ids, lambdas = entrenamiento["indices_politicas_dp"], entrenamiento["lambda_"]
    if (not np.array_equal(lambdas, dp["parametro"][ids])
            or not (dp["familia"][ids] == "dp").all()):
        raise ValueError("Los lambda no coinciden con las políticas DP originales.")
    # Las secuencias son las del archivo original, sin nuevos sorteos.
    estados = trayectorias(dp["secuencias"])
    resultados = []
    for i in range(len(lambdas)):
        paradas, respaldo = politica_qlearning(estados, entrenamiento, i)
        r = evaluar(banco, dp["indices"], estados, paradas)
        # La cobertura se mide SOLO donde la ejecución realmente terminó.
        r["sin_datos"] = np.take_along_axis(respaldo, (r["N"] - 1)[..., None], axis=-1)[..., 0]
        resultados.append(r)
    salida = {k: np.stack([r[k] for r in resultados]) for k in resultados[0]}
    comunes = ("indices", "idx_original", "secuencias", "conjunto", "modelo", "dataset",
               "semillas", "semilla_division", "semilla_muestreo", "nmax", "n_secuencias",
               "muestras_banco", "con_reemplazo")
    salida.update({k: dp[k].copy() for k in comunes})
    salida.update(familia=np.array(["qlearning"] * len(lambdas)), parametro=lambdas.copy(),
                  indices_politicas_dp=ids.copy())
    verificar_pareados(dp, salida)
    return salida


def comparar_retornos(dp, q, n_replicas=2000, semilla=0):
    """Delta=retorno_DP-retorno_Q; bootstrap de preguntas, sin umbral."""
    verificar_pareados(dp, q)
    ids, lambdas = q["indices_politicas_dp"], q["parametro"]
    if not np.array_equal(dp["parametro"][ids], lambdas):
        raise ValueError("Los lambda comparados deben coincidir exactamente.")
    costo = lambdas[:, None, None]
    retornos = np.stack([2 * dp["acuerdo"][ids].astype(float) - 1 - costo * dp["N"][ids],
                         2 * q["acuerdo"].astype(float) - 1 - costo * q["N"]], axis=1)
    # Ejes [lambda, método, pregunta, secuencia]. Promediar secuencias ANTES
    # de remuestrear conserva las preguntas como unidades independientes.
    por_pregunta = retornos.mean(axis=-1)
    informes = [bootstrap_pareado(v, lambda x: float((x[0] - x[1]).mean()),
                                  n_replicas=n_replicas, semilla=semilla) for v in por_pregunta]
    return {"lambda": lambdas.copy(), "metodos": np.array(["dp", "qlearning"]),
            "costos": np.stack([dp["N"][ids].mean(axis=(1, 2)), q["N"].mean(axis=(1, 2))], axis=1),
            "desacuerdos": np.stack([1 - dp["acuerdo"][ids].mean(axis=(1, 2)),
                                      1 - q["acuerdo"].mean(axis=(1, 2))], axis=1),
            "retornos": por_pregunta.mean(axis=-1), "retornos_por_pregunta": por_pregunta,
            "delta": np.array([r["estimacion"] for r in informes]),
            "intervalos_95": np.array([r["intervalo_95"] for r in informes]),
            "replicas_delta": np.array([r["replicas"] for r in informes]),
            "cobertura_sin_datos": np.stack([dp["sin_datos"][ids].mean(axis=(1, 2)),
                                             q["sin_datos"].mean(axis=(1, 2))], axis=1),
            "indices": q["indices"].copy(), "idx_original": q["idx_original"].copy(),
            "indices_politicas_dp": ids.copy(), "conjunto": "val", "pareo_verificado": True,
            "n_replicas": n_replicas, "semilla_bootstrap": semilla,
            "definicion_delta": "retorno_DP - retorno_Q; positivo favorece a DP; sin umbral",
            "tipo_intervalo": "percentil puntual 95%, preguntas pareadas, politicas fijas"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banco", type=Path, default=Path("bank.npz"))
    p.add_argument("--dp", type=Path, default=Path("results/dp_val.npz"))
    p.add_argument("--entrenamiento", type=Path, default=Path("results/qlearning_train.npz"))
    p.add_argument("--salida", type=Path, default=Path("results/qlearning_val.npz"))
    p.add_argument("--comparacion", type=Path, default=Path("results/qlearning_dp_val.npz"))
    args = p.parse_args()
    destinos = [args.salida, args.comparacion, args.comparacion.with_suffix(".csv")]
    if len(set(r.resolve() for r in destinos)) != 3 or any(r.exists() for r in destinos):
        p.error("Se requieren tres salidas nuevas y distintas; no se sobrescriben archivos.")
    fuentes = {"banco": args.banco, "dp": args.dp, "entrenamiento": args.entrenamiento}
    hashes = {k: huella(r) for k, r in fuentes.items()}
    entrenamiento = cargar_resultados(args.entrenamiento)
    for nombre in ("banco", "dp"):
        if hashes[nombre] != entrenamiento[nombre + "_sha256"].item():
            raise ValueError(f"Cambió {nombre} desde el entrenamiento.")
    seleccion = Path(entrenamiento["seleccion_ruta"].item())
    if huella(seleccion) != entrenamiento["seleccion_sha256"].item():
        raise ValueError("Cambió la selección que fijó los lambda de entrenamiento.")
    fuentes["seleccion"] = seleccion
    hashes["seleccion"] = huella(seleccion)
    dp = cargar_resultados(args.dp)
    # Carga únicamente etiquetas y particiones necesarias para validación.
    with np.load(args.banco, allow_pickle=False) as archivo:
        banco = {k: archivo[k] for k in ("answers", "ref", "correcta", "idx_train", "idx_val",
                                         "idx_original", "modelo", "dataset", "semillas", "semilla_division")}
    q = evaluar_guardadas(banco, dp, entrenamiento)
    comparacion = comparar_retornos(dp, q)
    procedencia = {"creada_utc": datetime.now(timezone.utc).isoformat()}
    for nombre, ruta in fuentes.items():
        if huella(ruta) != hashes[nombre]:
            raise RuntimeError(f"Cambió una fuente: {nombre}.")
        procedencia[nombre + "_ruta"], procedencia[nombre + "_sha256"] = str(ruta.resolve()), hashes[nombre]
    for ruta, contenido in ((args.salida, q), (args.comparacion, comparacion)):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open("xb") as archivo:
            np.savez_compressed(archivo, **contenido, **procedencia)
    with destinos[2].open("x", newline="") as archivo:
        writer = csv.writer(archivo, lineterminator="\n")
        writer.writerow(["lambda", "costo_dp", "costo_q", "desacuerdo_dp", "desacuerdo_q",
                         "retorno_dp", "retorno_q", "delta_retorno", "ic95_inferior", "ic95_superior",
                         "respaldo_dp", "respaldo_q"])
        for i, costo in enumerate(comparacion["lambda"]):
            fila = [costo, *comparacion["costos"][i], *comparacion["desacuerdos"][i],
                    *comparacion["retornos"][i], comparacion["delta"][i], *comparacion["intervalos_95"][i],
                    *comparacion["cobertura_sin_datos"][i]]
            writer.writerow(fila)
            print(" | ".join(f"{v:.9f}" for v in fila))
    print(f"Pareo verificado: {len(q['indices'])} preguntas × {q['n_secuencias'].item()} secuencias; {len(q['parametro'])} políticas.")
    for ruta in destinos:
        print(f"Guardado: {ruta}")


if __name__ == "__main__":
    main()
