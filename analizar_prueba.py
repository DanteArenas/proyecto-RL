"""Aplica las selecciones de validación a prueba, sin recalibrar nada.

Uso: python analizar_prueba.py
No genera gráficos ni reevalúa políticas. Los costos observados pueden diferir
del presupuesto nominal: los pesos son los fijados en validación.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, cargar_seleccion, verificar_pareados, bootstrap_pareado
from comparar_h2 import veredictos_h2


def aplicar_congeladas(resultados, selecciones):
    """Devuelve métricas de mezclas [familias, presupuestos] y por pregunta.

    Los índices siguen siendo locales al archivo de cada grupo. No se consultan
    costos ni etiquetas de prueba para elegir políticas o pesos.
    """
    grupos = ("baselines", "dp", "dp_n3")
    referencia = resultados["baselines"]
    for grupo in grupos:
        r, s = resultados[grupo], selecciones[grupo]
        verificar_pareados(referencia, r)
        if r["conjunto"].item() != "test" or s["conjunto"].item() != "val":
            raise ValueError("Se requieren resultados de prueba y selecciones de validación.")
        for campo in ("familia", "parametro"):
            if not np.array_equal(r[campo], s[campo]):
                raise ValueError(f"Las políticas de {grupo} cambiaron en {campo}.")

    familias = np.array(["sc", "margen", "asc", "dp", "dp_n3"])
    origen = np.array(["baselines"] * 3 + ["dp", "dp_n3"])
    presupuestos = np.array([2., 4., 8.])
    forma = (len(familias), len(presupuestos))
    q = len(referencia["indices"])
    valores_q = {k: np.full((*forma, q), np.nan) for k in ("costos", "desacuerdos", "aciertos")}
    indices = np.full((*forma, 2), -1, dtype=np.int64)
    pesos = np.full((*forma, 2), np.nan)
    cubierto = np.zeros(forma, dtype=bool)
    for f, (familia, grupo) in enumerate(zip(familias, origen)):
        r, s = resultados[grupo], selecciones[grupo]
        posicion_f = np.flatnonzero(s["familias"] == familia)
        if len(posicion_f) != 1:
            raise ValueError(f"Falta la selección congelada de {familia}.")
        sf = int(posicion_f[0])
        # Primero promediamos las secuencias de cada pregunta. La combinación
        # lineal con pesos fijos se aplica sin buscar un presupuesto en prueba.
        crudos = {"costos": r["N"].mean(axis=2),
                  "desacuerdos": 1 - r["acuerdo"].mean(axis=2),
                  "aciertos": r["acierto"].mean(axis=2)}
        for b, presupuesto in enumerate(presupuestos):
            posicion_b = np.flatnonzero(s["presupuestos"] == presupuesto)
            if len(posicion_b) != 1:
                raise ValueError(f"Falta el presupuesto {presupuesto} en validación.")
            sb = int(posicion_b[0])
            if not s["cubierto"][sf, sb]:
                continue  # La cobertura es la de validación, nunca se reevalúa.
            idx = s["indices_interpolacion"][sf, sb]
            w = s["pesos_interpolacion"][sf, sb]
            if (r["familia"][idx] != familia).any():
                raise ValueError("Los índices congelados apuntan a otra familia.")
            indices[f, b], pesos[f, b], cubierto[f, b] = idx, w, True
            for clave in valores_q:
                valores_q[clave][f, b] = w @ crudos[clave][idx]
    salida = {"familias": familias, "grupo_origen": origen, "presupuestos": presupuestos,
              "cubierto": cubierto, "indices_politicas": indices, "pesos": pesos,
              "indices": referencia["indices"], "idx_original": referencia["idx_original"],
              "conjunto": "test"}
    for clave, valores in valores_q.items():
        salida[clave] = valores.mean(axis=-1)
        salida[clave + "_por_pregunta"] = valores
    return salida


def calcular_factores(mezclas, n_replicas=2000, semilla=0):
    """H1/H2: IC puntuales pareados del 95 %, condicionales a pesos fijos."""
    forma = (2, len(mezclas["presupuestos"]))
    delta = np.full(forma, np.nan)
    intervalos = np.full((*forma, 2), np.nan)
    replicas = np.full((*forma, n_replicas), np.nan)
    delta_q = np.full((*forma, len(mezclas["indices"])), np.nan)
    veredicto = np.full(forma, "sin_cobertura", dtype="U40")
    cubierto = np.zeros(forma, dtype=bool)
    for h, (a, b) in enumerate((("asc", "dp"), ("dp", "dp_n3"))):
        fa = int(np.flatnonzero(mezclas["familias"] == a)[0])
        fb = int(np.flatnonzero(mezclas["familias"] == b)[0])
        for p in range(forma[1]):
            if not (mezclas["cubierto"][fa, p] and mezclas["cubierto"][fb, p]):
                continue
            cubierto[h, p] = True
            valores = mezclas["desacuerdos_por_pregunta"][[fa, fb], p, :]
            # Ponderar antes de remuestrear equivale a usar los mismos pesos
            # en cada réplica. Las dos filas reciben idénticos índices de preguntas.
            informe = bootstrap_pareado(valores, lambda x: float((x[0] - x[1]).mean()),
                                         n_replicas=n_replicas, semilla=semilla)
            delta[h, p] = informe["estimacion"]
            intervalos[h, p] = informe["intervalo_95"]
            replicas[h, p] = informe["replicas"]
            delta_q[h, p] = valores[0] - valores[1]
            lo, hi = informe["intervalo_95"]
            if h == 0:
                veredicto[h, p] = "DP mejora" if lo > 0 else "ASC mejora" if hi < 0 else "inconclusa"
            else:
                veredicto[h, p] = veredictos_h2([[lo, hi]])[0]
    return {"hipotesis": np.array(["H1", "H2"]), "presupuestos": mezclas["presupuestos"],
            "delta": delta, "intervalos_95": intervalos, "veredicto": veredicto,
            "replicas_delta": replicas, "delta_por_pregunta": delta_q, "cubierto": cubierto,
            "n_replicas": n_replicas, "semilla_bootstrap": semilla, "umbral_h2": .01,
            "definiciones_delta": np.array(["desacuerdo_ASC - desacuerdo_DP", "desacuerdo_DP - desacuerdo_n3"]),
            "tipo_intervalo": "percentil puntual 95%, condicional a seleccion de validacion fija",
            "indices": mezclas["indices"], "idx_original": mezclas["idx_original"], "conjunto": "test"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--carpeta", type=Path, default=Path("results/prueba"))
    args = p.parse_args()
    destinos = [args.carpeta / f'{nombre}.{ext}' for nombre in ("mezclas_test", "factores_test") for ext in ("npz", "csv")]
    if any(r.exists() for r in destinos):
        p.error("Las cuatro salidas deben ser nuevas; no se sobrescriben resultados.")
    pre = json.loads((args.carpeta / "preflight.json").read_text())
    fin = json.loads((args.carpeta / "finalizacion.json").read_text())
    fuentes = {**pre["entradas"]}
    for ruta, sha in fin["salidas"].items():
        fuentes[Path(ruta).stem] = {"ruta": ruta, "sha256": sha}
    for entrada in fuentes.values():
        if hashlib.sha256(Path(entrada["ruta"]).read_bytes()).hexdigest() != entrada["sha256"]:
            raise ValueError(f"Cambió una fuente: {entrada['ruta']}")
    resultados, selecciones = {}, {}
    for grupo in ("baselines", "dp", "dp_n3"):
        resultados[grupo] = cargar_resultados(fuentes[grupo + "_test"]["ruta"])
        selecciones[grupo] = cargar_seleccion(fuentes[grupo + "_seleccion"]["ruta"])
        if resultados[grupo][grupo + "_seleccion_sha256"].item() != fuentes[grupo + "_seleccion"]["sha256"]:
            raise ValueError("Los resultados de prueba no corresponden a la selección congelada.")
    mezclas = aplicar_congeladas(resultados, selecciones)
    factores = calcular_factores(mezclas)
    procedencia = {"fuentes_json": json.dumps(fuentes, sort_keys=True), "creada_utc": datetime.now(timezone.utc).isoformat(),
                   "preflight_sha256": hashlib.sha256((args.carpeta / "preflight.json").read_bytes()).hexdigest(),
                   "finalizacion_sha256": hashlib.sha256((args.carpeta / "finalizacion.json").read_bytes()).hexdigest()}
    for entrada in fuentes.values():
        if hashlib.sha256(Path(entrada["ruta"]).read_bytes()).hexdigest() != entrada["sha256"]:
            raise RuntimeError("Cambió una fuente durante el análisis.")
    for nombre, contenido in (("mezclas_test", mezclas), ("factores_test", factores)):
        with (args.carpeta / f'{nombre}.npz').open("xb") as f:
            np.savez_compressed(f, **contenido, **procedencia)
    with (args.carpeta / "mezclas_test.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["familia", "presupuesto_nominal", "costo_observado", "desacuerdo", "acierto_gsm8k"])
        for familia, nombre in enumerate(mezclas["familias"]):
            for b, presupuesto in enumerate(mezclas["presupuestos"]):
                fila = [nombre, presupuesto, *(mezclas[k][familia, b] for k in ("costos", "desacuerdos", "aciertos"))]
                writer.writerow(fila)
                print(f"{nombre} N={presupuesto:g}: costo={fila[2]:.6f}, desacuerdo={fila[3]:.6%}, acierto={fila[4]:.6%}")
    with (args.carpeta / "factores_test.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["hipotesis", "presupuesto_nominal", "delta_pp", "ic95_inferior_pp", "ic95_superior_pp", "veredicto"])
        for h, hipotesis in enumerate(factores["hipotesis"]):
            for b, presupuesto in enumerate(factores["presupuestos"]):
                fila = [hipotesis, presupuesto, factores["delta"][h,b]*100,
                        *(factores["intervalos_95"][h,b]*100), factores["veredicto"][h,b]]
                writer.writerow(fila)
                print(f"{hipotesis} N={presupuesto:g}: delta={fila[2]:+.6f} pp, IC95=[{fila[3]:+.6f}, {fila[4]:+.6f}] pp, {fila[5]}")


if __name__ == "__main__":
    main()
