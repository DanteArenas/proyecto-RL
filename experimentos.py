"""Coordinación de los experimentos de políticas de parada.

Flujo: cargar bank.npz, preparar una sola colección de secuencias y
trayectorias de validación, evaluar las 103 configuraciones de baselines y
guardar sus resultados con los parámetros necesarios para reproducirlos.

Durante el desarrollo se usa exclusivamente validación. Este flujo no evalúa
prueba ni selecciona políticas usando sus resultados.

Uso desde proyecto-RL, con el entorno activado: python experimentos.py
Para DP sobre las secuencias guardadas: python experimentos.py --metodo dp
"""

import argparse
from pathlib import Path

import numpy as np

from baselines import (
    NMAX, PRESUPUESTOS_SC, MARGENES, UMBRALES_ASC,
    politica_sc, politica_margen, politica_asc,
)
from sim import SEMILLAS, cargar_banco, generar_secuencias, trayectorias, evaluar
from dp import CAMPOS_BASE, CAMPOS_N3, estimar_modelo, resolver_dp, politica_dp
from analisis import cargar_resultados, verificar_pareados


LAMBDAS_DP = np.logspace(-4, 0, 20)


def preparar_validacion(banco, n_secuencias=100):
    """Prepara índices, secuencias y estados compartidos de validación.

    Usa banco['idx_val'], SEMILLAS['val'] de sim.py y NMAX de baselines.py.
    Devuelve (indices, secuencias, estados), conservando el mismo orden de
    preguntas. Se llama una sola vez para compartir las muestras entre políticas.
    """
    # Seleccionamos únicamente validación. Copiar los índices evita que quien
    # use el resultado modifique accidentalmente la división guardada en banco.
    indices = banco["idx_val"].copy()

    # Todas las políticas recibirán estas mismas muestras con reemplazo.
    # El horizonte y la semilla provienen de las constantes del experimento.
    secuencias = generar_secuencias(
        banco, indices, n_secuencias=n_secuencias,
        nmax=NMAX, semilla=SEMILLAS["val"],
    )

    # Precalculamos los estados una sola vez, en lugar de recorrer las
    # secuencias de nuevo cada vez que cambia una política o su parámetro.
    estados = trayectorias(secuencias)
    return indices, secuencias, estados


def evaluar_baselines(banco, indices, estados):
    """Evalúa las tres familias sobre las mismas trayectorias de horizonte NMAX.

    Recorre PRESUPUESTOS_SC, MARGENES y UMBRALES_ASC de baselines.py.
    Devuelve una lista de diccionarios con claves familia, parametro, N,
    acuerdo y acierto. Los tres últimos son arreglos [preguntas, secuencias].

    Conserva las 103 configuraciones, aunque algunas coincidan o resulten
    dominadas. La selección de la frontera de Pareto se hará después.
    """
    if estados.ndim != 4 or estados.shape[2] != NMAX:
        raise ValueError(f"Las grillas requieren trayectorias con horizonte {NMAX}.")

    familias = (
        ("sc", politica_sc, PRESUPUESTOS_SC),
        ("margen", politica_margen, MARGENES),
        ("asc", politica_asc, UMBRALES_ASC),
    )
    resultados = []
    for familia, politica, grilla in familias:
        for parametro in grilla:
            # Se reutilizan los mismos estados; no hay nuevo muestreo por
            # política ni parámetro, conservando la comparación pareada.
            paradas = politica(estados, parametro)
            metricas = evaluar(banco, indices, estados, paradas)

            # Guardamos los arreglos completos, sin promediar ni eliminar
            # configuraciones. Servirán para bootstrap y análisis posteriores.
            # item() convierte el escalar de NumPy en un int o float de Python.
            resultados.append({
                "familia": familia,
                "parametro": parametro.item(),
                **metricas,
            })

    return resultados


def evaluar_dp(banco, indices, estados, lambdas=LAMBDAS_DP,
               campos=CAMPOS_BASE, n_secuencias_train=200):
    """Estima una vez en entrenamiento y evalúa cada lambda en validación.

    Reutiliza estados sin generar nuevas secuencias de evaluación. Conserva
    métricas, respaldo en la parada efectiva y las tablas de cada solución
    para recuperar las políticas sin volver a entrenar. No usa prueba.
    """
    if not np.array_equal(indices, banco["idx_val"]):
        raise ValueError("evaluar_dp requiere los índices de validación del banco.")
    if estados.ndim != 4 or estados.shape[2] != NMAX:
        raise ValueError(f"Las trayectorias deben tener horizonte {NMAX}.")
    lambdas = np.asarray(lambdas, dtype=float)
    if (lambdas.ndim != 1 or lambdas.size == 0 or not np.isfinite(lambdas).all()
            or (lambdas < 0).any() or len(np.unique(lambdas)) != len(lambdas)):
        raise ValueError("lambdas debe ser un vector no vacío de costos finitos, distintos y no negativos.")

    # El modelo es independiente de lambda: no repetimos su estimación.
    modelo = estimar_modelo(banco, campos=campos, n_secuencias=n_secuencias_train)
    claves = sorted(modelo["visitas"], key=lambda s: (s[-1], s))
    estados_modelo = np.array(claves, dtype=np.int32)
    familia = "dp" if modelo["campos"] == CAMPOS_BASE else "dp_n3"
    resultados = []
    for costo in lambdas:
        solucion = resolver_dp(modelo, costo)
        paradas, sin_datos = politica_dp(estados, solucion)
        metricas = evaluar(banco, indices, estados, paradas)
        # Solo cuenta el respaldo de la parada efectiva; posiciones posteriores
        # y cierres obligatorios al horizonte no son decisiones por falta de datos.
        respaldo = np.take_along_axis(
            sin_datos, (metricas["N"] - 1)[..., None], axis=-1
        )[..., 0]
        resultados.append({
            "familia": familia, "parametro": float(costo), **metricas,
            "sin_datos": respaldo,
            "valor_inicial": solucion["valor_inicial"],
            "campos_estado": np.array(modelo["campos"]),
            "estados_modelo": estados_modelo,
            "acciones_modelo": np.array([solucion["acciones"][s] for s in claves]),
            "valores_modelo": np.array([solucion["valores"][s] for s in claves]),
            "indices_train": modelo["indices_train"],
            "n_secuencias_train": modelo["n_secuencias"],
            "semilla_modelo": modelo["semilla_muestreo"],
        })
    return resultados


def guardar_resultados(banco, indices, secuencias, resultados,
                       ruta="results/baselines_val.npz"):
    """Guarda los resultados de validar las baselines y devuelve la ruta del NPZ.

    Recibe las secuencias de preparar_validacion y los registros devueltos por
    evaluar_baselines. N, acuerdo y acierto se guardan con forma
    [configuraciones, preguntas, secuencias], en el orden de familia y parametro.

    Los parámetros comparten un vector float64: para SC y margen representan
    enteros; para ASC son umbrales de confianza. El archivo incluye índices,
    secuencias y metadatos, y se carga con np.load(..., allow_pickle=False).
    Si la ruta ya existe, se reemplaza su contenido.
    """
    if not resultados:
        raise ValueError("No hay resultados para guardar.")
    if not np.array_equal(indices, banco["idx_val"]):
        raise ValueError("Los índices deben corresponder a la validación del banco.")
    if secuencias.ndim != 3 or secuencias.shape[0] != len(indices):
        raise ValueError("secuencias debe tener forma [preguntas, secuencias, nmax].")
    if secuencias.shape[1] == 0 or secuencias.shape[2] != NMAX:
        raise ValueError(f"Se requiere al menos una secuencia y horizonte {NMAX}.")

    # El primer eje conserva todas las configuraciones, incluidas las dominadas
    # y las equivalentes. No promediamos: el bootstrap necesitará cada pregunta.
    metricas = {}
    for campo in ("N", "acuerdo", "acierto"):
        arreglos = [r[campo] for r in resultados]
        if any(a.shape != secuencias.shape[:2] for a in arreglos):
            raise ValueError(f"Cada arreglo {campo} debe tener forma [preguntas, secuencias].")
        metricas[campo] = np.stack(arreglos)

    # Las baselines conservan su formato. Para DP añadimos cobertura, valores
    # predichos y tablas de política sin serializar diccionarios con pickle.
    campos_dp = ("sin_datos", "valor_inicial", "campos_estado", "estados_modelo",
                 "acciones_modelo", "valores_modelo", "indices_train",
                 "n_secuencias_train", "semilla_modelo")
    for campo in campos_dp:
        presentes = [campo in r for r in resultados]
        if any(presentes):
            if not all(presentes):
                raise ValueError(f"El campo opcional {campo} debe estar en todos los registros.")
            metricas[campo] = np.stack([r[campo] for r in resultados])

    salida = Path(ruta)
    if salida.suffix != ".npz":
        raise ValueError("La ruta de salida debe terminar en .npz.")
    salida.parent.mkdir(parents=True, exist_ok=True)

    # Usamos vectores numéricos y de texto, en lugar de guardar la lista de
    # diccionarios como objetos Python. Así no hace falta habilitar pickle.
    np.savez_compressed(
        salida,
        familia=np.array([r["familia"] for r in resultados], dtype=str),
        parametro=np.array([r["parametro"] for r in resultados], dtype=np.float64),
        **metricas,
        indices=indices,
        idx_original=banco["idx_original"][indices],
        secuencias=secuencias,
        conjunto="val",
        modelo=banco["modelo"],
        dataset=banco["dataset"],
        semillas=banco["semillas"],
        semilla_division=banco["semilla_division"],
        semilla_muestreo=SEMILLAS["val"],
        nmax=secuencias.shape[2],
        n_secuencias=secuencias.shape[1],
        muestras_banco=banco["answers"].shape[1],
        con_reemplazo=True,
    )
    return salida


def main():
    """Coordina carga, preparación, evaluación y guardado de validación."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banco", type=Path, default=Path("bank.npz"),
                        help="banco preparado por data.py")
    parser.add_argument("--metodo", choices=("baselines", "dp"), default="baselines")
    parser.add_argument("--salida", type=Path,
                        help="NPZ de resultados; se reemplaza si ya existe")
    parser.add_argument("--baselines", type=Path, default=Path("results/baselines_val.npz"),
                        help="resultados que contienen las secuencias compartidas para DP")
    parser.add_argument("--estado-dp", choices=("base", "n3"), default="base")
    parser.add_argument("--n-secuencias-train", type=int, default=200)
    parser.add_argument("--n-secuencias", type=int, default=100,
                        help="secuencias por pregunta (100 en el experimento)")
    args = parser.parse_args()
    if args.salida is None:
        nombre = "baselines" if args.metodo == "baselines" else ("dp" if args.estado_dp == "base" else "dp_n3")
        args.salida = Path(f"results/{nombre}_val.npz")
    if args.n_secuencias <= 0:
        parser.error("--n-secuencias debe ser positivo.")
    if args.salida.suffix != ".npz":
        parser.error("--salida debe terminar en .npz.")
    if args.metodo == "dp" and args.salida.resolve() == args.baselines.resolve():
        parser.error("La salida DP no puede sobrescribir el archivo de baselines.")
    if args.n_secuencias_train <= 0:
        parser.error("--n-secuencias-train debe ser positivo.")

    print(f"Cargando banco: {args.banco}", flush=True)
    banco = cargar_banco(args.banco)

    if args.metodo == "dp":
        referencia = cargar_resultados(args.baselines)
        verificar_pareados(referencia, referencia)
        if (referencia["conjunto"].item() != "val"
                or not np.array_equal(referencia["indices"], banco["idx_val"])):
            parser.error("Las baselines deben corresponder a la validación del banco.")
        for campo in ("modelo", "dataset", "semillas", "semilla_division"):
            if not np.array_equal(referencia[campo], banco[campo]):
                parser.error(f"Las baselines no corresponden al banco en {campo}.")
        if (referencia["semilla_muestreo"].item() != SEMILLAS["val"]
                or referencia["nmax"].item() != NMAX
                or referencia["muestras_banco"].item() != banco["answers"].shape[1]
                or not referencia["con_reemplazo"].item()
                or not np.array_equal(referencia["idx_original"], banco["idx_original"][banco["idx_val"]])):
            parser.error("La configuración de muestreo o las preguntas originales no coinciden.")
        secuencias = referencia["secuencias"]
        indices = referencia["indices"]
        if args.n_secuencias != secuencias.shape[1]:
            parser.error("--n-secuencias debe coincidir con el archivo de baselines.")
        esperadas = generar_secuencias(
            banco, indices, n_secuencias=args.n_secuencias, nmax=NMAX, semilla=SEMILLAS["val"]
        )
        if not np.array_equal(secuencias, esperadas):
            parser.error("Las secuencias guardadas no coinciden con el banco y la semilla de validación.")
        print("Reutilizando las secuencias de validación de las baselines...", flush=True)
        estados = trayectorias(secuencias)
        campos = CAMPOS_BASE if args.estado_dp == "base" else CAMPOS_N3
        print("Estimando el modelo y evaluando 20 valores de lambda...", flush=True)
        resultados = evaluar_dp(banco, indices, estados, campos=campos,
                                n_secuencias_train=args.n_secuencias_train)
        salida = guardar_resultados(banco, indices, secuencias, resultados, args.salida)
        verificar_pareados(referencia, cargar_resultados(salida))
        print(f"Guardadas {len(resultados)} políticas DP pareadas en {salida}")
        print(f"Cobertura de costo en validación: {min(r['N'].mean() for r in resultados):.4f} "
              f"a {max(r['N'].mean() for r in resultados):.4f} muestras")
        return

    # Preparamos únicamente validación. Las funciones siguientes reutilizan
    # sus índices y trayectorias; este flujo no accede a los índices de prueba.
    print(f"Preparando validación con semilla {SEMILLAS['val']}...", flush=True)
    indices, secuencias, estados = preparar_validacion(banco, args.n_secuencias)
    print(f"{len(indices)} preguntas × {args.n_secuencias} secuencias × {NMAX} muestras",
          flush=True)

    print("Evaluando las grillas de SC, margen y ASC...", flush=True)
    resultados = evaluar_baselines(banco, indices, estados)
    salida = guardar_resultados(banco, indices, secuencias, resultados, args.salida)
    print(f"Guardadas {len(resultados)} configuraciones en {salida}")


if __name__ == "__main__":
    main()
