"""Coordinación de los experimentos de políticas de parada.

Flujo previsto: cargar bank.npz, preparar una sola colección de secuencias y
trayectorias de validación, evaluar las 103 configuraciones de baselines y
guardar sus resultados con los parámetros necesarios para reproducirlos.

Durante el desarrollo se usa exclusivamente validación. Este flujo no evalúa
prueba ni selecciona políticas usando sus resultados.

La preparación y evaluación de validación están implementadas; guardado y
coordinación principal todavía están pendientes.
"""

from baselines import (
    NMAX, PRESUPUESTOS_SC, MARGENES, UMBRALES_ASC,
    politica_sc, politica_margen, politica_asc,
)
from sim import SEMILLAS, generar_secuencias, trayectorias, evaluar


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


def guardar_resultados(banco, indices, secuencias, resultados,
                       ruta="results/baselines_val.npz"):
    """Guardará resultados y configuración para analizarlos sin repetir el muestreo.

    Incluirá familia y parámetro de cada política, sus arreglos N, acuerdo y
    acierto, los índices de preguntas y las secuencias compartidas. Guardará
    también modelo, dataset, semillas de generación, división y muestreo,
    horizonte y cantidad de secuencias para identificar el experimento.

    El formato utilizará arreglos de NumPy sin objetos ni necesidad de pickle.
    """
    raise NotImplementedError("Pendiente guardar resultados y metadatos.")


def main():
    """Coordinará carga, preparación, evaluación y guardado, en ese orden."""
    # Aquí se conectarán las funciones anteriores cuando estén implementadas.
    raise NotImplementedError("El coordinador de experimentos todavía es un esqueleto.")


if __name__ == "__main__":
    main()
