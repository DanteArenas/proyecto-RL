"""Coordinación de los experimentos de políticas de parada.

Flujo previsto: cargar bank.npz, preparar una sola colección de secuencias y
trayectorias de validación, evaluar las 103 configuraciones de baselines y
guardar sus resultados con los parámetros necesarios para reproducirlos.

Durante el desarrollo se usa exclusivamente validación. Este flujo no evalúa
prueba ni selecciona políticas usando sus resultados.

Este archivo contiene solo el esqueleto; las funciones aún no están implementadas.
"""


def preparar_validacion(banco, n_secuencias=100):
    """Preparará índices, secuencias y estados de validación.

    Usará banco['idx_val'], SEMILLAS['val'] de sim.py y NMAX de baselines.py.
    Devolverá (indices, secuencias, estados), conservando el mismo orden de
    preguntas. Se llama una sola vez para compartir las muestras entre políticas.
    """
    raise NotImplementedError("Pendiente preparar las secuencias de validación.")


def evaluar_baselines(banco, indices, estados):
    """Evaluará las tres familias sobre las mismas trayectorias.

    Recorrerá PRESUPUESTOS_SC, MARGENES y UMBRALES_ASC de baselines.py.
    Para cada configuración obtendrá la máscara y llamará a sim.evaluar.
    Devolverá una lista de registros con familia, parámetro y los arreglos
    N, acuerdo y acierto [preguntas, secuencias].

    Conservará las 103 configuraciones, aunque algunas coincidan o resulten
    dominadas. La selección de la frontera de Pareto se hará después.
    """
    raise NotImplementedError("Pendiente evaluar las grillas de baselines.")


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
