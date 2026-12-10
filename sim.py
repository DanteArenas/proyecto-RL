"""Simulador de muestreo: carga del banco de respuestas de data.py."""

import numpy as np


def cargar_banco(ruta="bank.npz"):
    """Carga los arreglos del banco en un diccionario y cierra el archivo."""
    with np.load(ruta, allow_pickle=False) as archivo:
        return {nombre: archivo[nombre] for nombre in archivo.files}


def generar_secuencias(banco, indices, n_secuencias=100, nmax=16, semilla=0):
    """Devuelve IDs de respuestas con forma [preguntas, secuencias, muestras].

    `indices` selecciona las preguntas del banco (por ejemplo, idx_val).
    La fila i del resultado corresponde a la pregunta indices[i].
    """
    if n_secuencias <= 0 or nmax <= 0:
        raise ValueError("n_secuencias y nmax deben ser positivos.")

    respuestas = banco["answers"][indices]
    preguntas, muestras_banco = respuestas.shape

    # Un generador local con semilla fija permite reproducir las secuencias
    # sin modificar el estado aleatorio de otras partes del proyecto.
    rng = np.random.default_rng(semilla)

    # Muestreamos posiciones uniformemente y con reemplazo: una misma posición
    # del banco puede aparecer varias veces, incluso dentro de una secuencia.
    posiciones = rng.integers(
        muestras_banco, size=(preguntas, n_secuencias, nmax)
    )

    # Cada pregunta usa exclusivamente su propio banco. No filtramos los IDs -1:
    # las respuestas inválidas también deben consumir muestras en la simulación.
    filas = np.arange(preguntas)[:, None, None]
    return respuestas[filas, posiciones]


if __name__ == "__main__":
    banco = cargar_banco()
    preguntas, muestras = banco["answers"].shape
    print(f"Banco cargado: {preguntas} preguntas × {muestras} muestras")
