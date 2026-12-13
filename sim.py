"""Simulador de muestreo: carga del banco de respuestas de data.py."""

from collections import Counter

import numpy as np


# Semillas de muestreo por conjunto; no son la semilla de división de data.py.
# Todas las políticas de un mismo conjunto deben reutilizar sus secuencias.
SEMILLAS = {"val": 1, "test": 2, "train_dp": 3, "train_eval": 4, "qlearning": 5}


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


def trajectory(seq):
    """Devuelve una lista de observaciones, una después de cada muestra.

    `seq` contiene IDs de respuestas de una sola pregunta; -1 indica inválida.
    Cada observación tiene n, n1, n2, n3, k y lider. No incluye la referencia
    ni la respuesta correcta, porque esas etiquetas no son entradas del agente.
    Una secuencia vacía devuelve una lista vacía.
    """
    conteo = Counter()
    lider, n_lider = -1, 0
    observaciones = []

    # n cuenta todas las muestras recibidas, incluidas las inválidas.
    for n, respuesta in enumerate(seq, start=1):
        respuesta = int(respuesta)
        if respuesta != -1:
            conteo[respuesta] += 1

            # La líder cambia solo si otra respuesta la supera estrictamente.
            # Ante empate permanece la que llegó primero a ese conteo, igual
            # que al calcular la referencia en data.py.
            if conteo[respuesta] > n_lider:
                lider, n_lider = respuesta, conteo[respuesta]

        # Ordenamos solo los conteos, sin usar este orden para desempatar IDs.
        # Completamos con ceros si todavía hay menos de tres respuestas válidas
        # distintas. Si todas fueron inválidas, la líder sigue siendo -1.
        mayores = sorted(conteo.values(), reverse=True) + [0, 0, 0]

        # Un diccionario nuevo en cada paso conserva la historia: actualizar
        # los conteos después no modifica las observaciones ya registradas.
        observaciones.append({
            "n": n,
            "n1": mayores[0],
            "n2": mayores[1],
            "n3": mayores[2],
            "k": len(conteo),
            "lider": lider,
        })

    return observaciones


CAMPOS = ("n1", "n2", "n3", "k", "n", "lider")


def trayectorias(secuencias):
    """Estados de todas las secuencias: [preguntas, secuencias, nmax, campos].

    El último eje sigue el orden de CAMPOS, por ejemplo [..., 0] es n1.
    """
    preguntas, n_sec, nmax = secuencias.shape
    salida = np.zeros((preguntas, n_sec, nmax, len(CAMPOS)), dtype=np.int32)

    # Calculamos los estados una vez con la misma regla que trajectory.
    # Después todas las políticas pueden reutilizar este arreglo.
    for q in range(preguntas):
        for s in range(n_sec):
            for t, obs in enumerate(trajectory(secuencias[q, s])):
                salida[q, s, t] = [obs[c] for c in CAMPOS]
    return salida


def evaluar(banco, indices, estados, paradas):
    """Evalúa una política sobre trayectorias ya calculadas.

    `estados` viene de trayectorias y debe corresponder a las preguntas de
    `indices`, en el mismo orden. `paradas` es una máscara booleana con forma
    [preguntas, secuencias, nmax]: True significa que la política quiere parar.
    El largo de las trayectorias fija el horizonte (16 en el experimento).

    Devuelve N, acuerdo y acierto, cada uno con forma [preguntas, secuencias].
    Las etiquetas del banco se usan aquí para medir resultados, no para decidir.
    """
    paradas = np.asarray(paradas)
    if estados.ndim != 4 or estados.shape[-1] != len(CAMPOS):
        raise ValueError("estados debe tener forma [preguntas, secuencias, nmax, campos].")
    if estados.shape[2] == 0:
        raise ValueError("Las trayectorias deben contener al menos una muestra.")
    if paradas.shape != estados.shape[:-1]:
        raise ValueError("paradas debe tener forma [preguntas, secuencias, nmax].")
    if paradas.dtype != np.bool_:
        raise TypeError("paradas debe ser una máscara booleana.")

    respuestas = banco["answers"][indices]
    correcta = banco["correcta"][indices]
    referencias = banco["ref"][indices]
    if len(referencias) != estados.shape[0]:
        raise ValueError("indices y estados deben contener la misma cantidad de preguntas.")

    lideres = estados[..., CAMPOS.index("lider")]

    # No se permite parar sin líder válida. La operación crea una máscara nueva
    # para no modificar las decisiones originales de la política.
    paradas_validas = paradas & (lideres != -1)
    # Siempre terminamos en el horizonte, incluso si todas fueron inválidas.
    # Así argmax nunca recibe una secuencia sin ninguna parada.
    paradas_validas[..., -1] = True

    # En una máscara booleana, argmax devuelve el primer True. Los índices
    # comienzan en cero: detenerse en el índice 0 cuesta una muestra.
    primera_parada = np.argmax(paradas_validas, axis=-1)
    lider_final = np.take_along_axis(
        lideres, primera_parada[..., None], axis=-1
    )[..., 0]
    N = (primera_parada + 1).astype(np.int32)
    hay_lider = lider_final != -1

    acuerdo = hay_lider & (lider_final == referencias[:, None])

    # Los IDs son locales a cada pregunta. Consultamos el indicador de acierto
    # guardado en el banco para ese ID, respetando la tolerancia de data.py.
    # Una líder inválida siempre produce False, aunque el banco contenga -1.
    acierto = hay_lider & np.any(
        (lider_final[..., None] == respuestas[:, None, :])
        & correcta[:, None, :],
        axis=-1,
    )

    return {"N": N, "acuerdo": acuerdo, "acierto": acierto}


if __name__ == "__main__":
    banco = cargar_banco()
    preguntas, muestras = banco["answers"].shape
    print(f"Banco cargado: {preguntas} preguntas × {muestras} muestras")
