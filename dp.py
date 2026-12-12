"""Modelo agregado y programación dinámica para políticas de parada.

La representación y la estimación del modelo están implementadas.
La recurrencia y la conversión a política todavía son un esqueleto.
La DP resolverá exactamente el modelo estimado, no el problema original:
el estado agregado no tiene garantizada la propiedad de Markov.
"""

from collections.abc import Mapping
from collections import Counter, defaultdict
from numbers import Integral

import numpy as np

from baselines import NMAX
from sim import CAMPOS, SEMILLAS, generar_secuencias, trajectory


CAMPOS_BASE = ("n1", "n2", "n")
CAMPOS_N3 = ("n1", "n2", "n3", "n")


def clave_estado(obs, campos=CAMPOS_BASE):
    """Convierte una observación en una tupla de enteros para las tablas.

    Acepta un diccionario de trajectory o un vector de seis campos en el orden
    de sim.CAMPOS. campos elige la representación base o la ampliada con n3.
    No incluye líder, referencia ni respuesta correcta como parte del estado.
    """
    campos = tuple(campos)
    if campos not in (CAMPOS_BASE, CAMPOS_N3):
        raise ValueError("La representación debe ser CAMPOS_BASE o CAMPOS_N3.")
    if isinstance(obs, Mapping):
        valores = [obs[c] for c in campos]
    else:
        vector = np.asarray(obs)
        if vector.shape != (len(CAMPOS),):
            raise ValueError("Se requiere una observación con el orden de sim.CAMPOS.")
        valores = [vector[CAMPOS.index(c)] for c in campos]
    if any(not isinstance(v, Integral) or isinstance(v, (bool, np.bool_)) or v < 0
           for v in valores):
        raise ValueError("Los conteos del estado deben ser enteros no negativos.")

    estado = tuple(int(v) for v in valores)
    conteos, n = estado[:-1], estado[-1]
    if any(a < b for a, b in zip(conteos, conteos[1:])) or sum(conteos) > n:
        raise ValueError("Los conteos deben estar ordenados y no superar el total n.")
    # No exigimos que los conteos sumen n: pueden existir respuestas fuera de
    # las más frecuentes e inválidas, que aumentan n sin añadir votos válidos.
    return estado


def estado_inicial(campos=CAMPOS_BASE):
    """Devuelve la clave antes de recibir muestras: (0,0,0) o (0,0,0,0)."""
    return clave_estado({"n1": 0, "n2": 0, "n3": 0, "n": 0}, campos)


def estimar_modelo(banco, campos=CAMPOS_BASE, n_secuencias=200):
    """Estima el modelo agregado solo con preguntas de entrenamiento.

    Usa SEMILLAS['train_dp'] y NMAX. Devuelve campos, visitas C[s],
    coincidencias K[s], transiciones T[s][siguiente], p_acuerdo K/C y
    P[s][siguiente] = T/C, además de índices y parámetros del muestreo.

    Incluye n=0 y todas las observaciones hasta el horizonte, sin cortar por
    ninguna política. P es un diccionario vacío en los estados terminales.
    En estados sin líder, p_acuerdo es cero; antes del horizonte esa acción
    de parada no estará permitida. Cambiar campos permite la ablación con n3.
    """
    campos = tuple(campos)
    inicial = estado_inicial(campos)
    if (not isinstance(n_secuencias, Integral) or isinstance(n_secuencias, bool)
            or n_secuencias < 1):
        raise ValueError("n_secuencias debe ser un entero positivo.")
    indices = np.asarray(banco["idx_train"])
    respuestas = np.asarray(banco["answers"])
    referencias = np.asarray(banco["ref"])
    if respuestas.ndim != 2 or respuestas.shape[1] == 0 or referencias.shape != respuestas.shape[:1]:
        raise ValueError("El banco debe tener answers [preguntas, muestras] y ref [preguntas].")
    if (indices.ndim != 1 or indices.size == 0
            or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices)
            or ((indices < 0) | (indices >= respuestas.shape[0])).any()):
        raise ValueError("idx_train debe contener índices válidos, distintos y no estar vacío.")
    indices = indices.copy()
    referencias_train = referencias[indices]
    if (referencias_train < 0).any():
        raise ValueError("Las preguntas de entrenamiento deben tener una referencia válida.")

    # El número de secuencias por pregunta es uniforme: cada pregunta de
    # entrenamiento tiene el mismo peso al estimar las tablas agregadas.
    secuencias = generar_secuencias(
        banco, indices, n_secuencias=n_secuencias, nmax=NMAX,
        semilla=SEMILLAS["train_dp"],
    )
    episodios = len(indices) * n_secuencias
    visitas = Counter({inicial: episodios})
    coincidencias = Counter({inicial: 0})
    transiciones = defaultdict(Counter)

    for q, referencia in enumerate(referencias_train):
        for secuencia in secuencias[q]:
            anterior = inicial
            for obs in trajectory(secuencia):
                estado = clave_estado(obs, campos)
                visitas[estado] += 1
                # ref se consulta únicamente para estimar la recompensa de
                # parar; jamás se incorpora a la clave que observará la DP.
                coincidencias[estado] += int(obs["lider"] != -1 and obs["lider"] == referencia)

                # También cuenta la transición inicial. Si la primera muestra
                # es inválida, conduce a (0,0,1), no a (1,0,1).
                transiciones[anterior][estado] += 1
                anterior = estado

    # Cada visita no terminal tiene exactamente una transición observada.
    # En el horizonte no existe una transición adicional ni se paga otra muestra.
    conteos_transicion = {s: dict(transiciones.get(s, {})) for s in visitas}
    probabilidades = {
        s: {siguiente: cantidad / visitas[s] for siguiente, cantidad in destinos.items()}
        for s, destinos in conteos_transicion.items()
    }
    return {
        "campos": campos,
        "visitas": dict(visitas),
        "coincidencias": dict(coincidencias),
        "transiciones": conteos_transicion,
        "p_acuerdo": {s: coincidencias[s] / cantidad for s, cantidad in visitas.items()},
        "P": probabilidades,
        "indices_train": indices,
        "n_secuencias": int(n_secuencias),
        "nmax": NMAX,
        "semilla_muestreo": SEMILLAS["train_dp"],
    }


def resolver_dp(modelo, lambda_):
    """Resolverá el modelo por inducción hacia atrás para un costo lambda_.

    Parar valdrá 2*p_acuerdo-1 y continuar -lambda_+sum(P*V). En el horizonte
    solo se para; sin líder, el valor terminal será -1. Antes del horizonte,
    los estados sin votos válidos deberán continuar. Se cobrará también la
    primera muestra desde n=0. Ante igualdad de valores se preferirá parar
    cuando esa acción esté permitida.

    Devolverá valores, acciones, representación y valor inicial predicho.
    """
    raise NotImplementedError("Pendiente resolver la recurrencia de la DP.")


def politica_dp(estados, solucion):
    """Convertirá las acciones de la DP a máscaras [preguntas, secuencias, nmax].

    Devolverá (paradas, sin_datos). Un estado desconocido solicitará parar por
    defecto si tiene líder y no está ya forzado por el horizonte. Sin líder,
    deberá continuar hasta el límite. sin_datos marcará el uso de esa regla
    de respaldo; para reportar cobertura se contarán solo decisiones alcanzadas
    antes o en la parada, nunca estados posteriores.

    Usará la representación guardada en solucion para interpretar las claves.
    """
    raise NotImplementedError("Pendiente construir la política de la DP.")
