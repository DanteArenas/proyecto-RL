"""Modelo agregado y programación dinámica para políticas de parada.

La representación del estado está implementada. La estimación del modelo,
la recurrencia y la conversión a política todavía son un esqueleto.
La DP resolverá exactamente el modelo estimado, no el problema original:
el estado agregado no tiene garantizada la propiedad de Markov.
"""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from sim import CAMPOS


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
    """Estimará el modelo solo con preguntas de entrenamiento.

    Usará SEMILLAS['train_dp'] y el horizonte del experimento. Contará visitas,
    coincidencias de la líder con ref y transiciones entre claves de estado,
    incluyendo n=0 y la primera muestra, que también puede ser inválida.
    Devolverá la representación, los conteos y las probabilidades estimadas.
    Cambiar campos permitirá repetir la misma estimación con o sin n3.
    """
    raise NotImplementedError("Pendiente estimar el modelo de entrenamiento.")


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
