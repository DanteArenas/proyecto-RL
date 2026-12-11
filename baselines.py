"""Reglas de parada de referencia: SC fijo, margen y AdaptiveConsistency.

Todas reciben estados de sim.trayectorias con forma [Q, S, T, campos], cuyo
último eje sigue sim.CAMPOS. Devuelven una máscara booleana [Q, S, T]:
True significa que la política quiere parar en ese instante.

Las reglas usan únicamente las observaciones actuales, sin consultar etiquetas
ni muestras futuras. sim.evaluar aplica las restricciones comunes: no parar sin
líder válida y terminar al alcanzar el horizonte.

"""

from numbers import Integral

import numpy as np
from scipy.special import betaincc

from sim import CAMPOS


# Grillas del experimento. Se definen a partir del horizonte, sin consultar
# resultados de entrenamiento, validación ni prueba.
NMAX = 16
PRESUPUESTOS_SC = np.arange(1, NMAX + 1)
MARGENES = np.arange(1, NMAX + 1)

# Los dos mayores conteos cumplen n1 >= 1, 0 <= n2 <= n1 y n1+n2 <= NMAX.
# El total puede incluir otras respuestas o inválidas. Los estados sin votos
# válidos se excluyen porque no permiten parar.
_n1, _n2 = np.meshgrid(
    np.arange(1, NMAX + 1), np.arange(NMAX + 1), indexing="ij"
)
_validos = (_n2 <= _n1) & (_n1 + _n2 <= NMAX)

# Con horizonte 16 hay 80 pares admisibles y 71 confianzas distintas.
# Usamos exactamente la misma fórmula y comparación >= que politica_asc.
# Algunos umbrales pueden dar el mismo comportamiento de primera parada;
# conservarlos permite evaluar la grilla completa sin elegir valores a ojo.
UMBRALES_ASC = np.unique(betaincc(_n1[_validos] + 1, _n2[_validos] + 1, 0.5))


def politica_sc(estados, N):
    """SC con presupuesto fijo N (se compararán valores de 1 a 16).

    Solicita parar desde n >= N. Mantener la solicitud después de N permite
    al evaluador detenerse al obtener una líder si en N solo hubo inválidas.
    Devuelve una máscara booleana con forma [Q, S, T].
    """
    if not isinstance(N, Integral) or not 1 <= N <= estados.shape[2]:
        raise ValueError("N debe ser un entero entre 1 y el horizonte.")

    n = estados[..., CAMPOS.index("n")]
    # >= mantiene la solicitud activa si el evaluador debe posponerla por no
    # haber votos válidos en N. Con líder disponible, para exactamente en N.
    return n >= N


def politica_margen(estados, m):
    """Solicita parar cuando n1 - n2 >= m (se compararán m de 1 a 16).

    Devuelve una máscara booleana con forma [Q, S, T].
    """
    if not isinstance(m, Integral) or m < 1:
        raise ValueError("m debe ser un entero positivo.")

    n1 = estados[..., CAMPOS.index("n1")]
    n2 = estados[..., CAMPOS.index("n2")]
    # La comparación se aplica a todos los instantes de todas las secuencias.
    # No buscamos aquí la primera parada: esa tarea pertenece al evaluador.
    return (n1 - n2) >= m


def politica_asc(estados, umbral=0.95):
    """Solicita parar si Pr[Beta(n1 + 1, n2 + 1) >= 0.5] >= umbral.

    Usa los dos mayores conteos, como el criterio Beta del repo de ASC.
    Devuelve una máscara booleana con forma [Q, S, T].
    """
    if not 0 < umbral <= 1:
        raise ValueError("umbral debe estar entre 0 (excluido) y 1 (incluido).")

    n1 = estados[..., CAMPOS.index("n1")]
    n2 = estados[..., CAMPOS.index("n2")]
    # El repo de ASC integra x**n1 * (1-x)**n2 entre 0.5 y 1 y normaliza
    # por la integral entre 0 y 1. Es la cola de Beta(n1+1, n2+1).
    # betaincc calcula esa misma probabilidad para todo el arreglo, sin
    # realizar una integración numérica por cada instante.
    confianza = betaincc(n1 + 1, n2 + 1, 0.5)

    # Sin votos válidos no hay líder que responder, incluso con umbral bajo.
    # El evaluador fuerza el cierre al final si nunca llega una respuesta válida.
    return (n1 > 0) & (confianza >= umbral)
