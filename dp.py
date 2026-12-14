"""Modelo agregado y programación dinámica para políticas de parada.

Implementa la representación, la estimación, la recurrencia y la conversión
de las acciones a máscaras compatibles con el evaluador común.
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


def estimar_modelo(banco, campos=CAMPOS_BASE, n_secuencias=200, secuencias=None):
    """Estima el modelo agregado solo con preguntas de entrenamiento.

    Usa SEMILLAS['train_dp'] y NMAX. Devuelve campos, visitas C[s],
    coincidencias K[s], transiciones T[s][siguiente], p_acuerdo K/C y
    P[s][siguiente] = T/C, además de índices y parámetros del muestreo.

    Incluye n=0 y todas las observaciones hasta el horizonte, sin cortar por
    ninguna política. P es un diccionario vacío en los estados terminales.
    En estados sin líder, p_acuerdo es cero; antes del horizonte esa acción
    de parada no estará permitida. Cambiar campos permite la ablación con n3.
    secuencias permite reutilizar prefijos anidados [train, n_secuencias, NMAX]
    de un muestreo de entrenamiento previamente generado con semilla train_dp.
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
    if secuencias is None:
        secuencias = generar_secuencias(
            banco, indices, n_secuencias=n_secuencias, nmax=NMAX,
            semilla=SEMILLAS["train_dp"],
        )
    else:
        secuencias = np.asarray(secuencias)
        if (secuencias.shape != (len(indices), n_secuencias, NMAX)
                or not np.issubdtype(secuencias.dtype, np.integer)):
            raise ValueError("secuencias debe tener forma [train, n_secuencias, NMAX] e IDs enteros.")
        for fila, q in zip(secuencias, indices):
            if not np.isin(fila, respuestas[q]).all():
                raise ValueError("Una secuencia contiene respuestas ajenas a su pregunta de entrenamiento.")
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
    """Resuelve el modelo por inducción hacia atrás para un costo lambda_ >= 0.

    Parar vale 2*p_acuerdo-1 y continuar -lambda_+sum(P*V). En el horizonte
    solo se para; sin líder, el valor terminal será -1. Antes del horizonte,
    los estados sin votos válidos deben continuar. Se cobra también la
    primera muestra desde n=0. Ante igualdad de valores se prefiere parar
    cuando esa acción esté permitida.

    Devuelve campos, nmax, lambda, valores, acciones y valor_inicial, además
    de q_parar y q_continuar para inspeccionar la comparación. Cada tabla usa
    claves de estado. acciones[s] es True para parar y False para continuar.
    Una acción no permitida tiene valor -inf. No modifica el modelo recibido.
    """
    costo = np.asarray(lambda_, dtype=float)
    if (costo.ndim != 0 or not np.isfinite(costo) or costo < 0
            or isinstance(lambda_, (bool, np.bool_))):
        raise ValueError("lambda_ debe ser un escalar finito no negativo.")
    costo = float(costo)
    campos = tuple(modelo["campos"])
    inicial = estado_inicial(campos)
    nmax = modelo["nmax"]
    if not isinstance(nmax, Integral) or isinstance(nmax, bool) or nmax < 1:
        raise ValueError("El horizonte del modelo debe ser un entero positivo.")

    # 1. Comprobamos las tablas antes de planificar. No inventamos transiciones
    # ni valores para sucesores ausentes: el estimador debe haberlos registrado.
    estados = set(modelo["visitas"])
    if inicial not in estados:
        raise ValueError("El modelo debe incluir el estado inicial n=0.")
    if set(modelo["p_acuerdo"]) != estados or set(modelo["P"]) != estados:
        raise ValueError("visitas, p_acuerdo y P deben describir los mismos estados.")
    for s in estados:
        if not isinstance(s, tuple) or len(s) != len(campos):
            raise ValueError("Las claves del modelo no corresponden a su representación.")
        clave_estado(dict(zip(campos, s)), campos)
        if s[-1] > nmax or modelo["visitas"][s] <= 0:
            raise ValueError("Los estados deben estar dentro del horizonte y tener visitas.")
        p = modelo["p_acuerdo"][s]
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("p_acuerdo debe contener probabilidades entre 0 y 1.")
        destinos = modelo["P"][s]
        if s[-1] == nmax:
            if destinos:
                raise ValueError("Los estados terminales no deben tener sucesores.")
        else:
            if not destinos:
                raise ValueError("Cada estado no terminal debe tener sucesores.")
            probabilidades = np.asarray(list(destinos.values()), dtype=float)
            if (not np.isfinite(probabilidades).all() or (probabilidades < 0).any()
                    or not np.isclose(probabilidades.sum(), 1, rtol=1e-12, atol=1e-12)):
                raise ValueError("Las probabilidades de transición deben sumar uno.")
            if any(t not in estados or t[-1] != s[-1] + 1 for t in destinos):
                raise ValueError("Cada sucesor debe existir y aumentar n exactamente en uno.")

    valores, acciones = {}, {}
    q_parar, q_continuar = {}, {}

    # 2. Procesamos primero nmax, después nmax-1, ..., hasta n=0. Al llegar a
    # un estado ya conocemos el valor de todos sus sucesores, pues n aumenta.
    for s in sorted(estados, key=lambda s: (s[-1], s), reverse=True):
        hay_lider = s[0] > 0  # n1 es el primer campo en ambas representaciones.
        recompensa_parar = 2.0 * modelo["p_acuerdo"][s] - 1.0 if hay_lider else -1.0

        # 3. En el horizonte solo se responde: no hay otra muestra que pagar.
        # Si todas fueron inválidas, responder vale -1 aunque no exista líder.
        if s[-1] == nmax:
            q_parar[s], q_continuar[s] = recompensa_parar, -np.inf
            valores[s], acciones[s] = recompensa_parar, True
            continue

        # 4. Continuar paga UNA muestra y luego recibe el valor del sucesor.
        # La misma fórmula en n=0 cobra la primera muestra, incluida si resulta
        # inválida. Los costos de muestras anteriores no se vuelven a cobrar.
        q_continuar[s] = -costo + sum(
            probabilidad * valores[siguiente]
            for siguiente, probabilidad in modelo["P"][s].items()
        )

        # 5. Sin votos válidos no se permite parar antes del horizonte.
        # -inf hace explícita esa restricción en la comparación de acciones.
        q_parar[s] = recompensa_parar if hay_lider else -np.inf

        # 6. Elegimos la acción de mayor valor. >= conserva el criterio fijado:
        # ante igualdad numérica se prefiere parar, si esa acción es admisible.
        parar = q_parar[s] >= q_continuar[s]
        acciones[s] = bool(parar)
        valores[s] = q_parar[s] if parar else q_continuar[s]

    return {
        "campos": campos,
        "nmax": int(nmax),
        "lambda": costo,
        "valores": valores,
        "acciones": acciones,
        "q_parar": q_parar,
        "q_continuar": q_continuar,
        "valor_inicial": valores[inicial],
    }


def politica_dp(estados, solucion):
    """Convierte la solución a (paradas, sin_datos), dos máscaras booleanas.

    Ambas tienen forma [preguntas, secuencias, nmax]. Usa la representación
    guardada en solucion, sin consultar etiquetas ni la identidad de la líder.
    Un estado desconocido solicita parar por defecto si tiene votos válidos
    y no está ya forzado por el horizonte. Sin votos continúa hasta el límite.

    sin_datos marca solicitudes de parada por respaldo, no paradas obligatorias.
    Como se calcula la trayectoria completa, puede marcar posiciones posteriores
    al fin de la ejecución. Para medir cobertura se toma su valor en N-1, donde
    N proviene de evaluar(..., paradas); no se promedia toda la máscara.
    """
    estados = np.asarray(estados)
    campos = tuple(solucion["campos"])
    estado_inicial(campos)  # Valida la representación sin consultar etiquetas.
    nmax = solucion["nmax"]
    if not isinstance(nmax, Integral) or isinstance(nmax, bool) or nmax < 1:
        raise ValueError("La solución debe tener un horizonte entero positivo.")
    if (estados.ndim != 4 or estados.shape[-1] != len(CAMPOS)
            or estados.shape[2] != nmax or any(d == 0 for d in estados.shape[:2])):
        raise ValueError("estados debe tener forma [preguntas, secuencias, nmax, campos] de la solución.")
    if not np.issubdtype(estados.dtype, np.integer):
        raise ValueError("Los campos de las trayectorias deben ser enteros.")
    n = estados[..., CAMPOS.index("n")]
    if not (n == np.arange(1, nmax + 1)).all():
        raise ValueError("Las observaciones deben recorrer n=1 hasta nmax, en orden.")

    # 1. Extraemos SOLO los campos que usó el modelo. Una política base no
    # puede decidir usando n3 o k aunque el simulador tenga esa información.
    posiciones = [CAMPOS.index(c) for c in campos]
    claves = estados[..., posiciones].reshape(-1, len(campos))

    # 2. Consultamos la tabla una vez por estado distinto, no por cada muestra
    # de cada secuencia. inversa permite reconstruir el arreglo completo.
    unicos, inversa = np.unique(claves, axis=0, return_inverse=True)
    parar_unico = np.empty(len(unicos), dtype=bool)
    respaldo_unico = np.zeros(len(unicos), dtype=bool)
    acciones = solucion["acciones"]
    for i, valores in enumerate(unicos):
        clave = clave_estado(dict(zip(campos, valores)), campos)

        # 3. Las restricciones del problema tienen prioridad sobre la tabla
        # y sobre el respaldo: horizonte -> parar; sin votos -> continuar.
        if clave[-1] == nmax:
            parar_unico[i] = True
        elif clave[0] == 0:
            parar_unico[i] = False
        elif clave in acciones:
            accion = acciones[clave]
            if not isinstance(accion, (bool, np.bool_)):
                raise ValueError("Las acciones deben ser booleanas: True=parar, False=continuar.")
            parar_unico[i] = accion
        else:
            # 4. Un estado sin datos no recibe una decisión inventada a partir
            # de etiquetas: aplica el respaldo fijado y queda identificado.
            parar_unico[i] = True
            respaldo_unico[i] = True

    # 5. Devolvemos las decisiones en el orden original de las trayectorias.
    # El evaluador elegirá la primera parada y medirá acuerdo y acierto.
    forma = estados.shape[:-1]
    return (parar_unico[inversa].reshape(forma),
            respaldo_unico[inversa].reshape(forma))
