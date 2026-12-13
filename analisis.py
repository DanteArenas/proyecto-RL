"""Carga y análisis numérico reutilizable de resultados de políticas de parada.

Las funciones no dependen de una familia de políticas, una ruta fija ni un
conjunto específico. La selección de políticas se hace en validación y queda
congelada antes de analizar prueba. main coordinará el análisis de validación
y delegará el dibujo a plots.py; las funciones numéricas no generan gráficos.
Uso: python analisis.py results/baselines_val.npz
El análisis numérico está implementado. --graficar delega el dibujo a plots.py,
cuya implementación de figuras es independiente de este módulo.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np


def cargar_resultados(ruta):
    """Carga un NPZ de la ruta indicada en un diccionario, sin usar pickle.

    N, acuerdo y acierto tienen forma [configuraciones, preguntas, secuencias].
    El primer eje debe mantener la identificación de cada política.
    """
    with np.load(ruta, allow_pickle=False) as archivo:
        return {nombre: archivo[nombre] for nombre in archivo.files}


def resumir_resultados(resultados):
    """Calcula costo medio, desacuerdo y error GSM8K por configuración.

    Recibe N, acuerdo y acierto con forma [configuraciones, preguntas,
    secuencias]. Devuelve un diccionario con vectores costos, desacuerdos y
    errores_gsm8k, cada uno de longitud igual al número de configuraciones.
    Conserva su orden, sin seleccionar familias ni eliminar puntos.
    """
    N = np.asarray(resultados["N"])
    acuerdo = np.asarray(resultados["acuerdo"])
    acierto = np.asarray(resultados["acierto"])
    if N.ndim != 3 or any(dimension == 0 for dimension in N.shape):
        raise ValueError("N debe tener forma no vacía [configuraciones, preguntas, secuencias].")
    if acuerdo.shape != N.shape or acierto.shape != N.shape:
        raise ValueError("N, acuerdo y acierto deben tener la misma forma.")

    # Promediamos preguntas y secuencias, conservando el eje de configuraciones.
    # Como cada pregunta tiene el mismo número de secuencias, todas reciben
    # el mismo peso. Los arreglos originales quedan intactos para el bootstrap.
    costos = N.mean(axis=(1, 2))

    # El promedio de booleanos es la proporción de True. Su complemento es
    # el error: desacuerdo con la referencia y error frente a la etiqueta real
    # son métricas diferentes y deben conservarse por separado.
    desacuerdos = 1.0 - acuerdo.mean(axis=(1, 2))
    errores_gsm8k = 1.0 - acierto.mean(axis=(1, 2))

    return {
        "costos": costos,
        "desacuerdos": desacuerdos,
        "errores_gsm8k": errores_gsm8k,
    }


def frontera_pareto(costos, desacuerdos):
    """Devuelve índices de puntos no dominados, ordenados por costo.

    Recibe dos vectores de igual longitud, con valores finitos. El llamador
    selecciona qué políticas comparar, por ejemplo las de una sola familia.
    Los índices devueltos se refieren a esos vectores, no al archivo completo.
    Dominar significa tener
    costo y desacuerdo iguales o menores, con al menos una mejora estricta.
    Conserva los puntos idénticos y su orden relativo. Con vectores vacíos
    devuelve un vector vacío de índices.
    """
    costos = np.asarray(costos, dtype=float)
    desacuerdos = np.asarray(desacuerdos, dtype=float)
    if costos.ndim != 1 or desacuerdos.ndim != 1 or costos.shape != desacuerdos.shape:
        raise ValueError("costos y desacuerdos deben ser vectores de igual longitud.")
    if not np.isfinite(costos).all() or not np.isfinite(desacuerdos).all():
        raise ValueError("costos y desacuerdos deben contener valores finitos.")

    # La celda [i, j] indica si el punto i domina al punto j. Exigimos una
    # mejora estricta para no descartar duplicados ni que un punto se domine
    # a sí mismo. La comparación es exacta, sin tolerancias adicionales.
    domina = (
        (costos[:, None] <= costos[None, :])
        & (desacuerdos[:, None] <= desacuerdos[None, :])
        & ((costos[:, None] < costos[None, :])
           | (desacuerdos[:, None] < desacuerdos[None, :]))
    )

    # Una columna sin dominadores pertenece a la frontera. Devolvemos sus
    # índices originales y los ordenamos por costo con desempate estable.
    indices = np.flatnonzero(~domina.any(axis=0))
    return indices[np.argsort(costos[indices], kind="stable")]


def interpolar_presupuesto(costos, valores, presupuesto):
    """Interpola entre costos distintos consecutivos, sin extrapolar.

    Recibe vectores finitos ordenados por costo. Devuelve un diccionario con
    valor, indices (dos posiciones de los vectores recibidos) y pesos.
    Para costos repetidos usa el primer punto de ese costo, de forma estable;
    no elige de nuevo según la métrica interpolada. En una coincidencia exacta
    repite el índice con pesos [1, 0]. Fuera de cobertura lanza ValueError.

    La selección y los pesos se fijan en validación. En prueba se aplican sin
    recalibrar y se reporta el costo observado, que puede diferir del nominal.
    """
    costos = np.asarray(costos, dtype=float)
    valores = np.asarray(valores, dtype=float)
    presupuesto = np.asarray(presupuesto, dtype=float)
    if costos.ndim != 1 or costos.size == 0 or valores.shape != costos.shape:
        raise ValueError("costos y valores deben ser vectores no vacíos de igual longitud.")
    if not np.isfinite(costos).all() or not np.isfinite(valores).all():
        raise ValueError("La curva debe contener valores finitos.")
    if presupuesto.ndim != 0 or not np.isfinite(presupuesto):
        raise ValueError("presupuesto debe ser un escalar finito.")
    if (np.diff(costos) < 0).any():
        raise ValueError("Los costos deben estar ordenados de menor a mayor.")
    if not costos[0] <= presupuesto <= costos[-1]:
        raise ValueError("El presupuesto está fuera de cobertura; no se extrapola.")

    # Pareto puede conservar políticas con costo y desacuerdo idénticos.
    # Elegir la primera representante evita dividir por cero sin reordenarlas.
    costos_unicos, primeras = np.unique(costos, return_index=True)
    derecha = int(np.searchsorted(costos_unicos, presupuesto))
    if costos_unicos[derecha] == presupuesto:
        i = int(primeras[derecha])
        indices = np.array([i, i], dtype=np.int64)
        pesos = np.array([1.0, 0.0])
    else:
        i, j = int(primeras[derecha - 1]), int(primeras[derecha])
        peso_derecho = float((presupuesto - costos[i]) / (costos[j] - costos[i]))
        indices = np.array([i, j], dtype=np.int64)
        pesos = np.array([1.0 - peso_derecho, peso_derecho])
    return {"valor": float(pesos @ valores[indices]), "indices": indices, "pesos": pesos}


def verificar_pareados(resultados_a, resultados_b):
    """Devuelve True si dos colecciones son pareadas; si no, lanza ValueError.

    Compara indices, idx_original y secuencias efectivas en el mismo orden,
    junto con los metadatos de procedencia del banco y del conjunto. Compartir
    solo semilla y horizonte no basta para garantizar las mismas muestras.
    Las configuraciones pueden ser distintas. Requiere el formato de metadatos
    de experimentos.py; no compara validación con prueba.
    """
    campos = (
        "indices", "idx_original", "secuencias", "conjunto", "modelo", "dataset",
        "semillas", "semilla_division", "semilla_muestreo", "nmax",
        "n_secuencias", "muestras_banco", "con_reemplazo",
    )
    for nombre, resultados in (("a", resultados_a), ("b", resultados_b)):
        faltan = [c for c in (*campos, "N", "acuerdo", "acierto") if c not in resultados]
        if faltan:
            raise ValueError(f"Faltan campos en resultados_{nombre}: {faltan}.")
        indices = np.asarray(resultados["indices"])
        originales = np.asarray(resultados["idx_original"])
        secuencias = np.asarray(resultados["secuencias"])
        if (indices.ndim != 1 or originales.shape != indices.shape
                or secuencias.ndim != 3 or secuencias.shape[0] != len(indices)
                or any(d == 0 for d in secuencias.shape)):
            raise ValueError(f"Índices o secuencias inconsistentes en resultados_{nombre}.")
        if (np.asarray(resultados["nmax"]).item() != secuencias.shape[2]
                or np.asarray(resultados["n_secuencias"]).item() != secuencias.shape[1]):
            raise ValueError(f"Dimensiones y metadatos no coinciden en resultados_{nombre}.")
        forma = np.asarray(resultados["N"]).shape
        if len(forma) != 3 or forma[0] == 0 or forma[1:] != secuencias.shape[:2]:
            raise ValueError(f"Métricas mal alineadas en resultados_{nombre}.")
        if any(np.asarray(resultados[c]).shape != forma for c in ("acuerdo", "acierto")):
            raise ValueError(f"Las métricas no tienen la misma forma en resultados_{nombre}.")
    for campo in campos:
        if not np.array_equal(resultados_a[campo], resultados_b[campo]):
            raise ValueError(f"Los resultados no son pareados: difiere {campo}.")
    return True


def _validar_seleccion(seleccion):
    """Valida el esquema plano del NPZ antes de escribirlo o utilizarlo."""
    requeridos = (
        "version_formato", "conjunto", "familias", "familia", "parametro",
        "costos", "desacuerdos", "errores_gsm8k", "frontera_indices",
        "frontera_offsets", "presupuestos", "cubierto", "indices_interpolacion",
        "pesos_interpolacion", "origen_resultados", "sha256_resultados", "creada_utc",
        "indices", "idx_original", "sha256_secuencias", "modelo", "dataset",
        "semillas", "semilla_division", "semilla_muestreo", "nmax", "n_secuencias",
        "muestras_banco", "con_reemplazo",
    )
    faltan = [c for c in requeridos if c not in seleccion]
    if faltan:
        raise ValueError(f"Selección incompleta: faltan {faltan}.")
    if any(np.asarray(v).dtype.hasobject for v in seleccion.values()):
        raise ValueError("La selección no puede contener objetos ni requerir pickle.")
    if (np.asarray(seleccion["version_formato"]).item() != 1
            or np.asarray(seleccion["conjunto"]).item() != "val"):
        raise ValueError("Se requiere una selección de validación con formato versión 1.")
    familias = np.asarray(seleccion["familias"])
    familia = np.asarray(seleccion["familia"])
    presupuestos = np.asarray(seleccion["presupuestos"])
    if (familias.ndim != 1 or familias.size == 0 or familia.ndim != 1 or familia.size == 0
            or presupuestos.ndim != 1 or presupuestos.size == 0
            or len(np.unique(familias)) != len(familias)
            or not np.array_equal(np.sort(familias), np.unique(familia))):
        raise ValueError("Familias o presupuestos inválidos en la selección.")
    for campo in ("parametro", "costos", "desacuerdos", "errores_gsm8k"):
        v = np.asarray(seleccion[campo])
        if v.shape != familia.shape or not np.isfinite(v).all():
            raise ValueError(f"El campo {campo} no coincide con las configuraciones.")
    if not np.isfinite(presupuestos).all() or (presupuestos <= 0).any():
        raise ValueError("Los presupuestos deben ser positivos y finitos.")

    # Los offsets permiten almacenar una frontera de longitud distinta por
    # familia sin listas de objetos: frontera_indices[offsets[f]:offsets[f+1]].
    frontera = np.asarray(seleccion["frontera_indices"])
    offsets = np.asarray(seleccion["frontera_offsets"])
    if (frontera.ndim != 1 or not np.issubdtype(frontera.dtype, np.integer)
            or offsets.shape != (len(familias) + 1,)
            or not np.issubdtype(offsets.dtype, np.integer)
            or offsets[0] != 0 or offsets[-1] != len(frontera)
            or (np.diff(offsets) <= 0).any()
            or ((frontera < 0) | (frontera >= len(familia))).any()):
        raise ValueError("Índices u offsets de frontera inválidos.")

    forma = (len(familias), len(presupuestos))
    cubierto = np.asarray(seleccion["cubierto"])
    indices = np.asarray(seleccion["indices_interpolacion"])
    pesos = np.asarray(seleccion["pesos_interpolacion"])
    if (cubierto.shape != forma or cubierto.dtype != np.bool_
            or indices.shape != (*forma, 2) or pesos.shape != indices.shape
            or not np.issubdtype(indices.dtype, np.integer)):
        raise ValueError("Dimensiones de interpolación inválidas.")
    if (((indices[cubierto] < 0) | (indices[cubierto] >= len(familia))).any()
            or not np.isfinite(pesos[cubierto]).all()
            or (pesos[cubierto] < 0).any() or (pesos[cubierto] > 1).any()
            or not np.allclose(pesos[cubierto].sum(axis=-1), 1.0)
            or (indices[~cubierto] != -1).any()
            or not np.isnan(pesos[~cubierto]).all()):
        raise ValueError("Índices o pesos de interpolación inválidos.")
    for f, nombre in enumerate(familias):
        puntos = frontera[offsets[f]:offsets[f + 1]]
        if (len(np.unique(puntos)) != len(puntos) or (familia[puntos] != nombre).any()
                or (np.diff(np.asarray(seleccion["costos"])[puntos]) < 0).any()):
            raise ValueError("Una frontera contiene políticas ajenas, repetidas o desordenadas.")
        if not np.isin(indices[f, cubierto[f]], puntos).all():
            raise ValueError("La interpolación debe usar puntos de su frontera.")


def guardar_seleccion(seleccion, ruta):
    """Guarda una selección plana versión 1 en NPZ sin pickle; devuelve la ruta.

    Incluye identidades, fronteras, presupuestos, índices y pesos, además de
    la procedencia de validación. No sobrescribe un archivo existente: para
    revisar una selección se utiliza otra ruta y se conserva la anterior.
    """
    arreglos = {k: np.asarray(v) for k, v in seleccion.items()}
    _validar_seleccion(arreglos)
    salida = Path(ruta)
    if salida.suffix != ".npz":
        raise ValueError("La ruta de selección debe terminar en .npz.")
    salida.parent.mkdir(parents=True, exist_ok=True)
    # Apertura exclusiva: la selección anterior nunca se reemplaza en silencio.
    with salida.open("xb") as archivo:
        np.savez_compressed(archivo, **arreglos)
    return salida


def cargar_seleccion(ruta):
    """Recupera y valida la selección, sin recalcular políticas ni pesos."""
    seleccion = cargar_resultados(ruta)
    _validar_seleccion(seleccion)
    return seleccion


def bootstrap_pareado(valores_por_pregunta, estadistico, n_replicas=2000, semilla=0):
    """Estima un intervalo percentil del 95 % para un estadístico escalar.

    valores_por_pregunta tendrá forma [configuraciones, preguntas], después
    de promediar sobre las secuencias de cada pregunta. estadistico recibirá
    un arreglo con esa forma y devolverá un escalar, por ejemplo el delta de
    desacuerdo entre dos métodos interpolados a un presupuesto fijado.

    Cada réplica remuestreará las mismas preguntas para todas las políticas.
    La frontera, las políticas y los índices y pesos de interpolación serán
    fijos: NO se volverán a seleccionar en cada réplica. El intervalo estima
    incertidumbre condicional a esa selección, no la del proceso de selección.
    Las comparaciones entre archivos deberán verificar primero su pareo.
    Devuelve estimacion, intervalo_95 (inferior, superior) y replicas.
    """
    valores = np.asarray(valores_por_pregunta, dtype=float)
    if valores.ndim != 2 or any(d == 0 for d in valores.shape) or not np.isfinite(valores).all():
        raise ValueError("Se requiere un arreglo finito no vacío [configuraciones, preguntas].")
    if not isinstance(n_replicas, Integral) or isinstance(n_replicas, bool) or n_replicas < 1:
        raise ValueError("n_replicas debe ser un entero positivo.")
    if not callable(estadistico):
        raise TypeError("estadistico debe ser una función.")

    def calcular(muestra):
        valor = np.asarray(estadistico(muestra), dtype=float)
        if valor.ndim != 0 or not np.isfinite(valor):
            raise ValueError("El estadístico debe devolver un escalar finito.")
        return float(valor)

    estimacion = calcular(valores.copy())
    rng = np.random.default_rng(semilla)
    replicas = np.empty(n_replicas, dtype=float)
    for i in range(n_replicas):
        # El mismo vector remuestrea el eje de preguntas de todas las políticas;
        # nunca se remuestrean configuraciones ni se vuelve a ejecutar Pareto.
        preguntas = rng.integers(valores.shape[1], size=valores.shape[1])
        replicas[i] = calcular(valores[:, preguntas])
    return {
        "estimacion": estimacion,
        "intervalo_95": np.percentile(replicas, [2.5, 97.5]),
        "replicas": replicas,
    }


def comparar_selecciones(base, dp, seleccion_base, seleccion_dp, familias, n_replicas=2000, semilla=0):
    """Devuelve métricas por presupuesto usando los pesos ya seleccionados.

    costos/desacuerdos tienen ejes [presupuesto, método], en el orden de familias (dos nombres).
    indices_politicas es local al archivo de cada método, no al combinado.
    Cada réplica usa las mismas preguntas de ambos métodos. Se reutiliza la semilla
    por presupuesto para tener también los mismos remuestreos entre presupuestos.
    """
    if len(familias) != 2:
        raise ValueError("Se requieren exactamente dos familias para comparar.")
    verificar_pareados(base, dp)
    for r, s in ((base, seleccion_base), (dp, seleccion_dp)):
        if np.asarray(r["conjunto"]).item() != "val" or np.asarray(s["conjunto"]).item() != "val":
            raise ValueError("Este análisis se limita a validación.")
        for campo in ("familia", "parametro", "indices", "idx_original"):
            if not np.array_equal(r[campo], s[campo]):
                raise ValueError(f"La selección no coincide con los resultados en {campo}.")

    presupuestos = np.array([2., 4., 8.])
    forma = (len(presupuestos), 2)
    costos = np.full(forma, np.nan)
    desacuerdos = np.full(forma, np.nan)
    indices = np.full((*forma, 2), -1, dtype=np.int64)
    pesos = np.full((*forma, 2), np.nan)
    cubierto = np.zeros(len(presupuestos), dtype=bool)
    delta = np.full(len(presupuestos), np.nan)
    intervalos = np.full(forma, np.nan)
    replicas = np.full((len(presupuestos), n_replicas), np.nan)
    delta_pregunta = np.full((len(presupuestos), len(base["indices"])), np.nan)

    # Primero se promedian secuencias, conservando las preguntas como unidades
    # de remuestreo. No se consideran las 26.300 secuencias independientes.
    errores_q = [1 - r["acuerdo"].mean(axis=2) for r in (base, dp)]
    costos_q = [r["N"].mean(axis=2) for r in (base, dp)]
    for b, presupuesto in enumerate(presupuestos):
        posiciones = []
        for s, familia in zip((seleccion_base, seleccion_dp), familias):
            f = np.flatnonzero(s["familias"] == familia)
            p = np.flatnonzero(s["presupuestos"] == presupuesto)
            if len(f) != 1 or len(p) != 1:
                raise ValueError(f"Falta {familia} o el presupuesto {presupuesto} en la selección.")
            posiciones.append((int(f[0]), int(p[0])))
        if not all(s["cubierto"][f, p] for s, (f, p) in zip((seleccion_base, seleccion_dp), posiciones)):
            continue
        cubierto[b] = True
        for m, (s, (f, p)) in enumerate(zip((seleccion_base, seleccion_dp), posiciones)):
            indices[b, m] = s["indices_interpolacion"][f, p]
            pesos[b, m] = s["pesos_interpolacion"][f, p]
            costos[b, m] = pesos[b, m] @ costos_q[m][indices[b, m]].mean(axis=1)
            desacuerdos[b, m] = pesos[b, m] @ errores_q[m][indices[b, m]].mean(axis=1)

        # Solo cuatro filas: las dos políticas fijadas de cada método. Los pesos
        # no se recalibran en las réplicas, incluso si su costo remuestreado cambia.
        valores = np.concatenate([errores_q[m][indices[b, m]] for m in range(2)], axis=0)
        peso_a, peso_b = pesos[b, 0].copy(), pesos[b, 1].copy()

        def diferencia(muestra):
            medias = muestra.mean(axis=1)
            return float(peso_a @ medias[:2] - peso_b @ medias[2:])

        informe = bootstrap_pareado(valores, diferencia, n_replicas=n_replicas, semilla=semilla)
        delta[b] = informe["estimacion"]
        intervalos[b] = informe["intervalo_95"]
        replicas[b] = informe["replicas"]
        delta_pregunta[b] = peso_a @ valores[:2] - peso_b @ valores[2:]
    return {
        "presupuestos": presupuestos, "metodos": np.array(familias),
        "cubierto": cubierto, "costos": costos, "desacuerdos": desacuerdos,
        "delta": delta, "intervalos_95": intervalos, "replicas_delta": replicas,
        "delta_por_pregunta": delta_pregunta,
        "indices_politicas": indices, "pesos": pesos,
        "n_replicas": n_replicas, "semilla_bootstrap": semilla,
        "conjunto": "val", "indices": base["indices"], "idx_original": base["idx_original"],
        "definicion_delta": f"desacuerdo_{familias[0]} - desacuerdo_{familias[1]}",
        "tipo_intervalo": "percentil puntual 95%, condicional a seleccion congelada",
    }



def main():
    """Resume validación, selecciona fronteras y guarda pesos e identidades.

    --graficar delega a plots.py (las figuras se implementan por separado).
    No se calcula aún la tabla de factores: requiere resultados de DP y
    Q-learning. bootstrap_pareado queda disponible para esas comparaciones.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resultados", type=Path, help="NPZ de resultados de validación")
    parser.add_argument("--seleccion", type=Path,
                        help="NPZ nuevo; por defecto <resultados>_seleccion.npz")
    parser.add_argument("--presupuestos", type=float, nargs="+", default=[2, 4, 8])
    parser.add_argument("--graficar", action="store_true",
                        help="llama a plots.graficar_curvas; requiere las figuras implementadas")
    parser.add_argument("--carpeta-figuras", type=Path, default=Path("figuras"))
    args = parser.parse_args()
    salida = args.seleccion or args.resultados.with_name(args.resultados.stem + "_seleccion.npz")
    if salida.suffix != ".npz" or salida.exists():
        parser.error("--seleccion debe ser una ruta .npz que todavía no exista.")
    presupuestos = np.asarray(args.presupuestos, dtype=float)
    if (not np.isfinite(presupuestos).all() or (presupuestos <= 0).any()
            or len(np.unique(presupuestos)) != len(presupuestos)):
        parser.error("Los presupuestos deben ser positivos, finitos y distintos.")

    resultados = cargar_resultados(args.resultados)
    if np.asarray(resultados["conjunto"]).item() != "val":
        parser.error("Este flujo selecciona políticas solo en validación, nunca en prueba.")
    # También valida el alineamiento interno de métricas y metadatos. Cuando
    # se combinen archivos distintos se compararán entre sí con esta función.
    verificar_pareados(resultados, resultados)
    resumen = resumir_resultados(resultados)
    familia = np.asarray(resultados["familia"])
    parametro = np.asarray(resultados["parametro"], dtype=float)
    if familia.shape != resumen["costos"].shape or parametro.shape != familia.shape:
        raise ValueError("Las identidades de políticas deben coincidir con el primer eje de métricas.")
    familias = np.array(list(dict.fromkeys(familia.tolist())), dtype=str)
    fronteras = {}
    offsets = [0]
    forma = (len(familias), len(presupuestos))
    cubierto = np.zeros(forma, dtype=bool)
    indices_interp = np.full((*forma, 2), -1, dtype=np.int64)
    pesos_interp = np.full((*forma, 2), np.nan)
    valores_interp = {k: np.full(forma, np.nan) for k in resumen}

    for f, nombre in enumerate(familias):
        candidatos = np.flatnonzero(familia == nombre)
        locales = frontera_pareto(resumen["costos"][candidatos], resumen["desacuerdos"][candidatos])
        # Convertimos índices locales a la identidad global del archivo fuente.
        puntos = candidatos[locales]
        fronteras[str(nombre)] = puntos
        offsets.append(offsets[-1] + len(puntos))
        costos = resumen["costos"][puntos]
        print(f"{nombre}: {len(puntos)}/{len(candidatos)} puntos en frontera, "
              f"cobertura [{costos[0]:.4f}, {costos[-1]:.4f}]")
        for b, presupuesto in enumerate(presupuestos):
            if not costos[0] <= presupuesto <= costos[-1]:
                print(f"  E[N]={presupuesto:g}: sin cobertura")
                continue
            interpolado = interpolar_presupuesto(costos, resumen["desacuerdos"][puntos], presupuesto)
            elegidos = puntos[interpolado["indices"]]
            pesos = interpolado["pesos"]
            cubierto[f, b] = True
            indices_interp[f, b], pesos_interp[f, b] = elegidos, pesos
            # Reutilizamos las mismas políticas y pesos para ambas métricas.
            # No seleccionamos una segunda frontera según la etiqueta real.
            for clave, valores in resumen.items():
                valores_interp[clave][f, b] = pesos @ valores[elegidos]
            print(f"  E[N]={presupuesto:g}: desacuerdo={interpolado['valor']:.4%}")

    seleccion = {
        "version_formato": 1, "conjunto": "val", "familias": familias,
        "familia": familia, "parametro": parametro, **resumen,
        "frontera_indices": np.concatenate(list(fronteras.values())),
        "frontera_offsets": np.asarray(offsets, dtype=np.int64),
        "presupuestos": presupuestos, "cubierto": cubierto,
        "indices_interpolacion": indices_interp, "pesos_interpolacion": pesos_interp,
        "origen_resultados": str(args.resultados.resolve()),
        "sha256_resultados": hashlib.sha256(args.resultados.read_bytes()).hexdigest(),
        "sha256_secuencias": hashlib.sha256(np.asarray(resultados["secuencias"]).tobytes()).hexdigest(),
        "creada_utc": datetime.now(timezone.utc).isoformat(),
    }
    for clave, valores in valores_interp.items():
        seleccion[clave + "_interpolados"] = valores
    for clave in ("indices", "idx_original", "modelo", "dataset", "semillas",
                  "semilla_division", "semilla_muestreo", "nmax", "n_secuencias",
                  "muestras_banco", "con_reemplazo"):
        seleccion[clave] = resultados[clave]
    guardar_seleccion(seleccion, salida)
    print(f"Selección de validación guardada en {salida}")
    if args.graficar:
        # Importación local: cargar funciones numéricas no necesita Matplotlib.
        from plots import graficar_curvas
        graficar_curvas(resultados, resumen, fronteras, carpeta=args.carpeta_figuras)


if __name__ == "__main__":
    main()
