"""Q-learning tabular sobre episodios del banco de entrenamiento.

Uso: python tabular.py
Recupera solo los lambda y las tablas DP congeladas; no evalúa val ni test.
Acciones: 0=continuar, 1=parar. Gamma=1, epsilon=.1, alpha=1/visitas(s,a).
La representación agregada, igual que en DP, no garantiza ser Markov.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from baselines import NMAX
from dp import CAMPOS_BASE, estimar_modelo
from evaluar_prueba import huella
from sim import SEMILLAS, trajectory


def espacio_estados(nmax=NMAX):
    """Universo fijo para contar cambios, incluidos estados aún no visitados."""
    return np.array([(n1, n2, n) for n in range(nmax + 1)
                     for n1 in range(n + 1) for n2 in range(min(n1, n - n1) + 1)], dtype=np.int32)


def acciones_codiciosas(q, estados, nmax=NMAX):
    """Aplica restricciones; ante empate admisible prefiere parar, como DP."""
    return np.where(estados[:, -1] == nmax, True,
                    (estados[:, 0] > 0) & (q[:, 1] >= q[:, 0]))


def preparar_episodios(banco, n_episodios=300_000, nmax=NMAX):
    """Pregunta uniforme de idx_train y respuestas con reemplazo, semilla 5.

    Precalcular la trayectoria completa solo evita repetir simulaciones para
    cada lambda: el agente actualiza Q exclusivamente hasta su parada.
    ref se usa para recompensas y nunca se incorpora al estado.
    """
    if not isinstance(n_episodios, int) or isinstance(n_episodios, bool) or n_episodios < 1:
        raise ValueError("n_episodios debe ser entero positivo.")
    indices = np.asarray(banco["idx_train"])
    if (indices.ndim != 1 or not len(indices) or len(np.unique(indices)) != len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or (indices < 0).any() or (indices >= len(banco["answers"])).any()):
        raise ValueError("idx_train debe contener preguntas válidas y distintas.")
    respuestas, referencias = banco["answers"][indices], banco["ref"][indices]
    if (referencias < 0).any():
        raise ValueError("Entrenamiento requiere referencias válidas.")
    # Dos flujos independientes derivados de la misma semilla raíz: episodios
    # y exploración. Cada lambda recibe las mismas trayectorias de entrenamiento.
    rng = np.random.default_rng(np.random.SeedSequence(SEMILLAS["qlearning"]).spawn(2)[0])
    preguntas = rng.integers(len(indices), size=n_episodios)
    posiciones = rng.integers(respuestas.shape[1], size=(n_episodios, nmax))
    secuencias = respuestas[preguntas[:, None], posiciones]
    estados = espacio_estados(nmax)
    mapa = {tuple(s): i for i, s in enumerate(estados)}
    ids = np.zeros((n_episodios, nmax + 1), dtype=np.int32)
    recompensas = np.full(ids.shape, -1, dtype=np.int8)
    for e, seq in enumerate(secuencias):
        for t, obs in enumerate(trajectory(seq), start=1):
            ids[e, t] = mapa[(obs["n1"], obs["n2"], obs["n"])]
            recompensas[e, t] = 1 if obs["lider"] != -1 and obs["lider"] == referencias[preguntas[e]] else -1
    return estados, ids, recompensas


def entrenar_qlearning(estados, episodios, recompensas, lambda_, cada=10_000, nmax=NMAX,
                      guardar_historial=False):
    """Actualizaciones online, sin descuento y sin observar el futuro al actuar."""
    if not np.isfinite(lambda_) or lambda_ < 0 or cada < 1:
        raise ValueError("Costo no negativo y período positivo requeridos.")
    if episodios.shape != recompensas.shape or episodios.shape[1] != nmax + 1:
        raise ValueError("Cada episodio debe incluir n=0 y llegar al horizonte.")
    q = np.zeros((len(estados), 2), dtype=float)
    visitas = np.zeros(q.shape, dtype=np.int64)
    anteriores = acciones_codiciosas(q, estados, nmax)
    decisiones_libres = (estados[:, 0] > 0) & (estados[:, -1] < nmax)
    terminal = estados[:, -1] == nmax
    rng = np.random.default_rng(np.random.SeedSequence(SEMILLAS["qlearning"]).spawn(2)[1])
    puntos, cambios, valores, muestras = [], [], [], []
    politicas_control, conocidos_control = [], []
    muestras_acumuladas = 0
    for e in range(len(episodios)):
        for t in range(nmax + 1):
            s = episodios[e, t]
            # Restricciones antes de explorar: horizonte obliga a parar y sin
            # líder obliga a continuar. El desempate codicioso prefiere parar.
            if terminal[s]:
                a = 1
            elif not decisiones_libres[s]:
                a = 0
            elif rng.random() < .1:
                a = int(rng.integers(2))
            else:
                a = int(q[s, 1] >= q[s, 0])

            if a == 1:
                objetivo = float(recompensas[e, t])  # Terminal: no bootstrap.
            else:
                siguiente = episodios[e, t + 1]
                if terminal[siguiente]:
                    futuro = q[siguiente, 1]
                elif decisiones_libres[siguiente]:
                    futuro = max(q[siguiente, 0], q[siguiente, 1])
                else:
                    futuro = q[siguiente, 0]
                # Cada continuar paga una muestra; incluye n=0 e inválidas.
                objetivo = -lambda_ + futuro
            visitas[s, a] += 1
            q[s, a] += (objetivo - q[s, a]) / visitas[s, a]
            if a == 1:
                break
        # t es el número de muestras al parar. La acción terminal no consume
        # otra muestra y las inválidas ya están incluidas en ese contador.
        muestras_acumuladas += t
        if (e + 1) % cada == 0 or e + 1 == len(episodios):
            actuales = acciones_codiciosas(q, estados, nmax)
            puntos.append(e + 1)
            cambios.append(np.count_nonzero(actuales != anteriores))
            valores.append(q[0, 0])  # En (0,0,0) solo continuar es admisible.
            muestras.append(muestras_acumuladas)
            if guardar_historial:
                politicas_control.append(actuales.copy())
                conocidos_control.append(visitas.sum(axis=1) > 0)
            anteriores = actuales.copy()
    resultado = {"Q": q, "visitas_sa": visitas, "acciones": anteriores,
            "episodios_control": np.array(puntos), "cambios_accion": np.array(cambios),
            "valor_inicial_control": np.array(valores), "valor_inicial": q[0, 0],
            "muestras_control": np.array(muestras)}
    if guardar_historial:
        resultado.update(acciones_control=np.array(politicas_control),
                         conocidos_control=np.array(conocidos_control))
    return resultado


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banco", type=Path, default=Path("bank.npz"))
    p.add_argument("--seleccion", type=Path, default=Path("results/dp_val_seleccion.npz"))
    p.add_argument("--dp", type=Path, default=Path("results/dp_val.npz"))
    p.add_argument("--episodios", type=int, default=300_000)
    p.add_argument("--salida", type=Path, default=Path("results/qlearning_train.npz"))
    args = p.parse_args()
    if args.salida.exists():
        p.error("La salida debe ser nueva; no se sobrescribe entrenamiento.")
    hashes = {nombre: huella(ruta) for nombre, ruta in
              (("banco", args.banco), ("seleccion", args.seleccion), ("dp", args.dp))}
    # Solo se leen las identidades y pesos seleccionados; no se cargan costos,
    # desacuerdos, secuencias ni preguntas de validación o prueba.
    with np.load(args.seleccion, allow_pickle=False) as s:
        if s["sha256_resultados"].item() != hashes["dp"] or s["familias"].tolist() != ["dp"]:
            raise ValueError("La selección no corresponde a la DP base guardada.")
        if not np.array_equal(s["presupuestos"], [2, 4, 8]) or not s["cubierto"].all():
            raise ValueError("Se requieren las tres mezclas congeladas con cobertura.")
        pares, pesos = s["indices_interpolacion"][0], s["pesos_interpolacion"][0]
        elegidos = np.unique(pares[pesos > 0])
        parametros_seleccion = s["parametro"]
    campos_dp = ("parametro", "familia", "campos_estado", "estados_modelo", "acciones_modelo",
                 "valor_inicial", "indices_train", "n_secuencias_train", "semilla_modelo", "nmax",
                 "modelo", "dataset", "semillas", "semilla_division")
    with np.load(args.dp, allow_pickle=False) as archivo:
        dp = {k: archivo[k] for k in campos_dp}
    with np.load(args.banco, allow_pickle=False) as archivo:
        banco = {k: archivo[k] for k in ("answers", "ref", "idx_train", "modelo", "dataset", "semillas", "semilla_division")}
    if not np.array_equal(dp["parametro"], parametros_seleccion):
        raise ValueError("Parámetros distintos de los congelados.")
    if (dp["nmax"].item() != NMAX or not (dp["familia"] == "dp").all()
            or not (dp["campos_estado"] == np.array(CAMPOS_BASE)).all()
            or not (dp["indices_train"] == banco["idx_train"]).all()
            or not (dp["semilla_modelo"] == SEMILLAS["train_dp"]).all()):
        raise ValueError("La DP no corresponde al entrenamiento o representación base.")
    for campo in ("modelo", "dataset", "semillas", "semilla_division"):
        if not np.array_equal(dp[campo], banco[campo]):
            raise ValueError(f"Banco incompatible en {campo}.")
    nsec = np.unique(dp["n_secuencias_train"])
    if len(nsec) != 1:
        raise ValueError("Se requiere un modelo DP común a todos los lambda.")
    print("Reconstruyendo visitas del modelo original solo en entrenamiento...", flush=True)
    modelo = estimar_modelo(banco, n_secuencias=int(nsec[0]))
    claves = sorted(modelo["visitas"], key=lambda s: (s[-1], s))
    estados_dp = np.array(claves, dtype=np.int32)
    if not (dp["estados_modelo"] == estados_dp).all():
        raise ValueError("Los estados reconstruidos difieren del modelo congelado.")
    visitas_dp = np.array([modelo["visitas"][s] for s in claves])
    print(f"Preparando {args.episodios:,} episodios, semilla 5; solo idx_train...", flush=True)
    estados, episodios, recompensas = preparar_episodios(banco, args.episodios)
    mapa = {tuple(s): i for i, s in enumerate(estados)}
    ids_dp = np.array([mapa[s] for s in claves])
    libres_dp = (estados_dp[:, 0] > 0) & (estados_dp[:, -1] < NMAX)
    registros, coincidencias, coincidencias_libres, diferencias = [], [], [], []
    for i in elegidos:
        costo = float(dp["parametro"][i])
        print(f"Entrenando lambda={costo:.9f}...", flush=True)
        r = entrenar_qlearning(estados, episodios, recompensas, costo)
        iguales = r["acciones"][ids_dp] == dp["acciones_modelo"][i]
        acuerdo = np.average(iguales, weights=visitas_dp)
        acuerdo_libre = np.average(iguales[libres_dp], weights=visitas_dp[libres_dp])
        registros.append(r)
        coincidencias.append(acuerdo)
        coincidencias_libres.append(acuerdo_libre)
        diferencias.append(~iguales)
        print(f"  Q0={r['valor_inicial']:.6f}; V_DP={dp['valor_inicial'][i]:.6f}; "
              f"acciones={acuerdo:.4%} (libres {acuerdo_libre:.4%}); "
              f"difieren {np.count_nonzero(~iguales)} estados; últimos cambios={r['cambios_accion'][-5:].tolist()}", flush=True)
    salida = {k: np.stack([r[k] for r in registros]) for k in registros[0]}
    salida.update(lambda_=dp["parametro"][elegidos], indices_politicas_dp=elegidos,
                  estados=estados, campos=np.array(CAMPOS_BASE), nmax=NMAX, gamma=1., epsilon=.1,
                  alpha="1/visitas(s,a)", q_inicial=0., episodios_por_lambda=args.episodios,
                  semilla_muestreo=SEMILLAS["qlearning"], rng="SeedSequence(5).spawn(2): 0=episodios, 1=exploracion",
                  valor_inicial_dp=dp["valor_inicial"][elegidos], coincidencia_ponderada=np.array(coincidencias),
                  coincidencia_ponderada_libres=np.array(coincidencias_libres), estados_dp=estados_dp,
                  visitas_modelo_dp=visitas_dp, acciones_dp=dp["acciones_modelo"][elegidos],
                  difiere_dp=np.array(diferencias), visitas_sa_en_estados_dp=salida["visitas_sa"][:, ids_dp],
                  estabilizado=np.array([len(r["cambios_accion"]) >= 3 and not r["cambios_accion"][-3:].any() for r in registros]),
                  criterio_estabilidad="0 cambios en los ultimos 3 controles de 10000 episodios; universo fijo",
                  conjunto="train", indices_train=banco["idx_train"],
                  semilla_modelo=SEMILLAS["train_dp"], n_secuencias_modelo=int(nsec[0]),
                  presupuestos=np.array([2, 4, 8]), indices_mezclas_dp=pares, pesos_mezclas_dp=pesos,
                  creada_utc=datetime.now(timezone.utc).isoformat())
    for nombre, ruta in (("banco", args.banco), ("seleccion", args.seleccion), ("dp", args.dp)):
        if huella(ruta) != hashes[nombre]:
            raise RuntimeError(f"Cambió la fuente {nombre} durante el entrenamiento.")
        salida[nombre + "_ruta"] = str(ruta.resolve())
        salida[nombre + "_sha256"] = hashes[nombre]
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("xb") as archivo:
        np.savez_compressed(archivo, **salida)
    print(f"Guardado: {args.salida}", flush=True)


if __name__ == "__main__":
    main()
