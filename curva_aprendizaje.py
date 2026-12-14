"""Curvas de retorno en validación por muestras de entrenamiento consumidas.

Uso: python curva_aprendizaje.py
Repite Q-learning sin modificar su configuración y verifica identidad exacta.
DP usa prefijos anidados del muestreo original. Nunca carga ni evalúa prueba.
"""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, verificar_pareados
from baselines import NMAX
from dp import CAMPOS_BASE, estimar_modelo, resolver_dp
from evaluar_prueba import huella
from sim import CAMPOS, SEMILLAS, generar_secuencias, trayectorias, evaluar
from tabular import preparar_episodios, entrenar_qlearning, espacio_estados


TAMANOS_DP = np.array([1, 2, 5, 10, 20, 50, 100, 200])
NOMBRES_FIGURAS = ("curva_aprendizaje_3lambda", "curva_aprendizaje_6lambda")


class EvaluadorComun:
    """Cachea los índices de estado; conserva las reglas de politica_dp."""

    def __init__(self, banco, referencia):
        if referencia["conjunto"].item() != "val":
            raise ValueError("La curva solo admite secuencias de validación.")
        self.banco, self.referencia = banco, referencia
        self.estados = trayectorias(referencia["secuencias"])
        self.claves = espacio_estados(NMAX)
        # Cada estado de validación se traduce una sola vez al universo fijo.
        lookup = np.full((NMAX + 1,) * 3, -1, dtype=np.int32)
        lookup[tuple(self.claves.T)] = np.arange(len(self.claves))
        obs = self.estados
        self.ids = lookup[obs[..., CAMPOS.index("n1")], obs[..., CAMPOS.index("n2")], obs[..., CAMPOS.index("n")]]
        if (self.ids < 0).any():
            raise ValueError("Estado fuera de CAMPOS_BASE.")
        self.lider = obs[..., CAMPOS.index("n1")] > 0
        self.terminal = obs[..., CAMPOS.index("n")] == NMAX

    def ejecutar(self, acciones, conocidos):
        # Un estado sin visitas solicita parar con líder antes del horizonte;
        # sin líder continúa y en nmax para obligatoriamente, como politica_dp.
        respaldo = ~conocidos[self.ids] & self.lider & ~self.terminal
        paradas = ((acciones[self.ids] | ~conocidos[self.ids]) & self.lider) | self.terminal
        r = evaluar(self.banco, self.referencia["indices"], self.estados, paradas)
        r["sin_datos"] = np.take_along_axis(respaldo, (r["N"] - 1)[..., None], axis=-1)[..., 0]
        return r


def empaquetar(registros, referencia, lambdas, puntos, familia):
    """Aplana [lambda, punto] a configuraciones y verifica el pareo efectivo."""
    comunes = ("indices", "idx_original", "secuencias", "conjunto", "modelo", "dataset",
               "semillas", "semilla_division", "semilla_muestreo", "nmax", "n_secuencias",
               "muestras_banco", "con_reemplazo")
    salida = {k: referencia[k].copy() for k in comunes}
    salida.update({k: np.stack([r[k] for r in registros]) for k in ("N", "acuerdo", "acierto", "sin_datos")})
    cantidad = len(lambdas) * len(puntos)
    salida.update(familia=np.array([familia] * cantidad), parametro=np.repeat(lambdas, len(puntos)),
                  punto=np.tile(puntos, len(lambdas)), lambdas=lambdas.copy(), puntos=puntos.copy(),
                  configuraciones=np.arange(cantidad).reshape(len(lambdas), len(puntos)))
    verificar_pareados(referencia, salida)
    retorno = 2 * salida["acuerdo"].astype(float) - 1 - salida["parametro"][:, None, None] * salida["N"]
    salida["retorno_por_pregunta"] = retorno.mean(axis=-1)
    salida["retornos"] = salida["retorno_por_pregunta"].mean(axis=-1).reshape(len(lambdas), len(puntos))
    salida["cobertura_sin_datos"] = salida["sin_datos"].mean(axis=(1, 2)).reshape(len(lambdas), len(puntos))
    salida["pareo_verificado"] = True
    return salida


def curvas_qlearning(banco, original, evaluador):
    """Reentrena una sola vez por lambda; registra políticas, visitas y costo."""
    estados, episodios, recompensas = preparar_episodios(banco, 300_000)
    if not np.array_equal(estados, original["estados"]):
        raise ValueError("Cambió el universo de estados de Q-learning.")
    registros, historias = [], []
    for i, costo in enumerate(original["lambda_"]):
        print(f"Q-learning lambda={costo:.9f}: 300.000 episodios...", flush=True)
        historia = entrenar_qlearning(estados, episodios, recompensas, float(costo),
                                       cada=10_000, guardar_historial=True)
        # La instrumentación no cambia ni un bit de Q, visitas o acciones finales.
        for campo in ("Q", "visitas_sa", "acciones", "cambios_accion", "valor_inicial_control"):
            if not np.array_equal(historia[campo], original[campo][i]):
                raise RuntimeError(f"El reentrenamiento no reproduce {campo} para lambda={costo}.")
        consumidas = int(historia["visitas_sa"][:, 0].sum())
        if historia["muestras_control"][-1] != consumidas:
            raise RuntimeError("Las muestras acumuladas no coinciden con las acciones continuar.")
        for acciones, conocidos in zip(historia["acciones_control"], historia["conocidos_control"]):
            registros.append(evaluador.ejecutar(acciones, conocidos))
        historias.append(historia)
        print(f"  Q final idéntica; {consumidas:,} muestras consumidas.", flush=True)
    puntos = historias[0]["episodios_control"]
    salida = empaquetar(registros, evaluador.referencia, original["lambda_"], puntos, "qlearning")
    salida.update({k: np.stack([h[k] for h in historias]) for k in historias[0]})
    salida.update(estados=estados, campos=np.array(CAMPOS_BASE), identidad_q_final=True,
                  gamma=1., epsilon=.1, alpha="1/visitas(s,a)", q_inicial=0.,
                  semilla_entrenamiento=SEMILLAS["qlearning"], episodios_por_lambda=300_000,
                  muestras_entrenamiento=salida["muestras_control"],
                  indices_train=banco["idx_train"].copy())
    return salida


def curvas_dp(banco, original, evaluador):
    """Modelos entrenados con primeras m secuencias de las mismas 200."""
    completas = generar_secuencias(banco, banco["idx_train"], n_secuencias=200,
                                    nmax=NMAX, semilla=SEMILLAS["train_dp"])
    modelos = []
    for m in TAMANOS_DP:
        print(f"DP: prefijo anidado m={m}...", flush=True)
        modelos.append(estimar_modelo(banco, n_secuencias=int(m), secuencias=completas[:, :m]))
    # Guardar tablas de tamaños variables sin arrays object ni pickle.
    claves_modelos = [sorted(modelo["visitas"], key=lambda s: (s[-1], s)) for modelo in modelos]
    offsets = np.concatenate([[0], np.cumsum([len(k) for k in claves_modelos])])
    estados_modelos = np.array([s for claves in claves_modelos for s in claves], dtype=np.int32)
    mapa = {tuple(s): i for i, s in enumerate(evaluador.claves)}
    registros, acciones_guardadas, valores_guardados = [], [], []
    for i, costo in enumerate(original["lambda_"]):
        acciones_lambda, valores_lambda = [], []
        for j, modelo in enumerate(modelos):
            solucion = resolver_dp(modelo, float(costo))
            claves = claves_modelos[j]
            acciones = np.zeros(len(mapa), dtype=bool)
            conocidos = np.zeros(len(mapa), dtype=bool)
            for s in claves:
                acciones[mapa[s]], conocidos[mapa[s]] = solucion["acciones"][s], True
            registros.append(evaluador.ejecutar(acciones, conocidos))
            acciones_lambda.extend(solucion["acciones"][s] for s in claves)
            valores_lambda.extend(solucion["valores"][s] for s in claves)
            if TAMANOS_DP[j] == 200:
                fuente = evaluador.referencia
                k = original["indices_politicas_dp"][i]
                if (not np.array_equal(np.array(claves), fuente["estados_modelo"][k])
                        or not np.array_equal(np.array([solucion["acciones"][s] for s in claves]), fuente["acciones_modelo"][k])
                        or not np.array_equal(np.array([solucion["valores"][s] for s in claves]), fuente["valores_modelo"][k])):
                    raise RuntimeError("La DP con m=200 difiere de la DP congelada.")
        acciones_guardadas.append(acciones_lambda)
        valores_guardados.append(valores_lambda)
    salida = empaquetar(registros, evaluador.referencia, original["lambda_"], TAMANOS_DP, "dp")
    salida.update(estados_modelos=estados_modelos, modelos_offsets=offsets,
                  acciones_modelos=np.array(acciones_guardadas), valores_modelos=np.array(valores_guardados),
                  visitas_modelos=np.array([modelo["visitas"][s] for modelo, claves in zip(modelos, claves_modelos) for s in claves]),
                  secuencias_train=completas, indices_train=banco["idx_train"].copy(),
                  semilla_entrenamiento=SEMILLAS["train_dp"], prefijos_anidados=True, identidad_dp_200=True,
                  muestras_entrenamiento=len(banco["idx_train"]) * TAMANOS_DP * NMAX)
    return salida


def dibujar(q, dp, carpeta):
    """Curvas sin bandas: consumo real de Q y presupuesto 790*m*16 de DP."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carpeta = Path(carpeta)
    destinos = [carpeta / f"{nombre}.{ext}" for nombre in NOMBRES_FIGURAS for ext in ("png", "pdf")]
    if any(r.exists() for r in destinos):
        raise FileExistsError("No se sobrescriben curvas de aprendizaje.")
    carpeta.mkdir(parents=True, exist_ok=True)
    representativos = [int(np.argmin(abs(q["lambdas"] - costo))) for costo in (.000695, .0336, .0886)]
    with plt.rc_context({"font.size": 16, "axes.labelsize": 17, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "pdf.fonttype": 42, "ps.fonttype": 42}):
        for indices, nombre in ((representativos, NOMBRES_FIGURAS[0]), (list(range(6)), NOMBRES_FIGURAS[1])):
            filas = len(indices) // 3
            fig, axes = plt.subplots(filas, 3, figsize=(18, 5.5 * filas + .8), squeeze=False)
            try:
                for ax, i in zip(axes.flat, indices):
                    ax.plot(dp["muestras_entrenamiento"], dp["retornos"][i], color="#D55E00",
                            marker="D", linewidth=2.5, markersize=6, label="DP base")
                    ax.plot(q["muestras_entrenamiento"][i], q["retornos"][i], color="#0072B2",
                            marker="o", linewidth=2.3, markersize=3.5, label="Q-learning")
                    ax.set_xscale("log")
                    ax.set_title(f"λ = {q['lambdas'][i]:.6g}", fontsize=20, pad=12)
                    ax.set_xlabel("Muestras de entrenamiento consumidas")
                    ax.set_ylabel("Retorno en validación")
                    ax.grid(alpha=.22)
                    ax.set_axisbelow(True)
                    for lado in ("top", "right"):
                        ax.spines[lado].set_visible(False)
                handles, labels = axes.flat[0].get_legend_handles_labels()
                fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                           bbox_to_anchor=(.5, .055 if filas == 1 else .025), fontsize=18)
                fig.text(.06, .015 if filas == 1 else .008,
                         "Mismas 263 preguntas × 100 secuencias de validación · DP: prefijos anidados · Q: semilla 5, ε=0,1 · Sin prueba",
                         fontsize=12, color="#444444")
                fig.subplots_adjust(left=.06, right=.98, top=.90 if filas == 1 else .94,
                                    bottom=.25 if filas == 1 else .15, hspace=.48, wspace=.30)
                for ext in ("png", "pdf"):
                    with (carpeta / f"{nombre}.{ext}").open("xb") as archivo:
                        fig.savefig(archivo, format=ext, dpi=180, bbox_inches="tight", pad_inches=.15)
            finally:
                plt.close(fig)
    return destinos


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banco", type=Path, default=Path("bank.npz"))
    p.add_argument("--dp", type=Path, default=Path("results/dp_val.npz"))
    p.add_argument("--q", type=Path, default=Path("results/qlearning_train.npz"))
    p.add_argument("--salida-dir", type=Path, default=Path("results"))
    p.add_argument("--figuras", type=Path, default=Path("figuras"))
    args = p.parse_args()
    destinos = [args.salida_dir / f"curva_aprendizaje_{nombre}.npz" for nombre in ("qlearning", "dp")]
    csv_salida = args.salida_dir / "curva_aprendizaje_final.csv"
    figuras = [args.figuras / f"{nombre}.{ext}" for nombre in NOMBRES_FIGURAS for ext in ("png", "pdf")]
    if any(r.exists() for r in [*destinos, csv_salida, *figuras]):
        p.error("Todos los archivos de salida deben ser nuevos.")
    fuentes = {"banco": args.banco, "dp": args.dp, "q_original": args.q}
    hashes = {k: huella(r) for k, r in fuentes.items()}
    original = cargar_resultados(args.q)
    if (original["episodios_por_lambda"].item() != 300_000
            or original["semilla_muestreo"].item() != 5 or original["epsilon"].item() != .1
            or original["gamma"].item() != 1 or original["q_inicial"].item() != 0
            or original["alpha"].item() != "1/visitas(s,a)" or original["conjunto"].item() != "train"):
        raise ValueError("La configuración original no corresponde al experimento fijado.")
    for k in ("banco", "dp"):
        if hashes[k] != original[k + "_sha256"].item():
            raise ValueError(f"Cambió la fuente original: {k}.")
    seleccion = Path(original["seleccion_ruta"].item())
    if huella(seleccion) != original["seleccion_sha256"].item():
        raise ValueError("Cambió la selección que fijó los seis lambda.")
    fuentes["seleccion"], hashes["seleccion"] = seleccion, huella(seleccion)
    referencia = cargar_resultados(args.dp)
    # No carga idx_test: solo entrenamiento y etiquetas necesarias para val.
    with np.load(args.banco, allow_pickle=False) as archivo:
        banco = {k: archivo[k] for k in ("answers", "ref", "correcta", "idx_train", "idx_val", "idx_original")}
    if (not np.array_equal(banco["idx_train"], original["indices_train"])
            or not np.array_equal(referencia["indices"], banco["idx_val"])
            or np.intersect1d(banco["idx_train"], banco["idx_val"]).size):
        raise ValueError("Las particiones no coinciden con los experimentos originales.")
    if not np.array_equal(original["lambda_"], referencia["parametro"][original["indices_politicas_dp"]]):
        raise ValueError("Los lambda difieren de las políticas originales.")
    evaluador = EvaluadorComun(banco, referencia)
    q = curvas_qlearning(banco, original, evaluador)
    dp = curvas_dp(banco, original, evaluador)
    verificar_pareados(q, dp)
    # m=200 debe reproducir también las métricas originales de validación.
    for k in ("N", "acuerdo", "acierto", "sin_datos"):
        if not np.array_equal(dp[k][dp["configuraciones"][:, -1]], referencia[k][original["indices_politicas_dp"]]):
            raise RuntimeError(f"La evaluación DP final difiere en {k}.")
    procedencia = {"creada_utc": datetime.now(timezone.utc).isoformat()}
    for k, r in fuentes.items():
        if huella(r) != hashes[k]:
            raise RuntimeError(f"Cambió la fuente {k} durante el experimento.")
        procedencia[k + "_ruta"], procedencia[k + "_sha256"] = str(r.resolve()), hashes[k]
    args.salida_dir.mkdir(parents=True, exist_ok=True)
    for ruta, contenido in zip(destinos, (q, dp)):
        with ruta.open("xb") as archivo:
            np.savez_compressed(archivo, **contenido, **procedencia)
    with csv_salida.open("x", newline="") as archivo:
        writer = csv.writer(archivo, lineterminator="\n")
        writer.writerow(["lambda", "muestras_dp", "retorno_dp", "muestras_q", "retorno_q"])
        for i, costo in enumerate(q["lambdas"]):
            fila = [costo, int(dp["muestras_entrenamiento"][-1]), dp["retornos"][i, -1],
                    int(q["muestras_entrenamiento"][i, -1]), q["retornos"][i, -1]]
            writer.writerow(fila)
            print(fila, flush=True)
    for ruta in dibujar(q, dp, args.figuras):
        print(f"Figura: {ruta}")
    print("Identidad Q final y DP m=200 verificadas; pareo completo; fuentes intactas.")


if __name__ == "__main__":
    main()
