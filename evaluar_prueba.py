"""Primera evaluación en prueba: solo ejecución de configuraciones congeladas.

Uso: python evaluar_prueba.py
Verifica hashes antes de cargar el banco. No selecciona, interpola, reestima
modelos, resuelve DP ni calcula H1/H2. Las salidas deben ser nuevas.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from analisis import cargar_resultados, cargar_seleccion, verificar_pareados
from baselines import politica_sc, politica_margen, politica_asc
from dp import politica_dp
from sim import SEMILLAS, cargar_banco, generar_secuencias, trayectorias, evaluar


def huella(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def verificar_congelacion(carpeta=Path("results")):
    """Detiene el flujo si una selección o fuente falta o cambió desde H1/H2."""
    carpeta = Path(carpeta)
    informes = {k: cargar_resultados(carpeta / f'{k}_val.npz') for k in ("h1", "h2")}
    grupos = (
        ("baselines", {"sc", "margen", "asc"}, [("h1", "seleccion_baselines")]),
        ("dp", {"dp"}, [("h1", "seleccion_dp"), ("h2", "seleccion_base")]),
        ("dp_n3", {"dp_n3"}, [("h2", "seleccion_n3")]),
    )
    manifiesto = {"verificado_utc": datetime.now(timezone.utc).isoformat(), "entradas": {}}
    for k in informes:
        ruta = carpeta / f'{k}_val.npz'
        manifiesto["entradas"][k] = {"ruta": str(ruta.resolve()), "sha256": huella(ruta)}
    fuentes = {}
    for nombre, familias, referencias in grupos:
        ruta = carpeta / f'{nombre}_val_seleccion.npz'
        digest = huella(ruta)  # Si falta, FileNotFoundError detiene antes del banco.
        for informe, prefijo in referencias:
            if digest != informes[informe][prefijo + "_sha256"].item():
                raise ValueError(f"Cambió la selección {ruta}; se cancela prueba.")
        seleccion = cargar_seleccion(ruta)
        if set(seleccion["familias"].tolist()) != familias:
            raise ValueError(f"Faltan familias congeladas en {ruta}.")
        fuente = carpeta / f'{nombre}_val.npz'
        if huella(fuente) != seleccion["sha256_resultados"].item():
            raise ValueError(f"Cambió el archivo de políticas {fuente}.")
        validacion = cargar_resultados(fuente)
        if validacion["conjunto"].item() != "val":
            raise ValueError("Las políticas deben proceder de validación.")
        for campo in ("familia", "parametro", "indices", "idx_original"):
            if not np.array_equal(seleccion[campo], validacion[campo]):
                raise ValueError(f"Identidades incompatibles en {fuente}: {campo}.")
        fuentes[nombre] = validacion
        for etiqueta, archivo in ((nombre + "_seleccion", ruta), (nombre + "_val", fuente)):
            manifiesto["entradas"][etiqueta] = {
                "ruta": str(archivo.resolve()), "sha256": huella(archivo),
            }
    return fuentes, manifiesto


def evaluar_guardadas(banco, indices, estados, fuente):
    """Ejecuta todas las configuraciones fuente, en su orden original."""
    Ns, acuerdos, aciertos, respaldos = [], [], [], []
    for i, (familia, parametro) in enumerate(zip(fuente["familia"], fuente["parametro"])):
        if familia in ("dp", "dp_n3"):
            solucion = {
                "campos": tuple(fuente["campos_estado"][i].tolist()),
                "nmax": int(fuente["nmax"]),
                "acciones": {tuple(s.tolist()): a for s, a in zip(
                    fuente["estados_modelo"][i], fuente["acciones_modelo"][i])},
            }
            paradas, sin_datos = politica_dp(estados, solucion)
        else:
            funciones = {"sc": politica_sc, "margen": politica_margen, "asc": politica_asc}
            if familia not in funciones:
                raise ValueError(f"Familia desconocida: {familia}.")
            if familia in ("sc", "margen"):
                if parametro != int(parametro):
                    raise ValueError("El presupuesto o margen guardado debe ser entero.")
                parametro = int(parametro)
            paradas = funciones[familia](estados, parametro)
            sin_datos = np.zeros(paradas.shape, dtype=bool)
        r = evaluar(banco, indices, estados, paradas)
        Ns.append(r["N"])
        acuerdos.append(r["acuerdo"])
        aciertos.append(r["acierto"])
        respaldos.append(np.take_along_axis(sin_datos, (r["N"] - 1)[..., None], axis=-1)[..., 0])
    return {"familia": fuente["familia"].copy(), "parametro": fuente["parametro"].copy(),
            "N": np.stack(Ns), "acuerdo": np.stack(acuerdos), "acierto": np.stack(aciertos),
            "sin_datos": np.stack(respaldos)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banco", type=Path, default=Path("bank.npz"))
    p.add_argument("--validacion", type=Path, default=Path("results"))
    p.add_argument("--salida-dir", type=Path, default=Path("results/prueba"))
    args = p.parse_args()
    if args.salida_dir.exists():
        p.error("El directorio de salida debe ser nuevo; no se sobrescribe una evaluación.")

    # Esta barrera precede a cualquier lectura del banco o de idx_test.
    fuentes, manifiesto = verificar_congelacion(args.validacion)
    print("Hashes de todas las selecciones y políticas verificados antes de abrir prueba.", flush=True)
    args.salida_dir.mkdir(parents=True, exist_ok=False)
    manifiesto.update(n_secuencias=100, nmax=16, semilla_muestreo=SEMILLAS["test"], con_reemplazo=True)
    with (args.salida_dir / "preflight.json").open("x") as f:
        json.dump(manifiesto, f, indent=2, ensure_ascii=False)

    banco = cargar_banco(args.banco)
    hash_banco = huella(args.banco)
    for fuente in fuentes.values():
        for campo in ("modelo", "dataset", "semillas", "semilla_division"):
            if not np.array_equal(banco[campo], fuente[campo]):
                raise ValueError(f"El banco no corresponde a las políticas en {campo}.")
        if fuente["nmax"].item() != 16 or fuente["muestras_banco"].item() != banco["answers"].shape[1]:
            raise ValueError("El banco o horizonte no corresponden a las políticas.")
        if "indices_train" in fuente and not (fuente["indices_train"] == banco["idx_train"]).all():
            raise ValueError("El entrenamiento de las políticas no coincide con el banco.")
    indices = banco["idx_test"].copy()
    if np.intersect1d(indices, banco["idx_train"]).size or np.intersect1d(indices, banco["idx_val"]).size:
        raise ValueError("Las preguntas de prueba deben ser disjuntas de entrenamiento y validación.")
    secuencias = generar_secuencias(banco, indices, n_secuencias=100, nmax=16, semilla=SEMILLAS["test"])
    estados = trayectorias(secuencias)
    print(f"Prueba: {len(indices)} preguntas × 100 secuencias × 16 muestras; semilla 2.", flush=True)
    comunes = {
        "indices": indices, "idx_original": banco["idx_original"][indices],
        "secuencias": secuencias, "conjunto": "test", "n_secuencias": 100, "nmax": 16,
        "semilla_muestreo": SEMILLAS["test"], "con_reemplazo": True,
        "muestras_banco": banco["answers"].shape[1], "banco_sha256": hash_banco,
        **{k: banco[k] for k in ("modelo", "dataset", "semillas", "semilla_division")},
    }
    rutas = []
    referencia = None
    for nombre, fuente in fuentes.items():
        print(f"Evaluando {nombre}: {len(fuente['familia'])} configuraciones...", flush=True)
        resultado = {**evaluar_guardadas(banco, indices, estados, fuente), **comunes}
        for etiqueta in (nombre + "_val", nombre + "_seleccion"):
            resultado[etiqueta + "_ruta"] = manifiesto["entradas"][etiqueta]["ruta"]
            resultado[etiqueta + "_sha256"] = manifiesto["entradas"][etiqueta]["sha256"]
        if referencia is not None:
            verificar_pareados(referencia, resultado)
        referencia = resultado
        ruta = args.salida_dir / f'{nombre}_test.npz'
        with ruta.open("xb") as f:
            np.savez_compressed(f, **resultado)
        rutas.append(str(ruta))
        for familia in dict.fromkeys(resultado["familia"].tolist()):
            costos = resultado["N"][resultado["familia"] == familia].mean(axis=(1, 2))
            print(f"  {familia}: E[N] entre {costos.min():.6f} y {costos.max():.6f}", flush=True)

    # Solo se auditan integridad y pareo; no se selecciona ni interpola en test.
    for entrada in manifiesto["entradas"].values():
        if huella(entrada["ruta"]) != entrada["sha256"]:
            raise RuntimeError("Una selección o fuente cambió durante la evaluación.")
    if huella(args.banco) != hash_banco:
        raise RuntimeError("El banco cambió durante la evaluación.")
    with (args.salida_dir / "finalizacion.json").open("x") as f:
        json.dump({"finalizado_utc": datetime.now(timezone.utc).isoformat(), "pareo_verificado": True,
                   "salidas": {r: huella(r) for r in rutas}}, f, indent=2)
    print("Guardado completo; pareo verificado y fuentes intactas.")


if __name__ == "__main__":
    main()
