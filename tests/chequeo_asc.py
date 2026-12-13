"""Compara el simulador con el evaluador original de AdaptiveConsistency.

Uso desde proyecto-RL, con el entorno activado: python tests/chequeo_asc.py
Usa las primeras 40 respuestas en su orden, sin remuestreo.

Resultado esperado con code-davinci-002/gsm/seed1 y umbral 0.95:
ASC: 1071/1318 (81.26 %); proyecto: 1073/1318 (81.41 %).
Ambos consumen 18200 muestras (13.808801 por pregunta).

La diferencia de accuracy NO proviene del criterio Beta: las paradas coinciden.
ASC desempata por primera aparición; el proyecto, por primera llegada al conteo.
Hay 10 líderes distintas por empate al final de las 40 muestras. Solo dos
cambian el acierto (índices originales 167 y 384), a favor del proyecto.
Este es un chequeo de reproducción, no una evaluación final en prueba.
"""

import argparse
import importlib.util
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from scipy.special import betaincc

# Al ejecutar el script dentro de tests/, Python necesita la raíz del proyecto
# para importar los módulos locales. Las rutas por defecto también parten de ahí.
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from data import a_float, leer_jsonl
from baselines import politica_asc
from sim import CAMPOS, cargar_banco, trayectorias, evaluar


def main():
    raiz = RAIZ
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banco", type=Path, default=raiz / "bank.npz")
    p.add_argument("--repo-asc", type=Path, default=raiz.parent / "AdaptiveConsistency")
    p.add_argument("--archivo", type=Path, default=raiz.parent / "AdaptiveConsistency" /
                   "adaptive_consistency_outputs/code-davinci-002/gsm/gsm_seed1.jsonl")
    p.add_argument("--umbral", type=float, default=0.95)
    args = p.parse_args()

    # Importamos el código original desde el checkout local, sin instalarlo ni
    # modificarlo. Su main se ejecutará para cada pregunta para comparar N.
    sys.path.insert(0, str(args.repo_asc.resolve()))
    from adaptive_consistency import AC, BetaStoppingCriteria

    spec = importlib.util.spec_from_file_location(
        "eval_asc_original", args.repo_asc / "scripts/eval_outputs.py"
    )
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.tqdm = lambda iterable, **kwargs: iterable  # Solo omite progreso.

    banco = cargar_banco(args.banco)
    filas = leer_jsonl(args.archivo)
    indices = banco["idx_original"]
    excluidas = banco["excluidas"]
    if not np.array_equal(np.sort(np.concatenate([indices, excluidas])), np.arange(len(filas))):
        raise ValueError("El banco y el JSONL deben contener las mismas preguntas.")

    # Verificamos también el contenido y el mapeo de IDs para no comparar
    # inadvertidamente un banco con otra semilla o archivo de generación.
    for q, i in enumerate(indices):
        valores = [a_float(x) for x in filas[i]["answers"]]
        mapa = {}
        ids = []
        for valor in valores:
            ids.append(-1 if valor is None else mapa.setdefault(valor, len(mapa)))
        if not np.array_equal(ids, banco["answers"][q]) or a_float(filas[i]["target"]) != banco["gold"][q]:
            raise ValueError(f"El banco no corresponde al JSONL en la pregunta {i}.")
    if any(len(f["answers"]) < 40 or len(f["scores"]) < 40 for f in filas):
        raise ValueError("Este chequeo requiere al menos 40 respuestas y scores por pregunta.")
    for i in excluidas:
        # El ajuste +40 solo es válido si ASC tampoco puede convertir ninguna
        # de estas respuestas; comprobamos esa premisa en lugar de asumirla.
        for x in filas[i]["answers"]:
            try:
                float(x)
            except (ValueError, TypeError):
                continue
            raise ValueError(f"ASC puede interpretar una respuesta de la pregunta excluida {i}.")

    estados = trayectorias(banco["answers"][:, None, :40])
    n1 = estados[..., CAMPOS.index("n1")]
    n2 = estados[..., CAMPOS.index("n2")]
    # Usamos la baseline del proyecto para que el chequeo verifique la misma
    # implementación que se utilizará en los experimentos.
    paradas = politica_asc(estados, args.umbral)
    res = evaluar(banco, np.arange(len(indices)), estados, paradas)
    criterio = BetaStoppingCriteria(args.umbral)

    # Contraste directo de las decisiones numéricas en todos los conteos vistos.
    pares = np.unique(np.stack([n1, n2], axis=-1).reshape(-1, 2), axis=0)
    for a, b in pares:
        if a == 0:
            continue
        decision = criterio.should_stop([0] * int(a) + [1] * int(b))["stop"]
        if decision != bool(betaincc(a + 1, b + 1, 0.5) >= args.umbral):
            raise AssertionError(f"El criterio Beta difiere en {(a, b)}.")

    ac = AC(max_gens=40, stop_criteria=criterio)
    resultados_originales = [original.main([fila], ac) for fila in filas]
    N_original = np.array([r[2] for r in resultados_originales])
    ok_original = np.array([r[0] for r in resultados_originales], dtype=bool)
    if not np.array_equal(res["N"][:, 0], N_original[indices]):
        raise AssertionError("Hay diferencias en los instantes de parada.")

    diferencias_lider = []
    diferencias_acierto = []
    for q, i in enumerate(indices):
        n = int(res["N"][q, 0])
        validas = []
        for x in filas[i]["answers"][:n]:
            try:
                validas.append(float(x))
            except (ValueError, TypeError):
                pass
        conteos = Counter(validas)
        lider_asc = conteos.most_common(1)[0][0] if validas else None
        valores_ids = list(dict.fromkeys(
            v for x in filas[i]["answers"] if (v := a_float(x)) is not None
        ))
        lider_id = int(estados[q, 0, n - 1, CAMPOS.index("lider")])
        lider_proyecto = valores_ids[lider_id] if lider_id != -1 else None
        if lider_proyecto != lider_asc:
            if n != 40 or conteos[lider_proyecto] != conteos[lider_asc]:
                raise AssertionError(f"Diferencia de líder no explicada por empate en {i}.")
            diferencias_lider.append(int(i))
        if bool(res["acierto"][q, 0]) != bool(ok_original[i]):
            if lider_proyecto == lider_asc:
                raise AssertionError(f"Diferencia de acierto sin cambio de líder en {i}.")
            diferencias_acierto.append(int(i))

    total = len(filas)
    muestras_proyecto = int(res["N"].sum()) + len(excluidas) * 40
    print(f"ASC original: {ok_original.sum()}/{total}, accuracy {ok_original.mean():.6%}, E[N] {N_original.mean():.6f}")
    print(f"Proyecto: {res['acierto'].sum()}/{total}, accuracy {res['acierto'].sum()/total:.6%}, E[N] {muestras_proyecto/total:.6f}")
    print(f"Muestras totales: ASC {N_original.sum()}, proyecto {muestras_proyecto}")
    print(f"Pares de conteos verificados: {len(pares)}")
    print(f"Líder distinta por empate: {diferencias_lider}")
    print(f"Acierto distinto por desempate: {diferencias_acierto}")
    print("OK: paradas iguales y diferencias de accuracy explicadas por desempates.")


if __name__ == "__main__":
    main()
