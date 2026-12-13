"""Integración de entrenamiento DP, validación pareada y guardado de políticas."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analisis import cargar_resultados, verificar_pareados
from dp import estimar_modelo, politica_dp
from experimentos import preparar_validacion, evaluar_dp, evaluar_baselines, guardar_resultados
from sim import evaluar


class IntegracionDPTests(unittest.TestCase):
    def banco(self):
        return {
            "answers": np.array([[0, 0, 1, -1], [1, 1, 0, -1], [0, 1, 0, -1]]),
            "correcta": np.array([[True, True, False, False], [True, True, False, False],
                                  [True, False, True, False]]),
            "ref": np.array([0, 1, 0]), "idx_train": np.array([0, 1]),
            "idx_val": np.array([2]), "idx_original": np.arange(3),
            "modelo": np.array("modelo"), "dataset": np.array("gsm"),
            "semillas": np.array([1]), "semilla_division": np.array(0),
        }

    def test_estima_una_vez_y_recupera_politicas_sin_entrenar(self):
        b = self.banco()
        indices, secuencias, estados = preparar_validacion(b, n_secuencias=3)
        with patch("experimentos.estimar_modelo", wraps=estimar_modelo) as estimar:
            registros = evaluar_dp(b, indices, estados, lambdas=[.001, 1], n_secuencias_train=4)
        estimar.assert_called_once()
        self.assertEqual(len(registros), 2)
        for r in registros:
            self.assertEqual(r["familia"], "dp")
            self.assertEqual(r["sin_datos"].shape, (1, 3))
            self.assertEqual(r["sin_datos"].dtype, np.bool_)
        with tempfile.TemporaryDirectory() as tmp:
            salida = guardar_resultados(b, indices, secuencias, registros, Path(tmp) / "dp.npz")
            recuperados = cargar_resultados(salida)
            self.assertTrue(all(not a.dtype.hasobject for a in recuperados.values()))
            for i, registro in enumerate(registros):
                solucion = {
                    "campos": tuple(recuperados["campos_estado"][i].tolist()),
                    "nmax": int(recuperados["nmax"]),
                    "acciones": {tuple(s.tolist()): bool(a) for s, a in zip(
                        recuperados["estados_modelo"][i], recuperados["acciones_modelo"][i])},
                }
                paradas, respaldo = politica_dp(estados, solucion)
                r = evaluar(b, indices, estados, paradas)
                for campo in ("N", "acuerdo", "acierto"):
                    np.testing.assert_array_equal(r[campo], registro[campo])
                efectivo = np.take_along_axis(respaldo, (r["N"] - 1)[..., None], axis=-1)[..., 0]
                np.testing.assert_array_equal(efectivo, recuperados["sin_datos"][i])
            base = evaluar_baselines(b, indices, estados)
            ruta_base = guardar_resultados(b, indices, secuencias, base, Path(tmp) / "base.npz")
            self.assertTrue(verificar_pareados(cargar_resultados(ruta_base), recuperados))

    def test_rechaza_indices_de_otro_conjunto_y_grillas_invalidas(self):
        b = self.banco()
        indices, _, estados = preparar_validacion(b, n_secuencias=2)
        with self.assertRaises(ValueError):
            evaluar_dp(b, b["idx_train"], estados, n_secuencias_train=1)
        for costos in ([], [-1], [np.nan], [1, 1]):
            with self.subTest(costos=costos), self.assertRaises(ValueError):
                evaluar_dp(b, indices, estados, lambdas=costos, n_secuencias_train=1)


if __name__ == "__main__":
    unittest.main()
