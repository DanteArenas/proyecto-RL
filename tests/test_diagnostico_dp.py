"""Diagnóstico con políticas fijas, primera muestra y respaldo en N-1."""

import unittest
from unittest.mock import patch

import numpy as np

from diagnostico_dp import diagnosticar_brecha
from dp import CAMPOS_BASE
from sim import SEMILLAS, generar_secuencias


def caso():
    banco = {
        "answers": np.array([[0, -1]]), "ref": np.array([0]),
        "correcta": np.array([[True, False]]), "idx_train": np.array([0]),
        "idx_original": np.array([7]), "modelo": np.array("modelo"),
        "dataset": np.array("gsm"), "semillas": np.array([1]), "semilla_division": np.array(0),
    }
    politicas = {
        "familia": np.array(["dp", "dp"]), "parametro": np.array([.1, .2]),
        "campos_estado": np.array([CAMPOS_BASE, CAMPOS_BASE]),
        "indices_train": np.array([[0], [0]]), "semilla_modelo": np.array([3, 3]),
        "n_secuencias_train": np.array([200, 200]), "nmax": np.array(3),
        "muestras_banco": np.array(2),
        "estados_modelo": np.array([[[0, 0, 0], [1, 0, 1]]] * 2),
        "acciones_modelo": np.array([[False, True]] * 2),
        "valores_modelo": np.array([[.5, 1], [.3, 1]]), "valor_inicial": np.array([.5, .3]),
        **{k: banco[k] for k in ("modelo", "dataset", "semillas", "semilla_division")},
    }
    return banco, politicas


class DiagnosticoTests(unittest.TestCase):
    def test_retorno_y_cobertura_solo_en_parada_sin_reentrenar(self):
        b, p = caso()
        seq = np.array([[[0, 0, 0], [-1, 0, 0], [-1, -1, -1]]])
        with (patch("diagnostico_dp.generar_secuencias", return_value=seq) as generar,
              patch("dp.estimar_modelo", side_effect=AssertionError("No reestimar")),
              patch("dp.resolver_dp", side_effect=AssertionError("No resolver otra vez"))):
            r = diagnosticar_brecha(b, p, n_secuencias=3)
        generar.assert_called_once()
        self.assertEqual(generar.call_args.kwargs["semilla"], SEMILLAS["train_eval"])
        np.testing.assert_array_equal(generar.call_args.args[1], b["idx_train"])
        np.testing.assert_array_equal(r["N"], [[[1, 2, 3]]] * 2)
        np.testing.assert_array_equal(r["sin_datos"], [[[False, True, False]]] * 2)
        np.testing.assert_allclose(r["observado"], [1 / 3 - .1 * 2, 1 / 3 - .2 * 2])
        np.testing.assert_allclose(r["brecha"], r["predicho"] - r["observado"])
        np.testing.assert_allclose(r["cobertura_sin_datos"], [1 / 3, 1 / 3])
        np.testing.assert_array_equal(r["paradas_sin_datos"], [1, 1])

    def test_sorteos_nuevos_reproducibles(self):
        b, p = caso()
        r1 = diagnosticar_brecha(b, p, n_secuencias=10)
        r2 = diagnosticar_brecha(b, p, n_secuencias=10)
        np.testing.assert_array_equal(r1["secuencias"], r2["secuencias"])
        usadas_en_otro_sorteo = generar_secuencias(b, b["idx_train"], 10, 3, semilla=3)
        self.assertFalse(np.array_equal(r1["secuencias"], usadas_en_otro_sorteo))

    def test_rechaza_semilla_de_estimacion_y_otra_representacion(self):
        b, p = caso()
        with self.assertRaises(ValueError):
            diagnosticar_brecha(b, {**p, "semilla_modelo": np.array([4, 4])})
        with self.assertRaises(ValueError):
            diagnosticar_brecha(b, {**p, "familia": np.array(["dp_n3", "dp_n3"])})
        with self.assertRaises(ValueError):
            diagnosticar_brecha(b, {**p, "indices_train": np.array([[1], [1]])})


if __name__ == "__main__":
    unittest.main()
