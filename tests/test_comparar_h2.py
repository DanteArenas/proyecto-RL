"""Regla de relevancia de H2 y reutilización del bootstrap pareado."""

import unittest
from unittest.mock import patch

import numpy as np

from analisis import comparar_selecciones
from comparar_h2 import veredictos_h2
from test_comparar_h1 import caso


class H2Tests(unittest.TestCase):
    def test_regla_incluye_limites_y_mejoras_negativas(self):
        intervalos = [[-.03, -.01], [-.001, .009], [.011, .02], [.005, .015], [.01, .02], [0, .01]]
        np.testing.assert_array_equal(veredictos_h2(intervalos),
            ["respaldada", "respaldada", "rechazada", "inconclusa", "inconclusa", "inconclusa"])

    def test_delta_base_menos_n3_sin_reseleccionar(self):
        base, sb = caso("asc")
        n3, sn = caso("dp")
        for r, s, nombre in ((base, sb, "dp"), (n3, sn, "dp_n3")):
            r["familia"] = np.array([nombre] * 3)
            s["familia"] = r["familia"].copy()
            s["familias"] = np.array([nombre])
        with (patch("analisis.frontera_pareto", side_effect=AssertionError("No reseleccionar")),
              patch("analisis.interpolar_presupuesto", side_effect=AssertionError("Pesos fijos"))):
            r = comparar_selecciones(base, n3, sb, sn, familias=("dp", "dp_n3"), n_replicas=50)
        np.testing.assert_allclose(r["delta"], .25)
        np.testing.assert_allclose(r["intervalos_95"], .25)
        np.testing.assert_array_equal(veredictos_h2(r["intervalos_95"]), ["rechazada"] * 3)

    def test_rechaza_intervalos_invalidos(self):
        for valores in ([[.02, .01]], [[np.nan, .01]], [.01, .02]):
            with self.assertRaises(ValueError):
                veredictos_h2(valores)


if __name__ == "__main__":
    unittest.main()
