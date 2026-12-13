"""Verifica el signo, pareo e interpolación congelada de H1."""

import unittest

import numpy as np

from comparar_h1 import comparar_h1


def caso(familia):
    # La DP tiene un desacuerdo 0.25 menor para cada pregunta y cada política.
    acuerdos = []
    for n_correctas in ([1, 2, 3] if familia == "asc" else [2, 3, 4]):
        acuerdos.append(np.tile(np.arange(4) < n_correctas, (3, 1)))
    r = {
        "familia": np.array([familia] * 3), "parametro": np.array([1., 4., 8.]),
        "N": np.broadcast_to(np.array([1, 4, 8])[:, None, None], (3, 3, 4)).copy(),
        "acuerdo": np.array(acuerdos), "acierto": np.array(acuerdos),
        "indices": np.arange(3), "idx_original": np.arange(3),
        "secuencias": np.zeros((3, 4, 16), dtype=int), "conjunto": np.array("val"),
        "modelo": np.array("modelo"), "dataset": np.array("gsm"), "semillas": np.array([1]),
        "semilla_division": np.array(0), "semilla_muestreo": np.array(1),
        "nmax": np.array(16), "n_secuencias": np.array(4),
        "muestras_banco": np.array(64), "con_reemplazo": np.array(True),
    }
    s = {k: r[k].copy() for k in ("familia", "parametro", "indices", "idx_original", "conjunto")}
    s.update(familias=np.array([familia]), presupuestos=np.array([2., 4., 8.]),
             cubierto=np.ones((1, 3), dtype=bool),
             indices_interpolacion=np.array([[[0, 1], [1, 1], [2, 2]]]),
             pesos_interpolacion=np.array([[[2/3, 1/3], [1, 0], [1, 0]]]))
    return r, s


class H1Tests(unittest.TestCase):
    def test_signo_pesos_fijos_y_preguntas_pareadas(self):
        a, sa = caso("asc")
        d, sd = caso("dp")
        original = sa["pesos_interpolacion"].copy()
        r = comparar_h1(a, d, sa, sd, n_replicas=50)
        np.testing.assert_allclose(r["delta"], [.25] * 3)
        np.testing.assert_allclose(r["intervalos_95"], np.full((3, 2), .25))
        np.testing.assert_allclose(r["costos"], [[2, 2], [4, 4], [8, 8]])
        np.testing.assert_array_equal(sa["pesos_interpolacion"], original)
        np.testing.assert_allclose(r["replicas_delta"], .25)

    def test_no_fabrica_comparaciones_sin_cobertura(self):
        a, sa = caso("asc")
        d, sd = caso("dp")
        sd["cubierto"][0, 2] = False
        r = comparar_h1(a, d, sa, sd, n_replicas=10)
        self.assertFalse(r["cubierto"][2])
        self.assertTrue(np.isnan(r["delta"][2]))
        self.assertTrue(np.isnan(r["intervalos_95"][2]).all())

    def test_rechaza_pareo_incorrecto_y_prueba(self):
        a, sa = caso("asc")
        d, sd = caso("dp")
        d["secuencias"][0, 0, 0] = -1
        with self.assertRaises(ValueError):
            comparar_h1(a, d, sa, sd)
        d["secuencias"][0, 0, 0] = 0
        a["conjunto"] = d["conjunto"] = np.array("test")
        with self.assertRaises(ValueError):
            comparar_h1(a, d, sa, sd)


if __name__ == "__main__":
    unittest.main()
