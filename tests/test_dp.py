"""Comprobaciones de la representación compartida por estimación y DP."""

import unittest

import numpy as np

from dp import CAMPOS_BASE, CAMPOS_N3, clave_estado, estado_inicial
from sim import CAMPOS, trajectory


class EstadoTests(unittest.TestCase):
    def test_diccionario_y_vector_producen_la_misma_clave(self):
        for obs in trajectory([0, 1, -1, 2, 0, 1, 0]):
            vector = np.array([obs[c] for c in CAMPOS], dtype=np.int32)
            self.assertEqual(clave_estado(obs), clave_estado(vector))
            self.assertEqual(clave_estado(obs, CAMPOS_N3), clave_estado(vector, CAMPOS_N3))
        self.assertEqual(clave_estado(obs), (3, 2, 7))
        self.assertEqual(clave_estado(obs, CAMPOS_N3), (3, 2, 1, 7))

    def test_estado_inicial_y_muestras_invalidas(self):
        self.assertEqual(estado_inicial(), (0, 0, 0))
        self.assertEqual(estado_inicial(CAMPOS_N3), (0, 0, 0, 0))
        estados = [clave_estado(obs) for obs in trajectory([-1, -1, 0])]
        self.assertEqual(estados, [(0, 0, 1), (0, 0, 2), (1, 0, 3)])

    def test_ignora_identidad_y_etiquetas(self):
        obs = {"n1": 3, "n2": 2, "n3": 1, "n": 8, "lider": 0, "ref": 0, "gold": 18}
        otra = {**obs, "lider": 7, "ref": 4, "gold": 100}
        self.assertEqual(clave_estado(obs), clave_estado(otra))
        self.assertEqual(clave_estado(obs, CAMPOS_N3), clave_estado(otra, CAMPOS_N3))
        self.assertEqual(obs["lider"], 0)

    def test_rechaza_representaciones_y_conteos_incoherentes(self):
        obs = {"n1": 2, "n2": 1, "n3": 0, "n": 3}
        for cambios in [{"n1": -1}, {"n1": 1.5}, {"n1": 0}, {"n": 2}]:
            with self.subTest(cambios=cambios), self.assertRaises(ValueError):
                clave_estado({**obs, **cambios})
        with self.assertRaises(ValueError):
            clave_estado(obs, ("n1", "ref", "n"))
        with self.assertRaises(ValueError):
            clave_estado(np.zeros((2, len(CAMPOS)), dtype=int))
        with self.assertRaises(ValueError):
            clave_estado({**obs, "n3": 2}, CAMPOS_N3)


if __name__ == "__main__":
    unittest.main()
