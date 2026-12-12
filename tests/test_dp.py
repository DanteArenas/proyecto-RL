"""Comprobaciones de la representación compartida por estimación y DP."""

import unittest
from unittest.mock import patch

import numpy as np

from dp import CAMPOS_BASE, CAMPOS_N3, clave_estado, estado_inicial, estimar_modelo
from sim import CAMPOS, SEMILLAS, trajectory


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


class ModeloTests(unittest.TestCase):
    def test_conteos_exactos_y_uso_exclusivo_de_entrenamiento(self):
        # Mismo ID observado con referencias distintas: el estado agregado
        # debe estimar acuerdo 1/2, sin memorizar la etiqueta de cada pregunta.
        banco = {"answers": np.array([[0], [0], [-1]]),
                 "ref": np.array([0, 1, -1]), "idx_train": np.array([1, 0])}
        modelo = estimar_modelo(banco, n_secuencias=3)
        self.assertEqual(modelo["visitas"][(0, 0, 0)], 6)
        for n in range(1, 17):
            s = (n, 0, n)
            self.assertEqual(modelo["visitas"][s], 6)
            self.assertEqual(modelo["coincidencias"][s], 3)
            self.assertEqual(modelo["p_acuerdo"][s], .5)
            esperado = {(n + 1, 0, n + 1): 1.0} if n < 16 else {}
            self.assertEqual(modelo["P"][s], esperado)
        self.assertEqual(modelo["P"][(0, 0, 0)], {(1, 0, 1): 1.0})
        np.testing.assert_array_equal(modelo["indices_train"], [1, 0])
        self.assertFalse(np.shares_memory(modelo["indices_train"], banco["idx_train"]))

    def test_transicion_inicial_invalida_y_terminal_sin_lider(self):
        banco = {"answers": np.array([[-1, 0]]), "ref": np.array([0]),
                 "idx_train": np.array([0])}
        secuencias = np.array([[[-1] * 16, [0] * 16]])
        with patch("dp.generar_secuencias", return_value=secuencias) as generar:
            modelo = estimar_modelo(banco, n_secuencias=2)
        self.assertEqual(generar.call_args.kwargs["semilla"], SEMILLAS["train_dp"])
        self.assertEqual(modelo["P"][(0, 0, 0)], {(0, 0, 1): .5, (1, 0, 1): .5})
        for n in range(1, 17):
            self.assertEqual(modelo["p_acuerdo"][(0, 0, n)], 0)
            self.assertEqual(modelo["p_acuerdo"][(n, 0, n)], 1)
        self.assertEqual(modelo["P"][(0, 0, 16)], {})
        self.assertEqual(sum(sum(d.values()) for d in modelo["transiciones"].values()), 32)

    def test_reproducibilidad_y_proyeccion_de_n3(self):
        banco = {"answers": np.array([[0, 1, 2, -1]]), "ref": np.array([0]),
                 "idx_train": np.array([0])}
        base = estimar_modelo(banco, n_secuencias=20)
        repetido = estimar_modelo(banco, n_secuencias=20)
        ampliado = estimar_modelo(banco, campos=CAMPOS_N3, n_secuencias=20)
        for campo in ("visitas", "coincidencias", "transiciones", "p_acuerdo", "P"):
            self.assertEqual(base[campo], repetido[campo])
        for estado, cantidad in base["visitas"].items():
            estados_n3 = [s for s in ampliado["visitas"] if (s[0], s[1], s[-1]) == estado]
            self.assertEqual(cantidad, sum(ampliado["visitas"][s] for s in estados_n3))
            self.assertEqual(base["coincidencias"][estado],
                             sum(ampliado["coincidencias"][s] for s in estados_n3))
        for modelo in (base, ampliado):
            for n in range(17):
                self.assertEqual(sum(c for s, c in modelo["visitas"].items() if s[-1] == n), 20)
            for s, destinos in modelo["P"].items():
                if s[-1] < 16:
                    self.assertAlmostEqual(sum(destinos.values()), 1)
                    self.assertEqual(sum(modelo["transiciones"][s].values()), modelo["visitas"][s])
                    self.assertTrue(all(t[-1] == s[-1] + 1 for t in destinos))
                else:
                    self.assertEqual(destinos, {})

    def test_rechaza_entradas_invalidas(self):
        banco = {"answers": np.array([[0]]), "ref": np.array([0]),
                 "idx_train": np.array([0])}
        for cantidad in (0, -1, 1.5, True):
            with self.subTest(cantidad=cantidad), self.assertRaises(ValueError):
                estimar_modelo(banco, n_secuencias=cantidad)
        for indices in (np.array([], dtype=int), np.array([0, 0]), np.array([1])):
            with self.assertRaises(ValueError):
                estimar_modelo({**banco, "idx_train": indices})
        with self.assertRaises(ValueError):
            estimar_modelo({**banco, "ref": np.array([-1])})


if __name__ == "__main__":
    unittest.main()
