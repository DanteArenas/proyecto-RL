"""Restricciones, recompensa, costos y aislamiento del Q-learning tabular."""

import unittest
from unittest.mock import patch, Mock

import numpy as np

from tabular import espacio_estados, acciones_codiciosas, preparar_episodios, entrenar_qlearning


class TabularTests(unittest.TestCase):
    def test_acciones_admisibles_y_desempate(self):
        estados = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1], [0, 0, 2], [2, 0, 2]])
        np.testing.assert_array_equal(acciones_codiciosas(np.zeros((5, 2)), estados, 2),
                                      [False, False, True, True, True])

    def test_invalidas_cuestan_y_terminal_sin_lider_vale_menos_uno(self):
        banco = {"answers": np.array([[-1]]), "ref": np.array([0]), "idx_train": np.array([0])}
        estados, episodios, recompensas = preparar_episodios(banco, 2, nmax=1)
        r = entrenar_qlearning(estados, episodios, recompensas, .2, cada=1, nmax=1)
        # Primer objetivo inicial -.2; segundo -.2 + Q(terminal,parar) = -1.2.
        self.assertAlmostEqual(r["valor_inicial"], -.7)
        s = int(episodios[0, 1])
        self.assertEqual(r["Q"][s, 1], -1.)
        self.assertEqual(r["visitas_sa"][0, 1], 0)
        self.assertEqual(r["visitas_sa"][s, 0], 0)
        self.assertEqual(r["visitas_sa"][0, 0], 2)
        self.assertEqual(r["visitas_sa"][s, 1], 2)

    def test_recompensa_positiva_y_max_solo_sobre_acciones_legales(self):
        banco = {"answers": np.array([[0]]), "ref": np.array([0]), "idx_train": np.array([0])}
        estados, episodios, recompensas = preparar_episodios(banco, 1000, nmax=1)
        r = entrenar_qlearning(estados, episodios, recompensas, 2., cada=100, nmax=1)
        # Aunque Q(parar) ilegal sea 0, el valor inicial es Q(continuar)<0.
        self.assertAlmostEqual(r["valor_inicial"], -1.001)
        self.assertEqual(r["visitas_sa"][0, 0], 1000)
        self.assertFalse(r["acciones"][0])

    def test_preparacion_respeta_lider_empates_y_campo_base(self):
        banco = {"answers": np.array([[0, 1, 1, 0]]), "ref": np.array([0]), "idx_train": np.array([0])}
        rng = Mock()
        rng.integers.side_effect = [np.array([0]), np.array([[0, 1, 2, 3]])]
        with patch("tabular.np.random.default_rng", return_value=rng):
            estados, episodios, recompensas = preparar_episodios(banco, 1, nmax=4)
        np.testing.assert_array_equal(estados[episodios[0]],
                                      [[0,0,0], [1,0,1], [1,1,2], [2,1,3], [2,2,4]])
        np.testing.assert_array_equal(recompensas[0], [-1, 1, 1, -1, -1])

    def test_solo_train_reproducible_y_cuenta_cambios_universo_fijo(self):
        banco = {"answers": np.array([[0, -1], [1, 2]]), "ref": np.array([0, 2]), "idx_train": np.array([0])}
        a = preparar_episodios(banco, 50, nmax=3)
        otro = {**banco, "answers": np.array([[0, -1], [8, 9]]), "ref": np.array([0, 9])}
        b = preparar_episodios(otro, 50, nmax=3)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        r = entrenar_qlearning(*a, .1, cada=10, nmax=3)
        s = entrenar_qlearning(*b, .1, cada=10, nmax=3)
        for k in r:
            np.testing.assert_array_equal(r[k], s[k])
        np.testing.assert_array_equal(r["episodios_control"], [10, 20, 30, 40, 50])
        self.assertEqual(r["visitas_sa"][0, 0], 50)


if __name__ == "__main__":
    unittest.main()
