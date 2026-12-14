"""Instrumentación sin cambios de Q, prefijos anidados y respaldo común."""

import unittest
from unittest.mock import patch

import numpy as np

from curva_aprendizaje import EvaluadorComun
from dp import CAMPOS_BASE, estimar_modelo, politica_dp
from sim import generar_secuencias, SEMILLAS, trayectorias, evaluar
from tabular import preparar_episodios, entrenar_qlearning


class CurvaAprendizajeTests(unittest.TestCase):
    def test_historial_no_cambia_q_ni_rng_y_cuenta_muestras(self):
        banco = {"answers": np.array([[0, 1, -1]]), "ref": np.array([0]), "idx_train": np.array([0])}
        estados, episodios, recompensas = preparar_episodios(banco, 200, nmax=4)
        a = entrenar_qlearning(estados, episodios, recompensas, .1, cada=20, nmax=4)
        b = entrenar_qlearning(estados, episodios, recompensas, .1, cada=20, nmax=4, guardar_historial=True)
        for campo in a:
            np.testing.assert_array_equal(a[campo], b[campo])
        self.assertEqual(b["muestras_control"][-1], b["visitas_sa"][:, 0].sum())
        self.assertTrue((np.diff(b["muestras_control"]) >= 20).all())
        np.testing.assert_array_equal(b["acciones_control"][-1], b["acciones"])
        np.testing.assert_array_equal(b["conocidos_control"][-1], b["visitas_sa"].sum(axis=1) > 0)

    def test_invalidas_y_primera_muestra_en_consumo_acumulado(self):
        banco = {"answers": np.array([[-1]]), "ref": np.array([0]), "idx_train": np.array([0])}
        estados, episodios, recompensas = preparar_episodios(banco, 6, nmax=4)
        r = entrenar_qlearning(estados, episodios, recompensas, .1, cada=2, nmax=4, guardar_historial=True)
        np.testing.assert_array_equal(r["muestras_control"], [8, 16, 24])

    def test_prefijos_sin_nuevo_sorteo_y_modelo_completo_identico(self):
        banco = {"answers": np.array([[0, 1, -1], [2, 2, 3]]), "ref": np.array([0, 2]), "idx_train": np.array([1, 0])}
        completas = generar_secuencias(banco, banco["idx_train"], n_secuencias=3,
                                       nmax=16, semilla=SEMILLAS["train_dp"])
        original = estimar_modelo(banco, n_secuencias=3)
        with patch("dp.generar_secuencias", side_effect=AssertionError("No volver a sortear")):
            pequeno = estimar_modelo(banco, n_secuencias=1, secuencias=completas[:, :1])
            grande = estimar_modelo(banco, n_secuencias=3, secuencias=completas)
        for campo in ("visitas", "coincidencias", "transiciones", "p_acuerdo", "P"):
            self.assertEqual(grande[campo], original[campo])
        self.assertEqual(pequeno["visitas"][(0, 0, 0)], 2)
        for s, visitas in pequeno["visitas"].items():
            self.assertLessEqual(visitas, grande["visitas"][s])
        with self.assertRaises(ValueError):
            estimar_modelo(banco, n_secuencias=1, secuencias=np.full((2,1,16), 99))

    def test_cache_equivale_a_politica_dp_y_mide_respaldo_en_parada(self):
        secuencias = np.array([[[-1]*16, [0,1,1,0] + [0]*12, [-1,0] + [0]*14]])
        banco = {"answers": np.array([[0,1,-1]]), "correcta": np.array([[True,False,False]]), "ref": np.array([0])}
        ref = {"conjunto": np.array("val"), "secuencias": secuencias, "indices": np.array([0])}
        ev = EvaluadorComun(banco, ref)
        acciones = (np.arange(len(ev.claves)) % 3 == 0)
        conocidos = (np.arange(len(ev.claves)) % 4 == 0)
        solucion = {"campos": CAMPOS_BASE, "nmax":16,
                    "acciones": {tuple(s): a for s,a,c in zip(ev.claves, acciones, conocidos) if c}}
        estados = trayectorias(secuencias)
        paradas, respaldo = politica_dp(estados, solucion)
        esperado = evaluar(banco, [0], estados, paradas)
        esperado["sin_datos"] = np.take_along_axis(respaldo, (esperado["N"]-1)[...,None], axis=-1)[...,0]
        resultado = ev.ejecutar(acciones, conocidos)
        for campo in esperado:
            np.testing.assert_array_equal(resultado[campo], esperado[campo])
        self.assertFalse(resultado["sin_datos"][0,0])

    def test_cache_rechaza_prueba(self):
        with self.assertRaisesRegex(ValueError, "validación"):
            EvaluadorComun({}, {"conjunto": np.array("test")})


if __name__ == "__main__":
    unittest.main()
