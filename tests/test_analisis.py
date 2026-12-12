"""Regresión de las decisiones numéricas que se congelarán antes de prueba.

Ejecutar: python -m unittest discover -s tests -v
"""

from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analisis import (
    bootstrap_pareado, cargar_seleccion, frontera_pareto, guardar_seleccion,
    interpolar_presupuesto, main, resumir_resultados, verificar_pareados,
)


def resultados_prueba():
    """Resultados pequeños con una familia con cobertura y otra sin ella."""
    acuerdo = np.array([
        [[True, False], [False, True]],
        [[True, True], [True, False]],
        [[True, True], [True, True]],
        [[True, True], [True, False]],
    ])
    return {
        "N": np.broadcast_to(np.array([1, 4, 8, 3])[:, None, None], (4, 2, 2)).copy(),
        "acuerdo": acuerdo,
        "acierto": ~acuerdo,
        "familia": np.array(["sc", "sc", "sc", "margen"]),
        "parametro": np.array([1., 4., 8., 2.]),
        "indices": np.array([5, 8]), "idx_original": np.array([6, 9]),
        "secuencias": np.zeros((2, 2, 16), dtype=np.int32),
        "conjunto": np.array("val"), "modelo": np.array("modelo"),
        "dataset": np.array("gsm"), "semillas": np.array([1]),
        "semilla_division": np.array(0), "semilla_muestreo": np.array(1),
        "nmax": np.array(16), "n_secuencias": np.array(2),
        "muestras_banco": np.array(64), "con_reemplazo": np.array(True),
    }


class ResumenParetoTests(unittest.TestCase):
    def test_resumen_conserva_orden_y_distingue_metricas(self):
        r = resultados_prueba()
        s = resumir_resultados(r)
        np.testing.assert_array_equal(s["costos"], [1, 4, 8, 3])
        np.testing.assert_array_equal(s["desacuerdos"], [.5, .25, 0, .25])
        np.testing.assert_array_equal(s["errores_gsm8k"], [.5, .75, 1, .75])

    def test_pareto_empates_dominancia_estricta_y_orden(self):
        indices = frontera_pareto([3, 1, 2, 2, 4, 2], [.1, .3, .2, .25, .2, .2])
        np.testing.assert_array_equal(indices, [1, 2, 5, 0])
        np.testing.assert_array_equal(frontera_pareto([1, 1, 2], [.2, .1, .1]), [1])
        self.assertEqual(frontera_pareto([], []).size, 0)


class InterpolacionTests(unittest.TestCase):
    def test_pesos_valor_y_indices(self):
        r = interpolar_presupuesto([1, 4, 8], [.5, .25, 0], 2)
        np.testing.assert_array_equal(r["indices"], [0, 1])
        np.testing.assert_allclose(r["pesos"], [2 / 3, 1 / 3])
        self.assertAlmostEqual(r["valor"], 5 / 12)
        self.assertAlmostEqual(r["pesos"] @ np.array([1, 4]), 2)

    def test_extremos_exactos_y_un_solo_punto(self):
        for objetivo, indice in [(1, 0), (4, 1), (8, 2)]:
            r = interpolar_presupuesto([1, 4, 8], [.5, .25, 0], objetivo)
            np.testing.assert_array_equal(r["indices"], [indice, indice])
            np.testing.assert_array_equal(r["pesos"], [1, 0])
        self.assertEqual(interpolar_presupuesto([3], [.2], 3)["valor"], .2)

    def test_costos_repetidos_eligen_primera_politica(self):
        r = interpolar_presupuesto([1, 1, 4, 4], [.5, .9, .2, .8], 2)
        np.testing.assert_array_equal(r["indices"], [0, 2])
        self.assertAlmostEqual(r["valor"], .4)

    def test_no_extrapola_ni_acepta_curvas_invalidas(self):
        casos = [([1, 4], [.5, .2], 0), ([1, 4], [.5, .2], 5),
                 ([4, 1], [.2, .5], 2), ([], [], 2),
                 ([1, np.nan], [.5, .2], 2), ([1, 4], [.5], 2),
                 ([1, 4], [.5, .2], np.inf)]
        for c, v, b in casos:
            with self.subTest(c=c, b=b), self.assertRaises(ValueError):
                interpolar_presupuesto(c, v, b)


class PareoTests(unittest.TestCase):
    def test_admite_distintas_configuraciones(self):
        a = resultados_prueba()
        b = {k: v.copy() for k, v in a.items()}
        for campo in ("N", "acuerdo", "acierto", "familia", "parametro"):
            b[campo] = b[campo][:1]
        self.assertTrue(verificar_pareados(a, b))

    def test_comprueba_muestras_no_solo_semillas(self):
        a = resultados_prueba()
        b = {k: v.copy() for k, v in a.items()}
        b["secuencias"][0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "secuencias"):
            verificar_pareados(a, b)

    def test_rechaza_metadatos_preguntas_y_formas_distintas(self):
        a = resultados_prueba()
        for campo in ("indices", "idx_original", "modelo", "conjunto", "semilla_muestreo"):
            b = {k: v.copy() for k, v in a.items()}
            if b[campo].ndim:
                b[campo][0] += 1
            else:
                b[campo] = np.array("otro")
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                verificar_pareados(a, b)
        b = {**a, "N": np.zeros((4, 3, 2))}
        with self.assertRaises(ValueError):
            verificar_pareados(a, b)


class BootstrapTests(unittest.TestCase):
    def test_mismas_preguntas_preservan_diferencia_constante(self):
        base = np.array([0., 1., 4., 10.])
        valores = np.stack([base, base + 2])
        r = bootstrap_pareado(valores, lambda x: (x[1] - x[0]).mean(), 100, 7)
        self.assertEqual(r["estimacion"], 2)
        np.testing.assert_array_equal(r["intervalo_95"], [2, 2])
        np.testing.assert_array_equal(r["replicas"], np.full(100, 2.))

    def test_reproduce_remuestreo_y_respeta_pesos_fijos(self):
        valores = np.array([[0., .5, 1.], [.2, .8, .4], [.1, .3, .7]])
        pesos = np.array([.25, .75])

        def estadistico(x):
            return float(pesos @ x[:2].mean(axis=1) - x[2].mean())

        r = bootstrap_pareado(valores, estadistico, 60, 12)
        rng = np.random.default_rng(12)
        esperadas = [estadistico(valores[:, rng.integers(3, size=3)]) for _ in range(60)]
        np.testing.assert_array_equal(r["replicas"], esperadas)
        np.testing.assert_allclose(r["intervalo_95"], np.percentile(esperadas, [2.5, 97.5]))
        np.testing.assert_array_equal(
            r["replicas"], bootstrap_pareado(valores, estadistico, 60, 12)["replicas"]
        )

    def test_rechaza_estadisticos_y_entradas_invalidos(self):
        with self.assertRaises(ValueError):
            bootstrap_pareado([[1, 2]], lambda x: x.mean(axis=1))
        with self.assertRaises(ValueError):
            bootstrap_pareado([[1, 2]], lambda x: np.nan)
        with self.assertRaises(ValueError):
            bootstrap_pareado([[1, 2]], lambda x: x.mean(), n_replicas=0)
        with self.assertRaises(ValueError):
            bootstrap_pareado([[np.nan]], lambda x: x.mean())


class SeleccionFlujoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rl-analisis-")
        self.addCleanup(self.tmp.cleanup)
        self.fuente = Path(self.tmp.name) / "validacion.npz"
        self.salida = Path(self.tmp.name) / "seleccion.npz"
        np.savez_compressed(self.fuente, **resultados_prueba())

    def ejecutar(self, *opciones):
        argv = ["analisis.py", str(self.fuente), "--seleccion", str(self.salida), *opciones]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
            main()

    def test_guarda_pesos_identidades_y_falta_cobertura_sin_pickle(self):
        self.ejecutar()
        s = cargar_seleccion(self.salida)
        np.testing.assert_array_equal(s["familias"], ["sc", "margen"])
        np.testing.assert_array_equal(s["frontera_indices"], [0, 1, 2, 3])
        np.testing.assert_array_equal(s["cubierto"], [[True] * 3, [False] * 3])
        np.testing.assert_array_equal(s["indices_interpolacion"][0, 0], [0, 1])
        np.testing.assert_allclose(s["pesos_interpolacion"][0, 0], [2 / 3, 1 / 3])
        np.testing.assert_allclose(s["costos_interpolados"][0], [2, 4, 8])
        self.assertTrue(np.isnan(s["pesos_interpolacion"][1]).all())
        self.assertTrue((s["indices_interpolacion"][1] == -1).all())
        self.assertTrue(all(not v.dtype.hasobject for v in s.values()))
        self.assertEqual(len(s["sha256_resultados"].item()), 64)
        copia = Path(self.tmp.name) / "copia.npz"
        guardar_seleccion(s, copia)
        recuperada = cargar_seleccion(copia)
        for campo in s:
            np.testing.assert_equal(s[campo], recuperada[campo])

    def test_no_sobrescribe_seleccion_y_detecta_pesos_corruptos(self):
        self.ejecutar()
        s = cargar_seleccion(self.salida)
        with self.assertRaises(FileExistsError):
            guardar_seleccion(s, self.salida)
        s["pesos_interpolacion"][0, 0] = [1, 1]
        corrupto = Path(self.tmp.name) / "corrupto.npz"
        np.savez_compressed(corrupto, **s)
        with self.assertRaises(ValueError):
            cargar_seleccion(corrupto)

    def test_no_selecciona_en_prueba(self):
        r = resultados_prueba()
        r["conjunto"] = np.array("test")
        np.savez_compressed(self.fuente, **r)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.ejecutar()
        self.assertFalse(self.salida.exists())

    def test_grafica_recibe_seleccion_sin_tomar_decisiones(self):
        with patch("plots.graficar_curvas") as dibujar:
            self.ejecutar("--graficar")
        dibujar.assert_called_once()
        _, resumen, fronteras = dibujar.call_args.args
        np.testing.assert_array_equal(fronteras["sc"], [0, 1, 2])
        self.assertIn("errores_gsm8k", resumen)


if __name__ == "__main__":
    unittest.main()
