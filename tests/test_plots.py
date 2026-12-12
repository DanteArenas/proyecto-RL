"""Comprueba que el dibujo respete la selección y no vuelva a analizar."""

from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analisis
import plots


def resultados_pequenos():
    acuerdo = np.array([[[True, False]], [[True, True]], [[True, False]], [[True, True]]])
    return {
        "N": np.array([[[1, 1]], [[4, 4]], [[2, 2]], [[6, 6]]]),
        "acuerdo": acuerdo, "acierto": ~acuerdo,
        "familia": np.array(["sc", "sc", "asc", "asc"]),
        "parametro": np.array([1, 4, .75, .95]),
        "indices": np.array([5]), "idx_original": np.array([6]),
        "secuencias": np.zeros((1, 2, 16), dtype=np.int32),
        "conjunto": np.array("val"), "modelo": np.array("modelo"),
        "dataset": np.array("gsm"), "semillas": np.array([1]),
        "semilla_division": np.array(0), "semilla_muestreo": np.array(1),
        "nmax": np.array(16), "n_secuencias": np.array(2),
        "muestras_banco": np.array(64), "con_reemplazo": np.array(True),
    }


class PlotsTests(unittest.TestCase):
    def test_exporta_dos_metricas_con_las_mismas_politicas(self):
        r = resultados_pequenos()
        resumen = analisis.resumir_resultados(r)
        fronteras = {"sc": np.array([0, 1]), "asc": np.array([2, 3])}
        ejes = []
        subplots_original = plt.subplots

        def capturar(*args, **kwargs):
            fig, ax = subplots_original(*args, **kwargs)
            ejes.append(ax)
            return fig, ax

        with tempfile.TemporaryDirectory() as tmp, patch("matplotlib.pyplot.subplots", side_effect=capturar):
            archivos = plots.graficar_curvas(r, resumen, fronteras, carpeta=tmp)
            self.assertEqual(set(archivos), {"desacuerdos", "errores_gsm8k"})
            for formatos in archivos.values():
                self.assertEqual(set(formatos), {"png", "pdf"})
                self.assertTrue(formatos["png"].read_bytes().startswith(b"\x89PNG"))
                self.assertTrue(formatos["pdf"].read_bytes().startswith(b"%PDF"))
        for ax, campo in zip(ejes, ("desacuerdos", "errores_gsm8k")):
            # Una línea por familia y todos sus puntos visibles. En la segunda
            # métrica el error aumenta: no se debe elegir otra frontera por eso.
            self.assertEqual(len(ax.lines), 2)
            self.assertEqual(sum(len(c.get_offsets()) for c in ax.collections), 4)
            for linea, puntos in zip(ax.lines, fronteras.values()):
                np.testing.assert_array_equal(linea.get_xdata(), resumen["costos"][puntos])
                np.testing.assert_array_equal(linea.get_ydata(), resumen[campo][puntos])
        self.assertEqual(plt.get_fignums(), [])

    def test_rechaza_fronteras_ajenas_antes_de_dibujar(self):
        r = resultados_pequenos()
        resumen = analisis.resumir_resultados(r)
        with self.assertRaisesRegex(ValueError, "otra familia"):
            plots.graficar_curvas(r, resumen, {"sc": [0, 2], "asc": [3]})

    def test_cli_reutiliza_seleccion_y_rechaza_resultados_modificados(self):
        with tempfile.TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            fuente = carpeta / "resultados.npz"
            seleccion = carpeta / "resultados_seleccion.npz"
            r = resultados_pequenos()
            np.savez_compressed(fuente, **r)
            with patch("sys.argv", ["analisis.py", str(fuente)]), redirect_stdout(io.StringIO()):
                analisis.main()
            huella = hashlib.sha256(seleccion.read_bytes()).hexdigest()
            argv = ["plots.py", str(fuente), "--carpeta-figuras", str(carpeta / "figuras")]
            with (patch("sys.argv", argv), redirect_stdout(io.StringIO()),
                  patch("analisis.frontera_pareto", side_effect=AssertionError("No recalcular")),
                  patch("analisis.interpolar_presupuesto", side_effect=AssertionError("No recalcular"))):
                plots.main()
            self.assertEqual(len(list((carpeta / "figuras").iterdir())), 4)
            self.assertEqual(hashlib.sha256(seleccion.read_bytes()).hexdigest(), huella)

            r["N"][0, 0, 0] = 2
            np.savez_compressed(fuente, **r)
            with patch("sys.argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                plots.main()


if __name__ == "__main__":
    unittest.main()
