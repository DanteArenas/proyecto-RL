"""Las figuras respetan el orden congelado, la integridad y las salidas previas."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from plots_prueba import cargar_entradas, curva_frontera, graficar, indices_frontera


class PlotsPruebaTests(unittest.TestCase):
    def test_mezclas_sobre_linea_dibujada_en_escala_log(self):
        costos = np.array([1., 4., 16.])
        desacuerdos = np.array([.3, .15, .1])
        indices = np.array([[0, 1], [1, 2], [2, 2]])
        pesos = np.array([[2/3, 1/3], [.6, .4], [1., 0.]])
        x, y = curva_frontera(costos, desacuerdos, [0, 1, 2], indices, pesos)
        self.assertGreaterEqual(len(x), 100)
        for idx, w in zip(indices, pesos):
            costo, desacuerdo = w @ costos[idx], w @ desacuerdos[idx]
            # Matplotlib une los vértices en coordenadas de pantalla log(x).
            dibujado = np.interp(np.log2(costo), np.log2(x), y)
            self.assertAlmostEqual(dibujado, desacuerdo, places=14)
        # La recta entre extremos en log(costo) daría .225, no .25.
        self.assertAlmostEqual(np.interp(1., [0., 2.], [.3, .15]), .225)

    def test_densificado_preserva_orden_y_acepta_pesos_invertidos(self):
        costos, desacuerdos = np.array([1., 4.]), np.array([.3, .1])
        x, y = curva_frontera(costos, desacuerdos, [1, 0], [[0, 1]], [[.7, .3]])
        self.assertEqual(x[0], 4.)
        self.assertEqual(x[-1], 1.)
        mezcla = .7 * np.array([1., .3]) + .3 * np.array([4., .1])
        self.assertTrue(np.any(np.isclose(x, mezcla[0]) & np.isclose(y, mezcla[1])))

    def test_mezcla_con_copias_duplicadas_en_frontera(self):
        costos = np.array([1., 1., 1., 4.])
        desacuerdos = np.array([.3, .3, .3, .1])
        x, y = curva_frontera(costos, desacuerdos, [0, 1, 2, 3], [[0, 3]], [[.7, .3]])
        dibujado = np.interp(np.log2(1.9), np.log2(x), y)
        self.assertAlmostEqual(dibujado, .24, places=14)

    def test_indices_conservan_orden_de_validacion(self):
        seleccion = {"familias": np.array(["sc", "dp"]),
                     "frontera_offsets": np.array([0, 2, 5]),
                     "frontera_indices": np.array([2, 0, 7, 5, 6])}
        np.testing.assert_array_equal(indices_frontera(seleccion, "dp"), [7, 5, 6])

    def test_fuente_modificada_detiene_antes_del_dibujo(self):
        fuentes = {"dp_seleccion": {"ruta": "seleccion.npz", "sha256": "original"}}
        informe = {"fuentes_json": np.array(json.dumps(fuentes)),
                   "conjunto": np.array("test"), "preflight_sha256": np.array("ok"),
                   "finalizacion_sha256": np.array("ok")}
        with (patch("plots_prueba.cargar_resultados", return_value=informe),
              patch("plots_prueba.huella", side_effect=["ok"] * 4 + ["modificado"])):
            with self.assertRaisesRegex(ValueError, "fuente congelada"):
                cargar_entradas("carpeta")

    def test_no_sobrescribe_ninguna_figura(self):
        with tempfile.TemporaryDirectory() as carpeta:
            previo = Path(carpeta) / "h2_curvas_test_v2.pdf"
            previo.write_bytes(b"conservar")
            with self.assertRaises(FileExistsError):
                graficar({}, {}, {}, {}, carpeta)
            self.assertEqual(previo.read_bytes(), b"conservar")
            self.assertEqual(len(list(Path(carpeta).iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
