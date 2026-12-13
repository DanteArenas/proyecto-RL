"""Las figuras respetan el orden congelado, la integridad y las salidas previas."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from plots_prueba import cargar_entradas, graficar, indices_frontera


class PlotsPruebaTests(unittest.TestCase):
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
            previo = Path(carpeta) / "h2_curvas_test.pdf"
            previo.write_bytes(b"conservar")
            with self.assertRaises(FileExistsError):
                graficar({}, {}, {}, {}, carpeta)
            self.assertEqual(previo.read_bytes(), b"conservar")
            self.assertEqual(len(list(Path(carpeta).iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
