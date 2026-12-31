import unittest
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from terrain import FLAT, Terrain, mixed_course


class TerrainTest(unittest.TestCase):
    def test_contact_surface(self):
        courses = [
            FLAT,
            Terrain("uphill", 5),
            Terrain("downhill", 5),
            Terrain("hill", 8, 0.91),
            Terrain("valley", 8, 0.66),
            mixed_course(101),
        ]
        for course in courses:
            with self.subTest(course=course):
                root = ET.Element("mujoco")
                course.add_ground(ET.SubElement(root, "worldbody"))
                model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                data = mj.MjData(model)
                mj.mj_forward(model, data)
                self.assertEqual(model.ngeom, len(course.names))
                xs, zs = np.array(course.points).T
                hit = np.empty(1, dtype=np.int32)
                down = np.array([0.0, 0.0, -1.0])
                for i, name in enumerate(course.names):
                    # Check both sides of every seam as well as the middle of each ramp.
                    for x in (xs[i] + 1e-6, (xs[i] + xs[i + 1]) / 2, xs[i + 1] - 1e-6):
                        pos = np.array([x, 0.15, 1.0])
                        distance = mj.mj_ray(model, data, pos, down, None, True, -1, hit)
                        self.assertEqual(hit[0], model.geom(name).id)
                        self.assertAlmostEqual(1.0 - distance, np.interp(x, xs, zs), places=9)

    def test_invalid_course(self):
        for kind, angle, start in (("flat", 5, 0.8), ("hill", -5, 0.8), ("valley", 5, 0.0)):
            with self.assertRaises(ValueError):
                Terrain(kind, angle, start)


if __name__ == "__main__":
    unittest.main()
