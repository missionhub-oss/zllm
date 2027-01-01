import unittest
from dataclasses import asdict
from itertools import pairwise
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from simulation.route import ROUTES, Route
from simulation.terrain import FLAT, Terrain, load_course, mixed_course
from simulation.track import FINISH_M, Track


class TerrainTest(unittest.TestCase):
    def test_route_reconstruction(self):
        def height(model, data, hit, x):
            return 1.0 - mj.mj_ray(
                model,
                data,
                np.array([x, 0.0, 1.0]),
                np.array([0.0, 0.0, -1.0]),
                None,
                True,
                -1,
                hit,
            )

        for family in ROUTES:
            for seed in (104, 146):
                with self.subTest(family=family, seed=seed):
                    route = Route(family, seed, circuit=True)
                    saved = load_course(asdict(route))
                    self.assertEqual(route.sections, saved.sections)
                    self.assertEqual(route.hurdle, saved.hurdle)
                    self.assertNotEqual(route.sections, Route(family, seed + 1).sections)
                    for a, b in pairwise(route.sections):
                        self.assertEqual(a.points[-1], b.points[0])
                    self.assertLess(min(zone.width for zone in route.sections), 1.75)
                    self.assertGreater(max(zone.width for zone in route.sections), 1.92)
                    root = ET.Element("mujoco")
                    route.add_ground(ET.SubElement(root, "worldbody"))
                    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                    data = mj.MjData(model)
                    mj.mj_forward(model, data)
                    hit = np.empty(1, dtype=np.int32)
                    self.assertAlmostEqual(
                        height(model, data, hit, route.hurdle.center), route.hurdle.height
                    )
                    self.assertEqual(model.geom(hit[0]).name, "floor_hurdle")
                    self.assertAlmostEqual(height(model, data, hit, route.finish), 0.0)
                    self.assertEqual(
                        route.index(model.geom(hit[0]).name), len(route.sections) - 1
                    )
                    for j in (5, 7):
                        section = route.sections[j]
                        for a, b in pairwise(section.points):
                            self.assertAlmostEqual(
                                height(model, data, hit, (a[0] + b[0]) / 2), (a[1] + b[1]) / 2
                            )
                            self.assertAlmostEqual(
                                model.geom(hit[0]).friction[0], section.friction
                            )

    def test_shuffled_sections_match_collision_geometry(self):
        layouts = set()
        for seed in (101, 102, 103, 104, 105, 106):
            course = Track.field(seed)
            self.assertEqual(load_course(asdict(course)), course)
            self.assertEqual(course, Track.field(seed))
            self.assertEqual(course.names, [name for _, name, _ in course.stations])
            self.assertEqual(len(course.names), 12)
            layouts.add(tuple(course.names))
            for (_, _, p), (_, _, q) in pairwise(course.sections):
                np.testing.assert_allclose(p[-1], q[0], atol=1e-12)
            root = ET.Element("mujoco")
            course.add_ground(ET.SubElement(root, "worldbody"))
            model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            for name, x, _, height in course.bars:
                bar = data.geom("floor_obstacles_" + name)
                hit = np.empty(1, np.int32)
                distance = mj.mj_ray(
                    model,
                    data,
                    np.array([x, 0.0, 0.4]),
                    np.array([0.0, 0.0, -1.0]),
                    None,
                    True,
                    -1,
                    hit,
                )
                self.assertEqual(hit[0], bar.id)
                self.assertAlmostEqual(0.4 - distance, height, places=8)
            for name, low, high in (
                ("soil_0", 8.4, 9.7),
                ("pebble_0", 6.95, 8.4),
            ):
                offset = course.offsets["mud" if name == "soil_0" else "gravel"]
                self.assertTrue(low + offset < data.body(name).xpos[0] < high + offset)
        self.assertEqual(len(layouts), 6)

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

    def test_track_profile(self):
        course = Track()
        root = ET.Element("mujoco")
        course.add_ground(ET.SubElement(root, "worldbody"))
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        xs, zs = np.asarray(course.points).T
        self.assertTrue(np.all(np.diff(xs) > 0))
        self.assertLess(xs[-2], FINISH_M)
        self.assertEqual(zs[-1], 0.0)
        self.assertAlmostEqual(max(np.diff(zs) / np.diff(xs)), np.tan(np.radians(8)))
        down = np.array([0.0, 0.0, -1.0])
        hit = np.empty(1, dtype=np.int32)
        for name, _, path in course.sections:
            if name in ("mud", "gravel"):
                continue
            for i, (a, b) in enumerate(pairwise(path)):
                for x in (a[0] + 1e-6, (a[0] + b[0]) / 2, b[0] - 1e-6):
                    pos = np.array([x, 0.0, 1.0])
                    distance = mj.mj_ray(model, data, pos, down, None, True, -1, hit)
                    surface = "obstacles_sill" if name == "obstacles" and 1 <= i <= 3 else name
                    self.assertEqual(hit[0], model.geom(f"floor_{surface}_{i}").id)
                    self.assertAlmostEqual(1.0 - distance, np.interp(x, xs, zs), places=9)

        self.assertGreater(model.geom("floor_wet_0").priority[0], 1)
        self.assertLess(
            model.geom("floor_wet_0").friction[0], model.geom("floor_rubber_0").friction[0]
        )
        self.assertEqual(model.joint("loose_0").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(model.joint("sink_0").type[0], mj.mjtJoint.mjJNT_SLIDE)
        height = data.body("pebble_0").xpos[2]
        mj.mj_step(model, data, nstep=300)
        self.assertLess(data.body("pebble_0").xpos[2], height)
        self.assertLess(data.joint("sink_0").qpos[0], 0.0)


if __name__ == "__main__":
    unittest.main()
