import unittest

import numpy as np

from build import WORK, motion
from communication.bridge import Native
from run import conditions, initialize
from simulation.observe import record
from simulation.robot import fetch
from simulation.sensors import Instruments
from simulation.terrain import FLAT, Hurdle


class SurveyTest(unittest.TestCase):
    def test_physical_beam_sweep(self):
        assets = fetch(WORK / "src/berkeley")
        plan = motion("step")
        for course, should_step in (
            (FLAT, False),
            (Hurdle(height=0.095), False),
            (Hurdle(height=0.032, center=0.213, depth=0.018), True),
        ):
            with self.subTest(course=course):
                seed = 104
                params = conditions(seed)
                model, data, axes = initialize(assets, params, plan, course)
                controller = Native(WORK, plan, "step")
                plant = Instruments(
                    params, model, data, axes, True, seed, plan, controller.compass
                )
                trace, _ = record(controller, plant, len(plan), course)
                height = getattr(course, "height", 0.0)
                measured = trace["navigation"][-1, 10]
                self.assertLess(abs(measured - height * 1000), 10)
                self.assertFalse(trace["nonfoot_contact"].any())
                self.assertFalse(trace["feature_contacts"].any())
                self.assertTrue(trace["contacts"][-1].all())
                self.assertEqual(len(trace["time"]), len(plan))
                if should_step:
                    self.assertGreater(trace["qpos"][-1, 0], 0.30)
                else:
                    self.assertLess(np.abs(trace["qpos"][:, 0]).max(), 0.02)


if __name__ == "__main__":
    unittest.main()
