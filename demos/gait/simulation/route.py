import math
import random
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from xml.etree import ElementTree as ET

from simulation.track import contact, slab

ROUTES = ("indoor", "outdoor", "mountain", "journey")


@dataclass(frozen=True)
class Section:
    name: str
    setting: str
    material: str
    width: float
    friction: float
    points: tuple


@dataclass(frozen=True)
class Route:
    family: str
    variation: int
    friction_scale: float = 1.0
    kind: str = "route"
    finish: float = 32.0
    circuit: bool = False

    def __post_init__(self):
        if self.family not in ROUTES or self.kind != "route":
            raise ValueError("Unknown route family")
        if not 0.5 <= self.friction_scale <= 1.5 or self.finish != 32.0:
            raise ValueError("Invalid route scale or distance")

    @property
    def illumination(self):
        return random.Random(31007 + self.variation).uniform(0.83, 1.08)

    @property
    def magnetic_heading(self):
        return random.Random(49109 + self.variation).uniform(-math.pi, math.pi)

    @cached_property
    def sections(self):
        rng = random.Random(871120 + self.variation)
        rooms = {
            "indoor": ("hall", "atrium", "ramp", "atrium", "hall"),
            "outdoor": ("garden", "park", "bridge", "park", "garden"),
            "mountain": ("forest", "plateau", "pass", "plateau", "forest"),
            "journey": ("hall", "park", "pass", "plateau", "hall"),
        }[self.family]
        if self.family == "journey" and rng.getrandbits(1):
            rooms = ("forest", "plateau", "pass", "park", "hall")
        first = rng.uniform(4.7, 6.1)
        hill = rng.uniform(11.3, 12.7)
        top = hill + rng.uniform(2.2, 2.9)
        down = top + rng.uniform(1.3, 2.1)
        valley = down + (top - hill)
        last = rng.uniform(25.7, 27.4)
        peak = {"ramp": (2.3, 4.3), "bridge": (3.5, 5.7), "pass": (4.8, 8.4)}
        grade = math.tan(math.radians(rng.uniform(*peak[rooms[2]])))
        if rooms[2] == "pass" and rng.getrandbits(1):
            grade = -grade
        up = [(hill, 0.0)]
        for width, scale in ((0.16, 0.27), (0.19, 0.68), (0.30, 1), (0.19, 0.68), (0.16, 0.27)):
            x, z = up[-1]
            length = (top - hill) * width
            up.append((x + length, z + length * scale * grade))
        up[-1] = (top, up[-1][1])
        height = up[-1][1]
        descent = [(down + top - x, z) for x, z in reversed(up)]
        descent[0] = (down, height)
        descent[-1] = (valley, 0.0)
        widths = [
            rng.uniform(1.30, 1.48),
            rng.uniform(2.06, 2.34),
            rng.uniform(1.38, 1.56),
            rng.uniform(2.03, 2.32),
            rng.uniform(1.32, 1.52),
        ]
        surfaces = {
            "hall": ("wood", 0.68),
            "atrium": ("concrete", 0.82),
            "ramp": ("rubber", 0.94),
            "bridge": ("wood", 0.81),
            "park": ("asphalt", 0.86),
            "garden": ("concrete", 0.74),
            "forest": ("dirt", 0.79),
            "plateau": ("asphalt", 0.89),
            "pass": ("dirt", 0.96),
        }

        def section(name, zone, points, material=None):
            style = rooms[zone]
            key, mu = material or surfaces[style]
            return Section(
                name,
                style,
                key,
                widths[zone],
                mu * self.friction_scale * rng.uniform(0.93, 1.07),
                tuple(points),
            )

        split = rng.uniform(2.0, 2.8)
        wet = first + rng.uniform(2.05, 3.05)
        wet_end = wet + rng.uniform(1.2, 1.65)
        damp = rng.choice([("wet", 0.43), ("slate", 0.58), ("rubber", 1.04)])
        exit_x = self.finish - 1.55
        path = [(last, 0.0)]
        if rooms[4] != "hall":
            for i in range(1, 7):
                path.append((last + (exit_x - last) * i / 7, rng.uniform(-0.004, 0.005)))
        path.append((exit_x, 0.0))
        return (
            section("start", 0, [(-2.0, 0.0), (split, 0.0)]),
            section("entry", 0, [(split, 0.0), (first, 0.0)]),
            section("plaza", 1, [(first, 0.0), (wet, 0.0)]),
            section("patch", 1, [(wet, 0.0), (wet_end, 0.0)], damp),
            section("approach", 1, [(wet_end, 0.0), (hill, 0.0)]),
            section("slopeA", 2, up),
            section("ridge", 2, [(top, height), (down, height)]),
            section("slopeB", 2, descent),
            section("open", 3, [(valley, 0.0), (last, 0.0)]),
            section("return", 4, path),
            section("finish", 4, [(exit_x, 0.0), (51.0, 0.0)]),
        )

    @cached_property
    def points(self):
        return [self.sections[0].points[0]] + [p for s in self.sections for p in s.points[1:]]

    @cached_property
    def names(self):
        return [s.name for s in self.sections]

    @property
    def stations(self):
        return [(s.points[0][0], s.name, s.friction) for s in self.sections]

    def index(self, name):
        if name == "floor_hurdle":
            return 0
        if not name.startswith("floor_"):
            return None
        return self.names.index(name.split("_", 2)[1])

    @cached_property
    def threshold(self):
        rng = random.Random(5813 + self.variation)
        return self.sections[-2].points[0][0] + rng.uniform(1.18, 1.72), rng.uniform(
            0.005, 0.010
        )

    @cached_property
    def hurdle(self):
        from simulation.terrain import Hurdle

        return Hurdle.draw(random.Random(self.variation + 34672))

    def add_ground(self, world, *, visual=False):
        ground = []
        if self.circuit:
            self.hurdle.add_beam(world, visual)
        for section in self.sections:
            for i, (p, q) in enumerate(pairwise(section.points)):
                g = slab(
                    world,
                    f"floor_{section.name}_{i}",
                    p,
                    q,
                    section.friction,
                    section.width / 2,
                )
                if section.material == "dirt":
                    g.set("solref", "0.009 1.15")
                ground.append(g)
            if section.setting in ("hall", "atrium"):
                a, b = section.points[0][0], section.points[-1][0]
                for side in (-1, 1):
                    ET.SubElement(
                        world,
                        "geom",
                        name=f"floor_{section.name}_bollard_wall{side}",
                        type="box",
                        pos=f"{(a + b) / 2} {side * (section.width / 2 + 0.055)} 1.20",
                        size=f"{(b - a) / 2} .055 1.20",
                        group="1" if side < 0 else "0",
                        rgba=".77 .81 .82 1",
                        **contact(0.7),
                    )
        x, h = self.threshold
        ET.SubElement(
            world,
            "geom",
            type="capsule",
            name="floor_return_log",
            fromto=f"{x} -.60 -.005 {x} .60 -.005",
            size=str(0.005 + h),
            rgba=".34 .20 .11 1",
            **contact(0.8, 3, 0.010, 1.2),
        )
        if self.family in ("journey", "mountain"):
            section = self.sections[6]
            rng = random.Random(self.variation + 18191)
            for i in range(14):
                x = rng.uniform(section.points[0][0] + 0.05, section.points[-1][0] - 0.05)
                y = rng.uniform(-0.60, 0.60)
                z = rng.uniform(0.002, 0.006) if abs(y) < 0.33 else rng.uniform(0.010, 0.040)
                ET.SubElement(
                    world,
                    "geom",
                    type="ellipsoid",
                    name=f"floor_ridge_stone_{i}",
                    pos=f"{x} {y} {section.points[0][1] - 0.0005}",
                    size=f".038 .024 {z}",
                    rgba=".42 .39 .34 1",
                    solimp=".32 .96 .006 .5 2",
                    **contact(0.78, 3, 0.012),
                )
        return ground

    def dress(self, root):
        from simulation.scenery import populate

        populate(root, self)
