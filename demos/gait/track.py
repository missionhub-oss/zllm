import math
import random
from dataclasses import dataclass
from itertools import pairwise
from xml.etree import ElementTree as ET

# Longitudinal stations, material and nominal sliding friction in course order.
SECTIONS = (
    (-2.0, "start", 0.88),
    (1.35, "wood", 0.46),
    (2.70, "rubber", 1.16),
    (4.05, "wet", 0.24),
    (5.45, "dirt", 0.73),
    (6.95, "gravel", 0.72),
    (8.40, "mud", 0.47),
    (9.70, "obstacles", 0.91),
    (11.15, "ascent", 0.96),
    (12.75, "summit", 0.94),
    (13.55, "descent", 0.96),
    (15.15, "finish", 0.88),
)
FINISH_M = 16.0
HALF_WIDTH = 0.92


def contact(mu, priority=2, time=0.005, damping=1):
    return {
        "priority": str(priority),
        "friction": f"{mu} 0.003 0.0001",
        "solref": f"{time} {damping}",
    }


def slab(world, name, p0, p1, mu):
    x, z = p0
    dx, dz = p1[0] - x, p1[1] - z
    if dx <= 0:
        raise ValueError(f"Nonmonotonic track segment {name}")
    angle = math.atan2(dz, dx)
    half = 0.075
    cx = x + dx / 2 + half * math.sin(angle)
    cz = z + dz / 2 - half * math.cos(angle)
    return ET.SubElement(
        world,
        "geom",
        type="box",
        name=name,
        pos=f"{cx} 0 {cz}",
        size=f"{math.hypot(dx, dz) / 2} {HALF_WIDTH} {half}",
        quat=f"{math.cos(angle / 2)} 0 {-math.sin(angle / 2)} 0",
        **contact(mu),
    )


@dataclass(frozen=True)
class Track:
    slope_deg: float = 8.0
    friction_scale: float = 1.0
    kind: str = "track"
    start_m: float = 11.60

    def __post_init__(self):
        if self.kind != "track" or not 0 < self.slope_deg <= 20:
            raise ValueError("Use a positive peak slope of at most 20 degrees")
        if not 0.5 <= self.friction_scale <= 1.5:
            raise ValueError("Invalid friction scale")
        if not 11.00 <= self.start_m <= 11.80:
            raise ValueError("The ascent must start between 11.00 and 11.80 m on the track")

    @property
    def names(self):
        return [name for _, name, _ in SECTIONS]

    @property
    def stations(self):
        shift = self.start_m - 11.15
        return [(x + (shift if x >= 11.15 else 0), name, mu) for x, name, mu in SECTIONS]

    @property
    def sections(self):
        rise = math.tan(math.radians(self.slope_deg))
        up = [(11.15, 0.0)]
        for length, fraction in (
            (0.25, 0.35),
            (0.30, 0.72),
            (0.50, 1.0),
            (0.30, 0.72),
            (0.25, 0.35),
        ):
            x, z = up[-1]
            up.append((x + length, z + length * rise * fraction))
        up[-1] = (12.75, up[-1][1])
        down = [(12.75 + 13.55 - x, z) for x, z in reversed(up)]
        down[0] = (13.55, up[-1][1])
        down[-1] = (15.15, 0.0)
        shift = self.start_m - 11.15
        up = [(x + shift, z) for x, z in up]
        down = [(x + shift, z) for x, z in down]
        dirt = [
            (5.45, 0.0),
            (5.68, 0.0033),
            (5.97, -0.00275),
            (6.24, 0.0055),
            (6.42, 0.0055),
            (6.72, -0.0022),
            (6.95, 0.0),
        ]
        obstacles = [
            (9.70, 0.0),
            (10.42, 0.0),
            (10.61, 0.015),
            (10.71, 0.015),
            (10.90, 0.0),
            (self.start_m, 0.0),
        ]
        ends = [x for x, _, _ in self.stations[1:]] + [22.0]
        profiles = {
            "dirt": dirt,
            "obstacles": obstacles,
            "ascent": up,
            "summit": [up[-1], down[0]],
            "descent": down,
        }
        return [
            (name, mu * self.friction_scale, profiles.get(name, [(x, 0.0), (end, 0.0)]))
            for (x, name, mu), end in zip(self.stations, ends)
        ]

    @property
    def points(self):
        return [(-2.0, 0.0)] + [p for _, _, path in self.sections for p in path[1:]]

    def add_ground(self, world, *, visual=False):
        ground = []
        for name, mu, path in self.sections:
            if name == "mud":
                self.add_soil(world, mu)
                continue
            for i, (a, b) in enumerate(pairwise(path)):
                label = "obstacles_sill" if name == "obstacles" and 1 <= i <= 3 else name
                surface = slab(world, f"floor_{label}_{i}", a, b, mu)
                if name == "dirt":
                    surface.set("solref", "0.012 1.3")
                    surface.set("solimp", "0.78 0.95 0.008 0.5 2")
                if label == "obstacles_sill":
                    surface.set("friction", f"{0.98 * self.friction_scale} 0.003 0.0001")
                    surface.set("solref", "0.012 1.25")
                    surface.set("solimp", "0.70 0.95 0.012 0.5 2")
                ground.append(surface)
        self.add_gravel(world)
        self.add_obstacles(world)
        return ground

    def add_soil(self, world, mu):
        # Independent bearing pads model local vertical compliance and dissipation.
        n = 8
        length = 1.30 / n
        for i in range(n):
            x = 8.40 + (i + 0.5) * length
            body = ET.SubElement(world, "body", name=f"soil_{i}", pos=f"{x} 0 -0.030")
            ET.SubElement(
                body,
                "joint",
                name=f"sink_{i}",
                type="slide",
                axis="0 0 1",
                stiffness="31000",
                damping="210",
                range="-0.018 0.0",
            )
            ET.SubElement(
                body,
                "geom",
                name=f"floor_mud_{i}",
                type="box",
                size=f"{length / 2 - 0.00025} {HALF_WIDTH} 0.030",
                mass="0.9",
                contype="2",
                conaffinity="1",
                **contact(mu, time=0.009),
            )

    def add_gravel(self, world):
        rng = random.Random(650)
        for i in range(58):
            x = rng.uniform(6.98, 8.36)
            y = rng.uniform(-0.85, 0.85)
            width = rng.uniform(0.018, 0.05)
            h = rng.uniform(0.0026, 0.0065) if abs(y) < 0.38 else rng.uniform(0.010, 0.035)
            ET.SubElement(
                world,
                "geom",
                name=f"floor_gravel_stone_{i}",
                type="ellipsoid",
                size=f"{width} {width * 0.74} {h}",
                pos=f"{x} {y} -0.00065",
                solimp="0.32 0.96 0.006 0.5 2",
                **contact(0.77 * self.friction_scale, 3, 0.012),
            )
        for i, y in enumerate((0.046, -0.06, 0.11, -0.16, 0.006, 0.07, -0.037, 0.16)):
            x = 7.05 + 0.17 * i
            h = 0.0036 + 0.0006 * (i % 3)
            body = ET.SubElement(world, "body", name=f"pebble_{i}", pos=f"{x} {y} {h + 0.0012}")
            ET.SubElement(body, "freejoint", name=f"loose_{i}")
            ET.SubElement(
                body,
                "geom",
                name=f"floor_gravel_free_{i}",
                type="ellipsoid",
                size=f"0.017 0.012 {h}",
                density="2600",
                condim="4",
                **contact(0.60 * self.friction_scale, 4, 0.008),
            )

    def add_obstacles(self, world):
        ET.SubElement(
            world,
            "geom",
            name="floor_obstacles_log",
            type="capsule",
            fromto="10.02 -0.85 -0.005 10.02 0.85 -0.005",
            size="0.015",
            solimp="0.65 0.96 0.006 0.5 2",
            **contact(0.82 * self.friction_scale, 3, 0.010, 1.2),
        )
        for i, x in enumerate((9.87, 11.02)):
            for side in (-1, 1):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"floor_obstacles_bollard_{i}_{side}",
                    type="cylinder",
                    size="0.035 0.155",
                    pos=f"{x} {0.83 * side} 0.155",
                    **contact(0.75, 3),
                )

    def index(self, geom_name):
        if not geom_name.startswith("floor_"):
            return None
        return self.names.index(geom_name.split("_", 2)[1])
