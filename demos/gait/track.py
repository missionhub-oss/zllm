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


def slab(world, name, p0, p1, mu, half_width):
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
        size=f"{math.hypot(dx, dz) / 2} {half_width} {half}",
        quat=f"{math.cos(angle / 2)} 0 {-math.sin(angle / 2)} 0",
        **contact(mu),
    )


@dataclass(frozen=True)
class Track:
    slope_deg: float = 8.0
    friction_scale: float = 1.0
    kind: str = "track"
    start_m: float = 11.60
    variation: int | None = None
    bar_m: float = 10.02
    skew_m: float = 0.0
    bar_height_m: float = 0.010
    sill_m: float = 10.42
    sill_height_m: float = 0.015
    gate_m: float = 0.83
    wet_scale: float = 1.0
    dirt_scale: float = 1.0
    soil_stiffness: float = 31000
    illumination: float = 1.0
    order: list[str] | None = None
    half_width: float = HALF_WIDTH
    verge: str = "grass"
    stripe: str | None = "0.93 0.91 0.80 1"
    bar_color: str = "0.71 0.30 0.07 1"
    bump_material: str = "sill"
    magnetic_heading: float = 0.0

    @classmethod
    def varied(cls, seed):
        rng = random.Random(6500000 + seed)
        return cls(
            variation=seed,
            slope_deg=rng.uniform(5.5, 9.0),
            start_m=rng.uniform(11.40, 11.72),
            bar_m=rng.uniform(9.96, 10.16),
            skew_m=rng.uniform(-0.10, 0.10),
            bar_height_m=rng.uniform(0.006, 0.012),
            sill_m=rng.uniform(10.35, 10.50),
            sill_height_m=rng.uniform(0.011, 0.018),
            gate_m=rng.uniform(0.68, 0.84),
            wet_scale=rng.uniform(0.83, 1.17),
            dirt_scale=rng.uniform(0.70, 1.25),
            soil_stiffness=rng.uniform(26000, 36000),
            illumination=rng.uniform(0.76, 1.14),
        )

    @classmethod
    def field(cls, seed):
        from dataclasses import replace

        rng = random.Random(8100000 + seed)
        groups = [[name] for _, name, _ in SECTIONS[1:8]]
        groups.append(["ascent", "summit", "descent"])
        rng.shuffle(groups)
        order = ["start", *(name for group in groups for name in group), "finish"]
        width = rng.uniform(0.77, 1.05)
        return replace(
            cls.varied(seed),
            order=order,
            half_width=width,
            gate_m=width - rng.uniform(0.08, 0.16),
            verge=rng.choice(["sand", "slate", "grass", "clay"]),
            stripe=rng.choice([None, "0.22 0.24 0.25 1", "0.88 0.87 0.83 1"]),
            bar_color=rng.choice(
                [
                    "0.76 0.74 0.71 1",
                    "0.12 0.10 0.08 1",
                    "0.65 0.44 0.23 1",
                    "0.14 0.48 0.61 1",
                ]
            ),
            bump_material=rng.choice(["rubber", "sill", "concrete", "asphalt"]),
            magnetic_heading=rng.uniform(-math.pi, math.pi),
        )

    def __post_init__(self):
        if self.kind != "track" or not 0 < self.slope_deg <= 20:
            raise ValueError("Use a positive peak slope of at most 20 degrees")
        if not 0.5 <= self.friction_scale <= 1.5:
            raise ValueError("Invalid friction scale")
        if not 11.00 <= self.start_m <= 11.80:
            raise ValueError("The ascent must start between 11.00 and 11.80 m on the track")
        if self.order is not None:
            hill = self.order.index("ascent")
            if (
                self.variation is None
                or sorted(self.order) != sorted(s[1] for s in SECTIONS)
                or self.order[hill : hill + 3] != ["ascent", "summit", "descent"]
                or self.order[0] != "start"
                or self.order[-1] != "finish"
            ):
                raise ValueError("Invalid field layout")

    @property
    def names(self):
        return self.order or [name for _, name, _ in SECTIONS]

    @property
    def template(self):
        shift = self.start_m - 11.15
        return [
            (
                x + (shift if x >= 11.15 else 0),
                name,
                mu * self.wet_scale if name == "wet" else mu,
            )
            for x, name, mu in SECTIONS
        ]

    @property
    def offsets(self):
        offsets = dict.fromkeys(self.names, 0.0)
        if self.order is not None:
            lengths = {name: end - x for (x, name, _), (end, _, _) in pairwise(self.template)}
            origins = {name: x for x, name, _ in self.template}
            position = 1.35
            for name in self.order[1:-1]:
                offsets[name] = position - origins[name]
                position += lengths[name]
        return offsets

    @property
    def stations(self):
        delta = self.offsets
        return sorted((x + delta[name], name, mu) for x, name, mu in self.template)

    @property
    def bars(self):
        shift = self.offsets["obstacles"]
        bars = [("log", self.bar_m + shift, self.skew_m, self.bar_height_m)]
        if self.variation is not None:
            bars.append(
                (
                    "log_second",
                    self.start_m - 0.20 + shift,
                    -self.skew_m,
                    0.75 * self.bar_height_m,
                )
            )
        return bars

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
        dirt = [(x, self.dirt_scale * z) for x, z in dirt]
        obstacles = [
            (9.70, 0.0),
            (self.sill_m, 0.0),
            (self.sill_m + 0.19, self.sill_height_m),
            (self.sill_m + 0.29, self.sill_height_m),
            (self.sill_m + 0.48, 0.0),
            (self.start_m, 0.0),
        ]
        ends = [x for x, _, _ in self.template[1:]] + [22.0]
        profiles = {
            "dirt": dirt,
            "obstacles": obstacles,
            "ascent": up,
            "summit": [up[-1], down[0]],
            "descent": down,
        }
        delta = self.offsets
        paths = {}
        for (x, name, mu), end in zip(self.template, ends):
            shape = profiles.get(name, [(x, 0.0), (end, 0.0)])
            paths[name] = [(a + delta[name], z) for a, z in shape]
        return [(name, mu * self.friction_scale, paths[name]) for _, name, mu in self.stations]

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
                surface = slab(world, f"floor_{label}_{i}", a, b, mu, self.half_width)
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
            x = 8.40 + self.offsets["mud"] + (i + 0.5) * length
            body = ET.SubElement(world, "body", name=f"soil_{i}", pos=f"{x} 0 -0.030")
            ET.SubElement(
                body,
                "joint",
                name=f"sink_{i}",
                type="slide",
                axis="0 0 1",
                stiffness=str(self.soil_stiffness),
                damping="210",
                range="-0.018 0.0",
            )
            ET.SubElement(
                body,
                "geom",
                name=f"floor_mud_{i}",
                type="box",
                size=f"{length / 2 - 0.00025} {self.half_width} 0.030",
                mass="0.9",
                contype="2",
                conaffinity="1",
                **contact(mu, time=0.009),
            )

    def add_gravel(self, world):
        rng = random.Random(650 if self.variation is None else 650 + self.variation)
        shift = self.offsets["gravel"]
        margin = min(0.85, self.half_width - 0.055)
        for i in range(58):
            x = rng.uniform(6.98, 8.36) + shift
            y = rng.uniform(-margin, margin)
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
            x = 7.05 + 0.17 * i + shift
            h = 0.0036 + 0.0006 * (i % 3)
            if self.variation is not None:
                x += rng.uniform(-0.055, 0.055)
                y += rng.uniform(-0.08, 0.08)
                h *= rng.uniform(0.80, 1.2)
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
        half = self.half_width - 0.07
        for label, x, skew, height in self.bars:
            ET.SubElement(
                world,
                "geom",
                name="floor_obstacles_" + label,
                type="capsule",
                fromto=f"{x - skew} {-half} -0.005 {x + skew} {half} -0.005",
                size=str(height + 0.005),
                solimp="0.65 0.96 0.006 0.5 2",
                **contact(0.82 * self.friction_scale, 3, 0.010, 1.2),
            )
        for i, x in enumerate((9.87, 11.02)):
            x += self.offsets["obstacles"]
            for side in (-1, 1):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"floor_obstacles_bollard_{i}_{side}",
                    type="cylinder",
                    size="0.035 0.155",
                    pos=f"{x} {self.gate_m * side} 0.155",
                    **contact(0.75, 3),
                )

    def index(self, geom_name):
        if not geom_name.startswith("floor_"):
            return None
        return self.names.index(geom_name.split("_", 2)[1])
