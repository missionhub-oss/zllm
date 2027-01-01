import math
from dataclasses import dataclass
from itertools import pairwise
from xml.etree import ElementTree as ET

from simulation.route import ROUTES, Route
from simulation.track import Track, contact

KINDS = ("flat", "uphill", "downhill", "hill", "valley")


@dataclass(frozen=True)
class Terrain:
    kind: str = "flat"
    slope_deg: float = 0.0
    start_m: float = 0.80
    run_m: float = 1.50
    crest_m: float = 0.65

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("Unknown terrain")
        if not all(
            map(math.isfinite, (self.slope_deg, self.start_m, self.run_m, self.crest_m))
        ):
            raise ValueError("Terrain dimensions must be finite")
        if self.kind == "flat":
            if self.slope_deg != 0:
                raise ValueError("Select a ramp with --terrain when specifying a slope")
            return
        if not 0 < self.slope_deg <= 20 or not 0.35 <= self.start_m <= 1.25:
            raise ValueError(
                "Use a slope in (0, 20] degrees and a start between 0.35 and 1.25 m"
            )
        if not (self.run_m > 0 and self.crest_m > 0 and self.points[-2][0] <= 4.90):
            raise ValueError("Finish the last ramp by 4.90 m")

    @property
    def points(self):
        points = [(-2.0, 0.0)]
        z = 0.0
        if self.kind != "flat":
            x = self.start_m
            z = self.run_m * math.tan(math.radians(self.slope_deg))
            if self.kind in ("downhill", "valley"):
                z = -z
            x1 = x + self.run_m
            points.extend([(x, 0.0), (x1, z)])
            if self.kind in ("hill", "valley"):
                x2 = x1 + self.crest_m
                points.extend([(x2, z), (x2 + self.run_m, 0.0)])
                z = 0.0
        return [*points, (8.0, z)]

    @property
    def names(self):
        if self.kind == "flat":
            return ["floor"]
        return [f"floor_{i}" for i in range(len(self.points) - 1)]

    def index(self, geom_name):
        if geom_name in self.names:
            return self.names.index(geom_name)
        return None

    def add_ground(self, world, *, visual=False):
        if self.kind == "flat":
            return [ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05")]
        ground = []
        points = self.points
        names = self.names
        decoration = {"contype": "0", "conaffinity": "0"}
        for i, ((x, z), (x1, z1)) in enumerate(pairwise(points)):
            dx, dz = x1 - x, z1 - z
            length = math.hypot(dx, dz)
            angle = math.atan2(dz, dx)
            quat = f"{math.cos(angle / 2)} 0 {-math.sin(angle / 2)} 0"
            # Offset each box along its normal so adjoining top edges coincide.
            cx = (x + x1) / 2 + 0.075 * math.sin(angle)
            cz = (z + z1) / 2 - 0.075 * math.cos(angle)
            ground.append(
                ET.SubElement(
                    world,
                    "geom",
                    name=names[i],
                    type="box",
                    pos=f"{cx} 0 {cz}",
                    size=f"{length / 2} 0.60 0.075",
                    quat=quat,
                )
            )
            if not visual:
                continue
            # A narrow edge strip makes shallow grades visible from the side.
            color = "0.045 0.43 0.45 1" if dz else "0.19 0.29 0.36 1"
            for side in (-1, 1):
                cx = (x + x1) / 2 + 0.0345 * math.sin(angle)
                cz = (z + z1) / 2 - 0.0345 * math.cos(angle)
                ET.SubElement(
                    world,
                    "geom",
                    name=f"trim_{i}_{side}",
                    type="box",
                    pos=f"{cx} {side * 0.58} {cz}",
                    size=f"{length / 2} 0.021 0.035",
                    quat=quat,
                    rgba=color,
                    **decoration,
                )
        if visual:
            ET.SubElement(
                world,
                "geom",
                name="surround",
                type="plane",
                size="0 0 0.05",
                pos=f"0 0 {min(z for _, z in points) - 0.16}",
                rgba="0.63 0.71 0.76 1",
                **decoration,
            )
        return ground


FLAT = Terrain()


@dataclass(frozen=True)
class Hurdle:
    kind: str = "hurdle"
    center: float = 0.197
    height: float = 0.045
    depth: float = 0.024
    points = ((-2.0, 0.0), (4.0, 0.0))
    names = ("floor",)

    @classmethod
    def draw(cls, rng):
        return cls(
            center=float(rng.uniform(0.187, 0.213)),
            height=float(rng.uniform(0.032, 0.054)),
            depth=float(rng.uniform(0.018, 0.030)),
        )

    def __post_init__(self):
        if self.kind != "hurdle" or not (
            0.17 < self.center < 0.24 and 0 < self.height < 0.12 and 0 < self.depth < 0.08
        ):
            raise ValueError("Hurdle dimensions are outside the test fixture")

    def index(self, name):
        return 0 if name in ("floor", "floor_hurdle") else None

    def add_ground(self, world, *, visual=False):
        ground = FLAT.add_ground(world, visual=visual)
        self.add_beam(world, visual)
        return ground

    def add_beam(self, world, visual):
        ET.SubElement(
            world,
            "geom",
            name="floor_hurdle",
            type="box",
            pos=f"{self.center} 0 {self.height / 2}",
            size=f"{self.depth / 2} .45 {self.height / 2}",
            rgba=".9 .29 .05 1",
            **contact(0.8, 3),
        )
        if visual:
            for i in range(7):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"paint_beam_{i}",
                    type="box",
                    pos=f"{self.center} {(i - 3) * 0.13} {self.height / 2}",
                    size=f"{self.depth / 2 + 0.0002} .027 {self.height / 2 + 0.0002}",
                    rgba=".96 .85 .56 1",
                    contype="0",
                    conaffinity="0",
                )


def add_arguments(parser, *, batch=False, paired=False):
    kinds = (*KINDS, "track", "trail", "field", *ROUTES)
    if batch:
        kinds += ("mixed",)
    gaits = ("walk", "run", "auto", "jump", "step", "roll", "circuit")
    parser.add_argument("--gait", choices=(*gaits, "both") if paired else gaits)
    parser.add_argument("--tx-phase-us", choices=(0, 250), type=int)
    parser.add_argument("--terrain", choices=kinds, default="flat")
    parser.add_argument("--slope-deg", type=float)
    parser.add_argument("--start-m", type=float)
    parser.add_argument("--camera", choices=("off", "monitor", "assist"))
    parser.add_argument("--impair-camera", action="store_true")


def from_args(args):
    if args.gait is None:
        args.gait = "auto" if args.terrain in ROUTES else "walk"
    if args.gait == "step":
        if args.terrain != "flat" or args.slope_deg is not None or args.start_m is not None:
            raise ValueError("Choose a level floor for the hurdle")
        return Hurdle()
    if args.gait in ("auto", "circuit") and args.terrain == "flat":
        args.terrain = "journey"
    if args.gait in ("jump", "roll") and args.terrain != "flat":
        raise ValueError("Choose a level surface for this motion")
    if args.terrain in ROUTES:
        if (
            args.gait not in ("auto", "circuit")
            or args.slope_deg is not None
            or args.start_m is not None
        ):
            raise ValueError("Use automatic locomotion on a route with its generated grades")
        return Route(args.terrain, 0, circuit=args.gait == "circuit")
    if args.gait in ("auto", "circuit"):
        raise ValueError("Choose an indoor, outdoor, mountain or journey route")
    if args.terrain in ("trail", "field"):
        if args.slope_deg is not None or args.start_m is not None:
            raise ValueError("The trail selects slope and obstacle locations from its seed")
        return Track.field(0) if args.terrain == "field" else Track.varied(0)
    if args.terrain == "track":
        return Track(
            8.0 if args.slope_deg is None else args.slope_deg,
            start_m=11.60 if args.start_m is None else args.start_m,
        )
    if args.terrain == "mixed":
        if args.slope_deg is not None or args.start_m is not None:
            raise ValueError("Mixed terrain draws its own ramp angles and starting positions")
        return None
    if args.terrain == "flat" and args.start_m is not None:
        raise ValueError("Flat ground has no ramp start")
    default = 0.0 if args.terrain == "flat" else 5.0
    return Terrain(
        args.terrain,
        default if args.slope_deg is None else args.slope_deg,
        0.80 if args.start_m is None else args.start_m,
    )


def mixed_course(seed):
    import numpy as np

    rng = np.random.default_rng(np.random.SeedSequence([seed, 650]))
    kind = "hill" if rng.integers(2) else "valley"
    return Terrain(kind, rng.uniform(3.0, 5.0), rng.uniform(0.55, 1.10))


def load_course(data):
    if data["kind"] == "hurdle":
        return Hurdle(**data)
    if data["kind"] == "route":
        return Route(**data)
    if data["kind"] == "track":
        return Track(**{"start_m": 11.15, **data})
    return Terrain(**data)
