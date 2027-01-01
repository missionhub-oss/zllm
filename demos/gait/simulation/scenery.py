import math
import random
from itertools import pairwise
from xml.etree import ElementTree as ET

from simulation.surfaces import add_materials


def populate(root, route):
    add_materials(root)
    world = root.find("worldbody")
    rng = random.Random(route.variation + 71201)
    decor = {"contype": "0", "conaffinity": "0"}
    serial = 0

    def shape(kind, xyz, size, shade, group=0, **attributes):
        nonlocal serial
        serial += 1
        color = {"rgba": shade + " 1"} if " " in shade else {"material": "surface_" + shade}
        return ET.SubElement(
            world,
            "geom",
            name=f"decor_{serial}",
            type=kind,
            pos=" ".join(map(str, xyz)),
            size=" ".join(map(str, size)),
            group=str(group),
            **color,
            **decor,
            **attributes,
        )

    def room(a, b, width, style):
        base = width / 2
        trim = rng.choice((".10 .24 .27", ".16 .27 .36", ".14 .35 .34"))
        length = b - a
        shape("box", ((a + b) / 2, 0, 2.37), (length / 2, base + 0.1, 0.05), ".87 .87 .83", 1)
        shape("box", ((a + b) / 2, base - 0.012, 0.095), (length / 2, 0.018, 0.095), trim)
        shape(
            "box", ((a + b) / 2, base - 0.013, 0.24), (length / 2, 0.013, 0.013), ".81 .48 .18"
        )
        count = max(1, math.ceil(length / 2.8))
        for i in range(count):
            x = a + length * (i + 0.5) / count
            w = min(0.68, length / count * 0.38)
            shape("box", (x, base - 0.02, 0.97), (w, 0.024, 0.59), trim)
            if style == "atrium" or i % 2:
                shape("box", (x, base - 0.047, 0.97), (w - 0.04, 0.012, 0.55), ".41 .62 .71")
                shape("box", (x, base - 0.063, 0.97), (0.018, 0.012, 0.56), trim)
                shape("box", (x, base - 0.063, 1.12), (w - 0.01, 0.012, 0.016), trim)
                shape("box", (x, base - 0.064, 0.37), (w + 0.025, 0.055, 0.022), "wood")
            else:
                shape("box", (x, base - 0.049, 0.97), (w - 0.04, 0.008, 0.54), "wood")
                shape(
                    "box",
                    (x + w * 0.64, base - 0.075, 0.77),
                    (0.025, 0.024, 0.10),
                    ".75 .75 .70",
                )
            shape("box", (x, 0, 2.29), (w, 0.12, 0.018), ".98 .97 .90", 1)
        x = b - 0.055
        for side in (-1, 1):
            shape("box", (x, side * base, 1.15), (0.044, 0.065, 1.15), trim, int(side < 0))
        shape("box", (x, 0, 2.22), (0.065, base, 0.08), trim, 1)

    def tree(x, y, z, tall):
        shape("cylinder", (x, y, z + tall * 0.36), (0.07 * tall / 2, tall * 0.36), "wood")
        scale = rng.uniform(0.13, 0.225) * tall
        leaf = rng.choice((".13 .30 .23", ".10 .26 .20", ".21 .40 .28", ".32 .45 .23"))
        for j in range(3):
            r = scale * (1 - 0.18 * j)
            shape(
                "ellipsoid", (x, y, z + tall * (0.50 + 0.155 * j)), (r, r, 0.235 * tall), leaf
            )

    def outdoors(a, b, z, setting):
        mountain = setting in ("pass", "plateau", "forest")
        count = max(1, round((b - a) / 1.8))
        for i in range(count):
            x = a + (b - a) * (i + 0.5) / count
            if mountain:
                for j in range(3):
                    r = rng.uniform(0.25, 0.88)
                    shape(
                        "ellipsoid",
                        (x + rng.uniform(-0.5, 0.5), 1.4 + j * 0.68, z - 0.14),
                        (1.1 * r, r, r * rng.uniform(0.4, 1.4)),
                        rng.choice((".33 .36 .33", ".48 .47 .42", ".37 .39 .37", ".44 .44 .4")),
                        euler=f"{rng.uniform(-0.5, 0.5)} {rng.uniform(-0.45, 0.45)} {x % 2}",
                    )
                tree(x + 0.35, rng.uniform(2.2, 4.4), z - 0.2, rng.uniform(1.9, 3.6))
            elif setting == "park" and i % 3 == 1:
                shape("box", (x, 1.62, 0.30), (0.78, 0.21, 0.033), "wood")
                shape("box", (x, 1.79, 0.53), (0.78, 0.035, 0.11), "wood")
                for sign in (-1, 1):
                    shape(
                        "box", (x + 0.58 * sign, 1.64, 0.11), (0.036, 0.16, 0.17), ".16 .20 .23"
                    )
            else:
                tree(x, rng.uniform(1.8, 3.25), z - 0.27, rng.uniform(1.65, 2.7))
                shape("ellipsoid", (x + 0.2, 1.65, z - 0.11), (0.48, 0.3, 0.31), ".25 .41 .21")

    low = min(z for x, z in route.points) - 0.15
    surround = shape(
        "plane", (0, 0, low), (0, 0, 0.05), "slate" if route.family == "indoor" else "grass"
    )
    surround.set("name", "surround")
    for section in route.sections:
        for j, (p, q) in enumerate(pairwise(section.points)):
            g = world.find(f"geom[@name='floor_{section.name}_{j}']")
            g.set("material", "surface_" + section.material)
            for side in (-1, 1):
                x, z = p
                xb, zb = q
                dx, dz = xb - x, zb - z
                theta = -math.atan2(dz, dx)
                length = 0.5 * math.hypot(dx, dz)
                y = side * (section.width / 2 - 0.021)
                shape(
                    "box",
                    ((x + xb) / 2, y, (z + zb) / 2 - 0.006),
                    (length, 0.017, 0.007),
                    ".91 .87 .74",
                    quat=f"{math.cos(theta / 2)} 0 {math.sin(theta / 2)} 0",
                )
                if section.setting in ("bridge", "pass", "ramp"):
                    py = side * (section.width / 2 + 0.045)
                    for at in (0.20, 0.375):
                        shape(
                            "box",
                            ((x + xb) / 2, py, (z + zb) / 2 + at),
                            (length, 0.023, 0.024),
                            "wood",
                            int(side < 0),
                            quat=f"{math.cos(theta / 2)} 0 {math.sin(theta / 2)} 0",
                        )
                    for i in range(math.ceil(dx)):
                        shape(
                            "box",
                            (x + i, py, z + dz * i / dx + 0.16),
                            (0.029, 0.029, 0.245),
                            ".24 .27 .26",
                            int(side < 0),
                        )
        a, z = section.points[0]
        b = min(section.points[-1][0], 45.5)
        if section.setting in ("hall", "atrium", "ramp"):
            room(a, b, section.width, section.setting)
        else:
            outdoors(a, b, z, section.setting)
        if section.setting in ("hall", "atrium"):
            continue
        for i in range(math.ceil((b - a) / 1.3)):
            x = a + i * 1.3
            if section.setting not in ("bridge", "pass", "ramp"):
                shape(
                    "cylinder",
                    (x, section.width / 2 + 0.065, z + 0.086),
                    (0.032, 0.146),
                    ".82 .45 .18",
                )
    if route.family != "indoor":
        for i in range(18):
            x = rng.uniform(-6, 53)
            shape(
                "ellipsoid",
                (x, rng.uniform(9, 17), low - 0.8),
                (rng.uniform(3, 7), rng.uniform(2.3, 4.1), rng.uniform(2.1, 5.5)),
                rng.choice((".35 .45 .42", ".41 .49 .51", ".46 .52 .51")),
            )
    width = route.sections[-1].width
    for row in range(2):
        for cell in range(14):
            shade = ".96 .95 .91" if (cell + row) % 2 else ".12 .14 .15"
            shape(
                "box",
                (route.finish + (row - 0.5) * 0.08, (cell - 6.5) * width / 14, 0.001),
                (0.04, width / 28, 0.001),
                shade,
            )
