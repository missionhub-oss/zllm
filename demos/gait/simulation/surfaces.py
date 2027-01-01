from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import gaussian_filter

from simulation.track import FINISH_M

# Albedo, surface gloss and highlight width for the outdoor track.
PALETTE = {
    "concrete": ((161, 172, 179), 0.07, 0.15),
    "wood": ((174, 119, 70), 0.27, 0.38),
    "rubber": ((119, 58, 45), 0.02, 0.10),
    "wet": ((65, 99, 115), 0.80, 0.74),
    "dirt": ((164, 127, 80), 0.02, 0.10),
    "gravel": ((135, 125, 110), 0.05, 0.12),
    "mud": ((92, 66, 46), 0.40, 0.30),
    "asphalt": ((77, 86, 93), 0.03, 0.10),
    "grass": ((89, 120, 84), 0.02, 0.10),
    "sill": ((220, 161, 45), 0.15, 0.20),
    "sand": ((194, 170, 122), 0.03, 0.16),
    "slate": ((53, 64, 75), 0.08, 0.15),
    "clay": ((138, 79, 54), 0.02, 0.14),
}
ROAD = {
    "start": "concrete",
    "finish": "concrete",
    "ascent": "asphalt",
    "summit": "asphalt",
    "descent": "asphalt",
    "obstacles": "asphalt",
}


def add_materials(root):
    assets = root.find("asset")
    for key, (rgb, gloss, shine) in PALETTE.items():
        name = f"surface_{key}"
        ET.SubElement(
            assets,
            "texture",
            name=name,
            type="2d",
            builtin="flat",
            rgb1=" ".join(f"{v / 255:.6f}" for v in rgb),
            width="384",
            height="384",
        )
        ET.SubElement(
            assets,
            "material",
            name=name,
            texture=name,
            texuniform="true",
            texrepeat="1 1",
            specular=str(gloss),
            shininess=str(shine),
            reflectance="0.15" if key == "wet" else "0",
        )


def dress_track(root, terrain):
    add_materials(root)
    world = root.find("worldbody")
    for g in list(world.iter("geom")):
        name = g.get("name", "")
        if not name.startswith("floor_"):
            continue
        stage = name.split("_")[1]
        key = ROAD.get(stage, stage)
        if "stone_" in name or "free_" in name:
            shade = int(name.split("_")[-1]) % 4
            g.set(
                "rgba",
                (
                    "0.26 0.25 0.23 1",
                    "0.52 0.46 0.37 1",
                    "0.38 0.36 0.34 1",
                    "0.63 0.57 0.49 1",
                )[shade],
            )
        elif name.startswith("floor_obstacles_log"):
            g.set("rgba", terrain.bar_color)
        elif "bollard" in name:
            g.set("rgba", "0.93 0.28 0.04 1")
        else:
            if "_sill_" in name:
                key = terrain.bump_material
            g.set("material", "surface_" + key)
    decor = {"contype": "0", "conaffinity": "0"}
    ET.SubElement(
        world,
        "geom",
        name="surround",
        type="plane",
        size="0 0 0.05",
        pos="0 0 -0.085",
        material="surface_" + terrain.verge,
        **decor,
    )
    for g in list(world.findall("geom")):
        name = g.get("name", "")
        if not terrain.stripe or not name.startswith("floor_") or g.get("type") != "box":
            continue
        center = np.fromstring(g.get("pos"), sep=" ")
        length, _, half = np.fromstring(g.get("size"), sep=" ")
        quat = np.fromstring(g.get("quat"), sep=" ")
        normal = np.array([2 * quat[0] * quat[2], 0, 1 - 2 * quat[2] ** 2])
        for side in (-1, 1):
            x, _, z = center + normal * (half - 0.0185)
            ET.SubElement(
                world,
                "geom",
                name=f"trim_{name}_{side}",
                type="box",
                pos=f"{x} {side * (terrain.half_width - 0.022)} {z}",
                quat=g.get("quat"),
                size=f"{length} 0.024 0.020",
                rgba=terrain.stripe,
                **decor,
            )
    for row in range(2):
        for cell in range(18):
            v = 0.93 if (row + cell) % 2 else 0.12
            ET.SubElement(
                world,
                "geom",
                name=f"paint_end_{row}_{cell}",
                type="box",
                pos=f"{FINISH_M + (row - 0.5) * 0.1} {(cell - 8.5) * terrain.half_width / 9} 0.0005",
                size=f"0.05 {terrain.half_width / 18} 0.0005",
                rgba=f"{v} {v} {v} 1",
                **decor,
            )
    for i, post in enumerate(world.findall("geom[@type='cylinder']")):
        if "bollard" in post.get("name", ""):
            x, y, _ = post.get("pos").split()
            for j in range(2):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"paint_post_{i}_{j}",
                    type="cylinder",
                    size="0.036 0.016",
                    pos=f"{x} {y} {0.15 + j * 0.085}",
                    rgba="0.95 0.95 0.89 1",
                    **decor,
                )


def texture(key, width, height):
    rng = np.random.default_rng(650 + list(PALETTE).index(key))
    y, x = np.indices((height, width))

    def noise(sigma):
        field = gaussian_filter(rng.normal(size=x.shape), sigma, mode="wrap")
        return field / field.std()

    value = noise(0) * 4 + noise(5) * 3
    if key == "wood":
        row = y // 48
        seams = ((x + row * 97) % 192 < 2) | (y % 48 < 2)
        value += 8 * noise((1, 16)) + 4 * noise((0.4, 6)) + 7 * (row % 3 - 1) - 48 * seams
    elif key == "wet":
        joints = (x % 192 < 2) | (y % 192 < 2)
        field = noise(30) + 0.24 * noise(7)
        value += 15 * np.tanh(5 * field) + 7 * noise((1, 14)) - 26 * joints
    elif key in ("mud", "dirt"):
        value += 11 * noise(21) + 7 * noise((3, 12)) + 6 * noise(1)
        if key == "mud":
            value += 11 * np.tanh(6 * noise((9, 24)))
    elif key in ("grass", "sand", "slate", "clay"):
        value += 15 * noise((1.2, 0.5)) + 7 * noise(9) + 4 * noise(28)
    elif key == "sill":
        value -= 120 * ((x + y) % 128 < 58)
    elif key == "gravel":
        value += 19 * noise(1.8) + 12 * noise(0.6)
    elif key in ("rubber", "asphalt"):
        value += 10 * noise(0.45)
        if key == "rubber":
            value += 8 * ((x + y) % 8 < 3)
    else:
        value -= 18 * ((x < 2) | (y < 2))
    color = np.array(PALETTE[key][0]) + value[:, :, None]
    return np.clip(color, 0, 255).astype(np.uint8)


def apply_textures(model):
    for i in range(model.ntex):
        name = model.texture(i).name
        if not name.startswith("surface_"):
            continue
        pixels = texture(name[8:], model.tex_width[i], model.tex_height[i])
        start = model.tex_adr[i]
        model.tex_data[start : start + pixels.size] = pixels.ravel()
