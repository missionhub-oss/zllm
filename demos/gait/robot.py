import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from terrain import FLAT

ASSETS = "https://github.com/HybridRobotics/berkeley-humanoid-lite-assets.git"
REVISION = "fc90fedd008b1e56a22e3c5221548d6b24f49707"
SIDES = ("left", "right")
LEGS = ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
ARMS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll")
JOINTS = tuple(
    f"{limb}_{side}_{joint}_joint"
    for limb, joints in (("leg", LEGS), ("arm", ARMS))
    for side in SIDES
    for joint in joints
)


def fetch(checkout):
    checkout = Path(checkout).resolve()
    if not checkout.exists():
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        subprocess.run(
            ["git", "-C", str(checkout), "fetch", "--depth=1", ASSETS, REVISION], check=True
        )
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--detach", REVISION], check=True
        )
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION or subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "--", "data/robots"]
    ):
        raise ValueError(f"Expected clean Berkeley model {REVISION} in {checkout}")
    return checkout / "data/robots/berkeley_humanoid/berkeley_humanoid_lite"


def vector(values):
    return " ".join(format(x, ".15g") for x in values)


def mount_camera(base):
    head = ET.SubElement(base, "body", name="head", pos="0.033 0 0.404")
    ET.SubElement(
        head,
        "geom",
        name="head_housing",
        type="box",
        size="0.033 0.051 0.029",
        mass="0.031",
        rgba="0.19 0.23 0.27 1",
    )
    tilt = np.deg2rad(38)
    axis = np.array([np.cos(tilt), 0, -np.sin(tilt)])
    lens = np.array([0.034, 0, -0.008])
    ET.SubElement(
        head,
        "geom",
        name="head_lens",
        type="cylinder",
        size="0.018 0.011",
        pos=vector(lens),
        zaxis=vector(axis),
        mass="0.004",
        rgba="0.03 0.08 0.11 1",
    )
    ET.SubElement(
        head,
        "camera",
        name="front",
        mode="fixed",
        pos=vector(lens + 0.012 * axis),
        xyaxes=vector([0, -1, 0, np.sin(tilt), 0, np.cos(tilt)]),
        fovy="70",
        resolution="160 120",
    )


def make_scene(assets, *, visual=True, friction=0.85, terrain=FLAT, camera=True):
    root = ET.parse(assets / "mjcf/berkeley_humanoid_lite.xml").getroot()
    root.find("compiler").set("meshdir", str(assets / "meshes") if visual else ".")
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", Path(mesh.get("file")).name)
    # Move the free joint origin to the midpoint of the two hip pitch axes.
    base = root.find("worldbody/body[@name='base']")
    for node in base:
        if "pos" in node.attrib:
            node.set("pos", vector(np.fromstring(node.get("pos"), sep=" ") - [-0.01, 0, 0.45]))
    base.set("pos", "0 0 0.41")
    if camera:
        mount_camera(base)
    # The electrical model supplies drivetrain friction, not MuJoCo's dry friction.
    root.find("default/default/joint").set("frictionloss", "0")
    for joint in root.findall(".//worldbody//joint"):
        j = JOINTS.index(joint.get("name"))
        large = (j < 12 and j % 6 < 4) or j in (12, 17)
        joint.set("armature", "0.007" if large else "0.002")
    root.find("default/default").remove(root.find("default/default/position"))
    for motor in root.findall("actuator/motor"):
        motor.attrib.pop("forcerange")
    magnetic = getattr(terrain, "magnetic_heading", 0.0)
    ET.SubElement(
        root,
        "option",
        timestep="0.0005",
        integrator="implicitfast",
        cone="elliptic",
        impratio="5",
        tolerance="1e-10",
        magnetic=vector([0.000024 * np.sin(magnetic), 0.000024 * np.cos(magnetic), -0.000037]),
    )
    world = root.find("worldbody")
    for side in SIDES:
        foot = world.find(f".//body[@name='leg_{side}_ankle_roll']")
        box = foot.find("geom[@class='collision']")
        box.set("name", side + "_foot")
        box.set("solref", "0.005 1")
        box.set("priority", "1")
        box.set("friction", f"{friction} 0.003 0.0001")
        # Rotate the site into the neutral forward, left, up frame.
        ET.SubElement(
            foot,
            "site",
            name=side + "_sole",
            pos="0 0.05 0.006",
            quat="0.5 0.5 -0.5 0.5",
            size="0.002",
            group="4",
        )
    ground = terrain.add_ground(world, visual=visual)
    for sensor in list(root.find("sensor")):
        if sensor.tag in ("framepos", "framelinvel", "framequat"):
            root.find("sensor").remove(sensor)
    ET.SubElement(root.find("sensor"), "magnetometer", name="imu_mag", site="imu")
    if visual:
        mesh_assets = root.find("asset")
        ET.SubElement(
            mesh_assets,
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1="0.76 0.84 0.92",
            rgb2="0.94 0.96 0.98",
            width="256",
            height="1536",
        )
        for material in mesh_assets.findall("material"):
            name = material.get("name")
            color = (
                "0.27 0.36 0.43 1"
                if any(
                    piece in name
                    for piece in ("knee", "ankle_pitch", "hip_yaw", "elbow", "shoulder_yaw")
                )
                else "0.83 0.87 0.9 1"
            )
            material.set("rgba", color)
        ET.SubElement(
            mesh_assets,
            "texture",
            name="tiles",
            type="2d",
            builtin="checker",
            rgb1="0.82 0.85 0.88",
            rgb2="0.77 0.8 0.84",
            width="512",
            height="512",
        )
        ET.SubElement(
            mesh_assets,
            "material",
            name="ground",
            texture="tiles",
            texrepeat="2 2",
            texuniform="true",
            specular="0.05",
        )
        if terrain.kind == "track":
            from surfaces import dress_track

            dress_track(root, terrain)
        else:
            for floor in ground:
                floor.set("material", "ground")
        light = getattr(terrain, "illumination", 1.0)
        ET.SubElement(
            world,
            "light",
            pos="2 -2 4",
            dir="0.15 0.35 -1",
            type="directional",
            diffuse=vector([0.65 * light] * 3),
        )
        view = ET.SubElement(root, "visual")
        ET.SubElement(view, "global", offwidth="1920", offheight="1080")
        ET.SubElement(
            view,
            "headlight",
            ambient=vector([0.46 * light] * 3),
            diffuse=vector([0.42 * light] * 3),
        )
        ET.SubElement(view, "rgba", haze="0.77 0.81 0.84 1")
    else:
        root.remove(root.find("asset"))
        for body in world.iter("body"):
            for geom in body.findall("geom[@class='visual']"):
                body.remove(geom)
    return ET.tostring(root, encoding="unicode")


def load_scene(assets, **kwargs):
    model = mj.MjModel.from_xml_string(make_scene(assets, **kwargs))
    if model.nq < 29 or model.nv < 28 or model.nu != 22:
        raise ValueError("Unexpected number of joints")
    return model
