import argparse
import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from build import HERE, WORK, digest, run
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def track(model):
    parts = []
    for g in np.flatnonzero(model.geom_bodyid == 0):
        geom = model.geom(g)
        if not geom.name.startswith(("floor_", "trim_", "surround")):
            continue
        parts.append(
            {
                "name": geom.name,
                "position": geom.pos.tolist(),
                "size": (2 * geom.size).tolist(),
                "rotation": np.roll(geom.quat, -1).tolist(),
                "color": geom.rgba[:3].tolist(),
            }
        )
    return parts


def samples(model, trace, fps):
    times, qpos = trace["time"], trace["qpos"]
    if not (np.all(np.diff(times) > 0) and qpos.shape == (len(times), model.nq)):
        raise ValueError("Invalid trace dimensions or timestamps")
    data = mj.MjData(model)
    velocity = np.empty(model.nv)
    frames = np.arange(0, times[-1], 1 / fps)
    ground = trace.get("ground_z", np.zeros(len(times)))
    follow = gaussian_filter1d(
        np.column_stack((qpos[:, :2], ground)), 25, axis=0, mode="nearest"
    )
    for t, upper in zip(frames, np.searchsorted(times, frames)):
        upper = max(1, int(upper))
        lower = upper - 1
        data.qpos[:] = qpos[lower]
        mj.mj_differentiatePos(
            model, velocity, times[upper] - times[lower], qpos[lower], qpos[upper]
        )
        mj.mj_integratePos(model, data.qpos, velocity, max(0.0, t - times[lower]))
        mj.mj_forward(model, data)
        yield data, follow[lower]


def video(model, trace, path, width, height, fps, azimuth, cover_time):
    if width % 2 or height % 2 or fps <= 0:
        raise ValueError("Use even dimensions and a positive frame rate")
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.global_.fovy = 30
    model.vis.quality.shadowsize = 2048
    model.vis.quality.offsamples = 4
    camera = mj.MjvCamera()
    ramps = bool(track(model))
    camera.distance, camera.elevation, camera.azimuth = 2.10, -5, azimuth
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    cover = round(min(cover_time, trace["time"][-1] / 2) * fps)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=zLLM MuJoCo simulation",
        str(path),
    ]
    with (
        mj.Renderer(model, height=height, width=width) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        for frame, (data, position) in enumerate(samples(model, trace, fps)):
            camera.lookat[:] = position + [0, 0, 0.35]
            if ramps:
                t = frame / fps
                wide = np.clip(max(2.2 - t, t - trace["time"][-1] + 3.4) / 1.7, 0, 1)
                wide = wide * wide * (3 - 2 * wide)
                camera.distance = 2.64 + 4.15 * wide
                camera.azimuth = azimuth + (90 - azimuth) * wide
                camera.elevation = -5 - 4 * wide
                camera.lookat[:] += wide * (np.array([2.60, 0, 0.30]) - camera.lookat)
            model.light_pos[0, :2] = position[:2] + [1.4, -1.0]
            renderer.update_scene(data, camera=camera, scene_option=opt)
            rgb = renderer.render()
            if frame == cover:
                Image.fromarray(rgb).save(path.with_suffix(".png"))
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


def packed(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype)).decode("ascii")


def web_page(model, trace, path, fps):
    import fast_simplification

    project, web = WORK / "web", HERE / "web"
    project.mkdir(exist_ok=True)
    package = web / "package-lock.json"
    tool = project / "node_modules/.bin/esbuild"
    if (
        not tool.exists()
        or not (project / package.name).exists()
        or digest(package) != digest(project / package.name)
    ):
        for config in ("package.json", "package-lock.json"):
            shutil.copy2(web / config, project)
        run("npm", "ci", "--no-audit", "--no-fund", cwd=project)
    bundle = project / "viewer.js"
    run(
        tool,
        web / "viewer.js",
        "--bundle",
        "--minify",
        "--legal-comments=inline",
        f"--outfile={bundle}",
        NODE_PATH=str(project / "node_modules"),
    )
    parts, meshes = [], []
    for geom in np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_MESH):
        mesh = model.geom_dataid[geom]
        va, fa = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        xyz = model.mesh_vert[va : va + model.mesh_vertnum[mesh]]
        faces = model.mesh_face[fa : fa + model.mesh_facenum[mesh]]
        if len(faces) > 10000:
            xyz, faces = fast_simplification.simplify(
                xyz.copy(), faces.copy(), target_count=10000
            )
        parts.append(geom)
        meshes.append(
            {
                "vertices": packed(xyz, "<f4"),
                "indices": packed(faces, "<u4"),
                "name": model.body(model.geom_bodyid[geom]).name,
            }
        )
    motion, follow = [], []
    for data, position in samples(model, trace, fps):
        rotations = Rotation.from_matrix(data.geom_xmat[parts].reshape(-1, 3, 3)).as_quat()
        motion.append(np.column_stack((data.geom_xpos[parts], rotations)))
        follow.append(position)
    payload = {
        "fps": fps,
        "frames": len(motion),
        "meshes": meshes,
        "track": track(model),
        "motion": packed(motion, "<f4"),
        "follow": packed(follow, "<f4"),
    }
    html = (web / "index.html").read_text().replace("/*MOTION*/", json.dumps(payload))
    film = path.with_suffix(".mp4")
    if not film.exists():
        video(model, trace, film, 1280, 720, fps, 105, 5.0)
    fallback = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(film),
            "-an",
            "-vf",
            "fps=30,scale=960:540",
            "-c:v",
            "libvpx-vp9",
            "-row-mt",
            "1",
            "-speed",
            "5",
            "-crf",
            "29",
            "-b:v",
            "0",
            "-f",
            "webm",
            "pipe:1",
        ]
    )
    html = html.replace("/*FALLBACK*/", base64.b64encode(fallback).decode("ascii"))
    license_text = (project / "node_modules/three/LICENSE").read_text()
    html = html.replace("/*VIEWER*/", bundle.read_text().replace("</script", "<\\/script"))
    path.write_text(html + "\n<!--\n" + license_text + "\n-->\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay recorded MuJoCo poses at original speed"
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--azimuth", type=float)
    parser.add_argument("--cover-time", type=float, default=6.2)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    os.environ["TMPDIR"] = str(WORK)
    scene = mj.MjModel.from_xml_path(str(args.run / "scene.xml"))
    with np.load(args.run / "trace.npz") as recording:
        poses = {key: recording[key] for key in ("time", "qpos")}
        if "ground_z" in recording:
            poses["ground_z"] = recording["ground_z"]
    if args.azimuth is None:
        args.azimuth = 96 if track(scene) else 111
    if args.output.suffix == ".html":
        web_page(scene, poses, args.output, args.fps)
    elif args.output.suffix == ".mp4":
        video(
            scene,
            poses,
            args.output,
            args.width,
            args.height,
            args.fps,
            args.azimuth,
            args.cover_time,
        )
    else:
        parser.error("Choose an .mp4 or .html output")
