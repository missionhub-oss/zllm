import argparse
import base64
import json
import os
import shutil
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from build import HERE, WORK, digest, run
from simulation.camera import FIELDS, HEIGHT, WIDTH
from simulation.robot import fetch
from simulation.surfaces import apply_textures


def track(model):
    parts = []
    for g in range(model.ngeom):
        geom = model.geom(g)
        if model.geom_group[g] == 1:
            continue
        if not geom.name.startswith(
            ("floor_", "trim_", "surround", "paint_", "head_", "decor_")
        ):
            continue
        material = int(model.geom_matid[g])
        parts.append(
            {
                "id": g,
                "moving": bool(model.geom_bodyid[g]),
                "type": mj.mjtGeom(int(model.geom_type[g])).name.removeprefix("mjGEOM_"),
                "material": model.material(material).name if material >= 0 else "",
                "name": geom.name,
                "position": geom.pos.tolist(),
                "size": (2 * geom.size).tolist(),
                "rotation": np.roll(geom.quat, -1).tolist(),
                "color": geom.rgba[:3].tolist(),
            }
        )
    return parts


def texture_pack(model):
    textures = {}
    for i in range(model.ntex):
        name = model.texture(i).name
        if not name.startswith("surface_"):
            continue
        h, w, start = model.tex_height[i], model.tex_width[i], model.tex_adr[i]
        pixels = model.tex_data[start : start + h * w * 3].reshape(h, w, 3)
        out = BytesIO()
        Image.fromarray(pixels).save(out, format="PNG")
        textures[name] = base64.b64encode(out.getvalue()).decode("ascii")
    return textures


def recording(directory):
    result = json.loads((directory / "result.json").read_text())
    for name in ("trace.npz", "scene.xml", "config.json"):
        if digest(directory / name) != result["evidence"][name]:
            raise ValueError(f"Recording mismatch in {name}")
    with np.load(directory / "trace.npz") as archive:
        trace = {key: archive[key] for key in ("time", "qpos", "ground_z") if key in archive}
        if "navigation" in archive:
            trace["navigation"] = archive["navigation"]
        if result.get("camera", "off") != "off":
            if digest(directory / "camera.npz") != result["evidence"]["camera.npz"]:
                raise ValueError("Camera archive differs from the run")
            if tuple(result["camera_fields"]) != FIELDS[: archive["camera"].shape[1]]:
                raise ValueError("Unsupported camera report format")
            with np.load(directory / "camera.npz") as video:
                trace["rgb"] = video["rgb"]
            trace["camera"] = archive["camera"]
            trace["camera_hz"] = result.get("camera_hz", 25)
            trace["sample_ns"] = archive["sample_ns"]
    trace["metadata"] = {
        "git": result["git"],
        "policy": result["policy_id"],
        "firmware": result["build"].get("elf"),
        "seed": result["seed"],
        "mode": result.get("mode", "walk"),
        "terrain": result.get("terrain"),
        "trace": result["evidence"]["trace.npz"],
        "scene": result["evidence"]["scene.xml"],
    }
    if "rgb" in trace:
        trace["metadata"]["camera"] = result["evidence"]["camera.npz"]
    return trace


def received(trace, t):
    i = max(0, np.searchsorted(trace["sample_ns"], round(t * 1e9), side="right") - 1)
    log = trace["camera"][i]
    if not log[0]:
        return None, log
    return trace["rgb"][log[0] - 1], log


def camera_panel(trace, t, w, h):
    image, log = received(trace, t)
    if image is None:
        return
    width = min(round(w * 0.28), h // 2)
    height = width * HEIGHT // WIDTH
    margin = max(6, min(h, w) // 24)
    border = max(2, margin // 10)
    color = (237, 166, 53) if t * 1e6 - log[1] > 120000 else (245, 248, 250)
    edge = border + max(1, border // 2)
    x = y = edge
    rgb = np.empty((height + 2 * edge, width + 2 * edge, 3), dtype=np.uint8)
    rgb[:] = (30, 46, 55)
    rgb[y - border : y + height + border, x - border : x + width + border] = color
    rgb[y : y + height, x : x + width] = Image.fromarray(image).resize(
        (width, height), Image.Resampling.NEAREST
    )
    if log[6] == 1 and t * 1e6 - log[1] <= 120000:
        row = y + log[8] * height // HEIGHT
        for col in (x + width * 3 // 8, x + width * 9 // 16):
            rgb[row - 1 : row + border + 1, col - 1 : col + width // 16 + 1] = (14, 78, 70)
            rgb[row : row + border, col : col + width // 16] = (42, 249, 200)
    if "navigation" in trace:
        i = max(0, np.searchsorted(trace["sample_ns"], round(t * 1e9), side="right") - 1)
        mode, _, stage = trace["navigation"][i, 3:6]
        if stage == 4:
            text = {5: "JUMP", 6: "STEP OVER", 7: "BACK ROLL"}[mode]
            if mode == 6:
                row = trace["navigation"][i]
                if row[6] == 6:
                    text = "HOLD"
                elif row[8] < 500:
                    text = "SCANNING"
                elif len(row) > 10:
                    text = f"STEP OVER   {row[10]} mm"
        else:
            text = ("RUN" if mode else "WALK", "BRAKE", "TRANSFER", "FINISH")[stage]
        accent = (255, 184, 89) if stage else ((102, 205, 255) if mode else (95, 236, 195))
        strip_h = max(20, h // 20)
        strip = Image.new("RGB", (rgb.shape[1], strip_h), (22, 34, 42))
        draw = ImageDraw.Draw(strip)
        font = ImageFont.load_default(size=round(strip_h * 0.55))
        draw.ellipse(
            (strip_h * 0.4, strip_h * 0.34, strip_h * 0.72, strip_h * 0.66), fill=accent
        )
        draw.text((strip_h, strip_h / 2), text, anchor="lm", font=font, fill=(241, 248, 251))
        rgb = np.concatenate((rgb, np.asarray(strip)))
    return margin - edge, rgb


def inset(rgb, trace, t):
    h, w = rgb.shape[:2]
    panel = camera_panel(trace, t, w, h)
    if panel is not None:
        margin, pixels = panel
        ph, pw = pixels.shape[:2]
        rgb[margin : margin + ph, margin : margin + pw] = pixels


def sensor_movie(trace, path):
    if "rgb" not in trace:
        raise ValueError("The selected recording has no camera")
    hz = trace["camera_hz"]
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
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(hz),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "13",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=zLLM Gait onboard camera",
        "-metadata",
        "comment=" + json.dumps(trace["metadata"], separators=(",", ":")),
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in np.arange(0, trace["time"][-1], 1.0 / hz):
            pixels, _ = received(trace, t + 0.5 / hz)
            proc.stdin.write(
                pixels.tobytes() if pixels is not None else bytes(WIDTH * HEIGHT * 3)
            )
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Camera encoding failed")


def embedded_camera(trace):
    if "rgb" not in trace:
        return None
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        film = Path(tmp) / "front.mp4"
        sensor_movie(trace, film)
        return base64.b64encode(film.read_bytes()).decode("ascii")


def playback_model(path):
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    if not Path(compiler.get("meshdir")).is_dir():
        compiler.set("meshdir", str(fetch(WORK / "src/berkeley") / "meshes"))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    apply_textures(model)
    return model


def pose_at(model, data, velocity, times, qpos, t):
    upper = min(len(times) - 1, max(1, int(np.searchsorted(times, t))))
    lower = upper - 1
    data.qpos[:] = qpos[lower]
    mj.mj_differentiatePos(
        model, velocity, times[upper] - times[lower], qpos[lower], qpos[upper]
    )
    mj.mj_integratePos(model, data.qpos, velocity, max(0.0, t - times[lower]))
    mj.mj_forward(model, data)
    return lower


def follow_positions(qpos, ground, navigation=None):
    points = np.column_stack((qpos[:, :2], ground))
    if navigation is not None:
        # Leave space for the legs to pass below the camera inset.
        back = np.where(navigation[:, 3] == 7, navigation[:, 8], 0)
        phase = np.minimum(back / 250.0, 1.0)
        points[:, 0] -= 0.25 * phase * phase * (3 - 2 * phase)
    return gaussian_filter1d(points, 25, axis=0, mode="nearest")


def samples(model, trace, fps):
    times, qpos = trace["time"], trace["qpos"]
    if not (np.all(np.diff(times) > 0) and qpos.shape == (len(times), model.nq)):
        raise ValueError("Invalid trace dimensions or timestamps")
    data = mj.MjData(model)
    velocity = np.empty(model.nv)
    frames = np.arange(0, times[-1], 1 / fps)
    ground = trace.get("ground_z", np.zeros(len(times)))
    follow = follow_positions(qpos, ground, trace.get("navigation"))
    for t in frames:
        lower = pose_at(model, data, velocity, times, qpos, t)
        yield data, follow[lower]


def setup_shot(model, width, height, azimuth=None):
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.global_.fovy = 30
    model.vis.quality.shadowsize = 2048
    model.vis.quality.offsamples = 4
    model.vis.headlight.ambient[:] *= 0.84
    model.vis.headlight.diffuse[:] *= 0.72
    model.light_diffuse[:] *= 0.88
    camera = mj.MjvCamera()
    pieces = track(model)
    ramps = any(
        part["name"].startswith("floor_") and part["name"] != "floor_hurdle" for part in pieces
    )
    long_track = any(part["name"] == "floor_start_0" for part in pieces)
    route = any(part["name"].startswith("decor_") for part in pieces)
    if long_track:
        model.vis.map.znear = 0.001
        model.vis.map.zfar = 4
        model.vis.map.fogstart = 0.80
        model.vis.map.fogend = 2.20
        model.vis.map.shadowscale = 0.12
    if azimuth is None:
        azimuth = 110 if model.nq > 29 else (96 if ramps else 111)
        if route:
            azimuth = 106
    camera.distance, camera.elevation, camera.azimuth = 2.10, -5, azimuth
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    if route:
        opt.geomgroup[1] = 0
    opt.sitegroup[:] = 0
    return camera, opt, ramps, long_track, azimuth, route


def aim_shot(model, data, shot, t, duration, position):
    camera, _, ramps, long_track, azimuth, route = shot
    camera.lookat[:] = position + [0, 0, 0.35]
    if ramps:
        wide = np.clip(max(2.2 - t, t - duration + 3.4) / 1.7, 0, 1)
        wide = wide * wide * (3 - 2 * wide)
        if route:
            camera.distance = 2.73 + 1.9 * wide
            camera.azimuth = azimuth + 15 * wide
            camera.elevation = -12 - 6 * wide
            center = position + [0.62, 0, 0.33]
            camera.lookat[0] += 0.16
        elif long_track:
            side = np.clip((position[0] - 10.6) / 1.2, 0, 1)
            side = side * side * (3 - 2 * side)
            near_angle = azimuth + (92 - azimuth) * side
            camera.distance = 2.67 + 19.7 * wide
            camera.azimuth = near_angle + (70 - near_angle) * wide
            camera.elevation = (-12 + 5 * side) * (1 - wide) - 33 * wide
            center = np.array([7.95, 0.0, 0.18])
            camera.lookat[0] += 0.12
        else:
            camera.distance = 2.64 + 4.15 * wide
            camera.azimuth = azimuth + (90 - azimuth) * wide
            camera.elevation = -5 - 4 * wide
            center = np.array([2.60, 0.0, 0.30])
        camera.lookat[:] += wide * (center - camera.lookat)
    model.light_pos[0, :2] = position[:2] + [1.4, -1.0]
    mj.mj_camlight(model, data)


def video(model, trace, path, width, height, fps, azimuth, cover_time):
    if width % 2 or height % 2 or fps <= 0:
        raise ValueError("Use even dimensions and a positive frame rate")
    shot = setup_shot(model, width, height, azimuth)
    camera, opt = shot[:2]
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
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=zLLM MuJoCo simulation",
        "-metadata",
        "comment=" + json.dumps(trace["metadata"], separators=(",", ":")),
        str(path),
    ]
    with (
        mj.Renderer(model, height=height, width=width) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        for frame, (data, position) in enumerate(samples(model, trace, fps)):
            aim_shot(model, data, shot, frame / fps, trace["time"][-1], position)
            renderer.update_scene(data, camera=camera, scene_option=opt)
            rgb = renderer.render()
            if "rgb" in trace and not trace.get("world_only"):
                inset(rgb, trace, frame / fps)
            if frame == cover:
                Image.fromarray(rgb).save(path.with_suffix(".png"))
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


def packed(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype)).decode("ascii")


def web_page(model, recordings, path, fps):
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
    course = track(model)
    parts += [part["id"] for part in course if part["moving"]]
    payload = {
        "fps": fps,
        "meshes": meshes,
        "track": course,
        "textures": texture_pack(model),
        "trials": [],
    }
    for trace, film in recordings:
        motion, follow = [], []
        for data, position in samples(model, trace, fps):
            rotations = Rotation.from_matrix(data.geom_xmat[parts].reshape(-1, 3, 3)).as_quat()
            motion.append(np.column_stack((data.geom_xpos[parts], rotations)))
            follow.append(position)
        changes = []
        if "navigation" in trace:
            active = trace["navigation"][:, 3]
            for i in np.r_[0, np.flatnonzero(np.diff(active)) + 1]:
                changes.append([float(trace["time"][i - 1]) if i else 0.0, int(active[i])])
        payload["trials"].append(
            {
                "frames": len(motion),
                "motion": packed(motion, "<f4"),
                "follow": packed(follow, "<f4"),
                "metadata": trace["metadata"],
                "changes": changes,
                "video": fallback_video(model, trace, film, fps),
                "sensor": embedded_camera(trace),
            }
        )
    html = (web / "index.html").read_text().replace("/*MOTION*/", json.dumps(payload))
    license_text = (project / "node_modules/three/LICENSE").read_text()
    html = html.replace("/*VIEWER*/", bundle.read_text().replace("</script", "<\\/script"))
    path.write_text(html + "\n<!--\n" + license_text + "\n-->\n")


def fallback_video(model, trace, film, fps):
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        target = Path(tmp) / "fallback.webm"
        if not film.exists():
            film = Path(tmp) / "video.mp4"
            video(model, trace, film, 1280, 720, fps, 105, 5.0)
        else:
            tags = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format_tags=comment",
                    "-of",
                    "json",
                    str(film),
                ]
            )
            comment = json.loads(tags)["format"].get("tags", {}).get("comment")
            if not comment or json.loads(comment) != trace["metadata"]:
                raise ValueError("Regenerate gait.mp4 from this recording before embedding it")
        run(
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            film,
            "-an",
            "-vf",
            "fps=30,scale=960:540",
            "-c:v",
            "libvpx-vp9",
            "-threads",
            "4",
            "-row-mt",
            "1",
            "-deadline",
            "realtime",
            "-cpu-used",
            "5",
            "-crf",
            "31",
            "-b:v",
            "0",
            target,
        )
        return base64.b64encode(target.read_bytes()).decode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay recorded MuJoCo poses at original speed"
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--with-run", type=Path, help="Include a matching run in the walking replay"
    )
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--azimuth", type=float)
    parser.add_argument("--cover-time", type=float, default=6.2)
    parser.add_argument("--view", choices=("combined", "world", "sensor"), default="combined")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    os.environ["TMPDIR"] = str(WORK)
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        parser.error("Choose positive dimensions and frame rate")
    if args.with_run and args.output.suffix != ".html":
        parser.error("--with-run needs an HTML output")
    poses = recording(args.run)
    if args.view != "combined" and args.output.suffix != ".mp4":
        parser.error("--view selects the MP4 layout")
    if args.view == "sensor":
        sensor_movie(poses, args.output)
        raise SystemExit(0)
    poses["world_only"] = args.view == "world"
    scene = playback_model(args.run / "scene.xml")
    if args.output.suffix == ".html":
        recordings = [(poses, args.run / "gait.mp4")]
        if args.with_run:
            other = recording(args.with_run)
            a, b = poses["metadata"], other["metadata"]
            if (
                not a["mode"].endswith("walk")
                or not b["mode"].endswith("run")
                or any(a[k] != b[k] for k in ("scene", "seed", "firmware", "policy", "terrain"))
            ):
                parser.error("The two recordings must use matching course, seed and firmware")
            recordings.append((other, args.with_run / "gait.mp4"))
        web_page(scene, recordings, args.output, args.fps)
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
