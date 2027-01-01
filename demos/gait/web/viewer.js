import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const clip = JSON.parse(document.querySelector('#clip').textContent);
const unpack = (encoded, Type = Float32Array) =>
  new Type(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)).buffer);
const stage = document.querySelector('#stage');
const container = document.querySelector('main');
const play = document.querySelector('#play');
const slider = document.querySelector('#timeline');
const reset = document.querySelector('#reset');
const selector = document.querySelector('#gaits');
const label = document.querySelector('#label');
const sensor = document.querySelector('#sensor');
const front = document.querySelector('#front');
const modeButtons = [...selector.querySelectorAll('button')];
const modeNames = ['步行', '跑步', '步行', '跑步', '走跑切换', '跳跃', '跨栏', '后滚翻'];
let changes = [];
function showMode(time) {
  if (!changes.length) return;
  const current = changes.findLast(([at]) => time >= at);
  const text = modeNames[current[1]];
  if (label.textContent !== text) label.textContent = text;
}
function chooseMotion(change) {
  const paired = clip.trials.length === 2;
  selector.hidden = !paired;
  label.hidden = paired;
  const trial = clip.trials[0];
  changes = trial.changes;
  label.textContent = trial.metadata.mode.endsWith('run') ? '跑步' : '步行';
  showMode(0);
  for (const button of modeButtons) {
    button.onclick = () => {
      for (const other of modeButtons) other.setAttribute('aria-pressed', String(button === other));
      change(clip.trials[Number(button.dataset.mode)]);
    };
  }
  change(clip.trials[0]);
}
function fit() {
  if (window.self === window.top) container.style.height = Math.max(innerHeight, 394) + 'px';
}
fit();
window.addEventListener('resize', fit);
function playIcon(playing) {
  play.setAttribute('aria-label', playing ? '暂停' : '播放');
  play.querySelector('path').setAttribute('d', playing ?
    'M5 3h5v18H5zm9 0h5v18h-5z' : 'M6 3v18l15-9z');
}

function film() {
  document.querySelector('nav').hidden = true;
  const video = document.createElement('video');
  video.playsInline = video.muted = video.autoplay = true;
  stage.append(video);
  video.onplay = () => playIcon(true);
  video.onpause = () => playIcon(false);
  play.onclick = () => video.paused ? video.play() : video.pause();
  reset.onclick = () => { video.currentTime = 0; video.play(); };
  slider.max = 1000;
  slider.oninput = () => { video.pause(); video.currentTime = video.duration * slider.value / 1000; };
  video.ontimeupdate = () => {
    showMode(video.currentTime);
    if (video.duration) slider.value = 1000 * video.currentTime / video.duration;
  };
  chooseMotion(trial => {
    slider.value = 0;
    video.src = 'data:video/webm;base64,' + trial.video;
    video.play().catch(() => playIcon(false));
  });
}

function interactive(canvas) {
let motion, follow, last;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xeef2f4);
scene.fog = new THREE.FogExp2(0xeef2f4, 0.155);
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
stage.append(renderer.domElement);
const env = new THREE.PMREMGenerator(renderer);
scene.environment = env.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.58;
env.dispose();
const main = new THREE.DirectionalLight(0xfffbf5, 2.15);
main.castShadow = true;
main.shadow.mapSize.set(2048, 2048);
Object.assign(main.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.1, far: 8 });
main.shadow.normalBias = 0.0007;
main.shadow.bias = -0.00008;
main.shadow.radius = 3;
scene.add(main, main.target, new THREE.HemisphereLight(0xe8f5ff, 0xfff8ed, 0.83));
const floor = new THREE.Mesh(new THREE.PlaneGeometry(70, 70),
  new THREE.MeshStandardMaterial({ color: 0xdce4e7, roughness: 0.91 }));
floor.receiveShadow = true;
scene.add(floor);
const grid = new THREE.GridHelper(34, 68, 0xa8bac6, 0xa8bac6);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0.0001;
grid.material.transparent = true;
grid.material.opacity = 0.29;
scene.add(grid);
const moving = [];
const loader = new THREE.TextureLoader();
const textures = new Map();
const surface = (key, x, y) => {
  if (!clip.textures[key]) return null;
  if (!textures.has(key)) {
    const map = loader.load('data:image/png;base64,' + clip.textures[key]);
    map.colorSpace = THREE.SRGBColorSpace;
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.anisotropy = 4;
    textures.set(key, map);
  }
  const map = textures.get(key).clone();
  map.repeat.set(x, y);
  map.needsUpdate = true;
  return map;
};
function geometry(type, size) {
  if (type === 'ELLIPSOID') {
    return new THREE.SphereGeometry(1, 20, 14).scale(...size.map(v => v / 2));
  }
  if (type === 'CAPSULE') {
    return new THREE.CapsuleGeometry(size[0] / 2, size[1], 8, 24).rotateX(Math.PI / 2);
  }
  if (type === 'CYLINDER') {
    return new THREE.CylinderGeometry(size[0] / 2, size[0] / 2, size[1], 32).rotateX(Math.PI / 2);
  }
  return new THREE.BoxGeometry(...size);
}
for (const piece of clip.track) {
  const {name, position, rotation, size, color, type, material} = piece;
  if (name === 'surround') {
    floor.position.z = position[2];
    grid.position.z += position[2];
    if (clip.textures[material]) {
      floor.material.map = surface(material, 70, 70);
      floor.material.color.set(0xffffff);
      grid.visible = false;
    }
    continue;
  }
  const map = surface(material, size[0], size[1]);
  const albedo = new THREE.Color(...color).convertSRGBToLinear();
  const section = new THREE.Mesh(
    geometry(type, size),
    new THREE.MeshStandardMaterial({
      map, color: map ? 0xffffff : material === 'ground' ? 0xdce4e7 : albedo,
      roughness: material === 'surface_wet' ? 0.13 : material === 'surface_mud' ? 0.46 : 0.83,
    })
  );
  section.position.fromArray(position);
  section.quaternion.fromArray(rotation);
  section.receiveShadow = section.castShadow = true;
  if (piece.moving) moving.push(section);
  scene.add(section);
}

const parts = clip.meshes.map(({ vertices, indices, name }) => {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(unpack(vertices), 3));
  geo.setIndex(new THREE.BufferAttribute(unpack(indices, Uint32Array), 1));
  geo.computeVertexNormals();
  const dark = /hip_yaw|shoulder_yaw|elbow|ankle_pitch|imu/.test(name);
  const accent = /shoulder_roll|hip_roll/.test(name);
  const part = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: dark ? 0x243543 : accent ? 0x197d89 : 0xb0bfca, metalness: 0.42, roughness: 0.4,
  }));
  part.castShadow = part.receiveShadow = true;
  scene.add(part);
  return part;
});
parts.push(...moving);

const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 60);
camera.up.set(0, 0, 1);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.minDistance = 0.55;
const hasCourse = clip.track.some(item => item.name.startsWith('floor_'));
const longCourse = clip.track.some(item => item.name === 'floor_start_0');
orbit.maxDistance = longCourse ? 32 : hasCourse ? 10 : 6;
orbit.enablePan = false;
orbit.maxPolarAngle = Math.PI * 0.5;
orbit.target.set(0, 0, 0.35);
const buttons = [...document.querySelectorAll('[data-angle]')];
let angle = 0;
function view(deg) {
  sensor.pause();
  sensor.hidden = true;
  front.setAttribute('aria-pressed', 'false');
  angle = deg;
  const a = THREE.MathUtils.degToRad(deg);
  const r = Math.max(hasCourse ? 2.65 : 2.25, 1.20 / camera.aspect);
  camera.position.copy(orbit.target).add(new THREE.Vector3(r * Math.sin(a), -r * Math.cos(a), longCourse ? 0.55 : 0.18));
  buttons.forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.angle) === deg)));
  orbit.update();
}
function resize() {
  camera.aspect = stage.clientWidth / stage.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(stage.clientWidth, stage.clientHeight);
  if (angle !== null && sensor.hidden) view(angle);
}
window.addEventListener('resize', resize);
resize();
buttons.forEach(button => button.onclick = () => view(Number(button.dataset.angle)));
orbit.addEventListener('start', () => {
  angle = null;
  buttons.forEach(b => b.setAttribute('aria-pressed', 'false'));
});

let playing = true, frame = 0, then = performance.now();
function syncSensor() {
  if (sensor.hidden || !sensor.readyState) return;
  const t = frame / clip.fps;
  if (Math.abs(sensor.currentTime - t) > (playing ? 0.08 : 0.01)) sensor.currentTime = t;
  if (playing && sensor.paused && !sensor.ended) sensor.play().catch(() => setPlaying(false));
  if (!playing) sensor.pause();
}
front.onclick = () => {
  sensor.hidden = false;
  front.setAttribute('aria-pressed', 'true');
  buttons.forEach(b => b.setAttribute('aria-pressed', 'false'));
  syncSensor();
};
sensor.onloadeddata = syncSensor;
function setPlaying(value) {
  playing = value;
  then = performance.now();
  playIcon(playing);
  syncSensor();
}
chooseMotion(trial => {
  motion = unpack(trial.motion);
  follow = unpack(trial.follow);
  last = trial.frames - 1;
  slider.max = String(last);
  slider.value = '0';
  frame = 0;
  front.hidden = !trial.sensor;
  if (trial.sensor) sensor.src = 'data:video/mp4;base64,' + trial.sensor;
  else if (!sensor.hidden) view(angle ?? 0);
  setPlaying(true);
});
play.onclick = () => {
  if (frame >= last) frame = 0;
  setPlaying(!playing);
};
slider.oninput = () => { frame = Number(slider.value); setPlaying(false); };
reset.onclick = () => { frame = 0; setPlaying(true); };
window.addEventListener('keydown', e => {
  if (e.code === 'Space' && e.target === document.body) {
    e.preventDefault();
    play.click();
  }
});
document.addEventListener('visibilitychange', () => { then = performance.now(); });
const delta = new THREE.Vector3();
function draw(now) {
  if (playing && !document.hidden) {
    frame += Math.max(0, now - then) * clip.fps / 1000;
    if (frame >= last) { frame = last; setPlaying(false); }
  }
  then = now;
  const i = Math.floor(frame);
  showMode(frame / clip.fps);
  slider.value = String(i);
  if (!sensor.hidden) {
    syncSensor();
    requestAnimationFrame(draw);
    return;
  }
  parts.forEach((p, j) => {
    const offset = (i * parts.length + j) * 7;
    p.position.fromArray(motion, offset);
    p.quaternion.fromArray(motion, offset + 3);
  });
  delta.fromArray(follow, i * 3);
  delta.z += 0.35;
  delta.sub(orbit.target);
  orbit.target.add(delta);
  camera.position.add(delta);
  main.target.position.copy(orbit.target);
  main.position.copy(orbit.target).add(delta.set(1.8, -2.8, 4.2));
  orbit.update();
  renderer.render(scene, camera);
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
}

const canvas = document.createElement('canvas');
if (canvas.getContext('webgl2', { antialias: true })) interactive(canvas);
else film();
