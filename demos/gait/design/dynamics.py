import casadi as c
import mujoco as mj
import numpy as np

from build import WORK


def model_motion():
    m = mj.MjModel.from_xml_path(str(WORK / "physics.xml"))
    if (m.nq, m.nv, m.nu) != (29, 28, 22):
        raise ValueError("Unexpected robot topology")
    d = mj.MjData(m)
    d.qpos[:3] = 0
    d.qpos[8] = -0.155
    d.qpos[13] = 0.155
    d.qpos[10] = 0.29
    d.qpos[15] = -0.29
    mj.mj_forward(m, d)
    return m, d


def rot(a, t):
    x = c.skew(c.DM(a))
    return c.DM.eye(3) + c.sin(t) * x + (1 - c.cos(t)) * c.mtimes(x, x)


def rx(t):
    return rot([1, 0, 0], t)


def ry(t):
    return rot([0, 1, 0], t)


def rz(t):
    return rot([0, 0, 1], t)


def mechanism():
    m, d = model_motion()
    q = c.SX.sym("q", 20)
    v = c.SX.sym("v", 20)
    a = c.SX.sym("a", 20)
    wrench = c.SX.sym("u", 12)
    center = c.SX.sym("o", 6)
    # Six base coordinates, two legs and two shoulder pitch joints are free.
    base = rz(q[5]) @ ry(q[4]) @ rx(q[3])
    transforms = {1: (q[:3], base)}
    armature = np.zeros(20)
    groups = {1: []}
    owned = {1: 1}
    fnames = ["left", "right"]
    joints = []
    for i in range(1, m.njnt):
        name = m.joint(i).name
        if name.startswith("leg"):
            joints.append((i, i - 5, 1))
        if "shoulder_pitch" in name:
            side = int("right" in name)
            joints.append((i, 18 + side, 1 if side else -1))
    for i in range(2, m.nbody):
        parent = owned[m.body_parentid[i]]
        item = next((t for t in joints if m.jnt_bodyid[t[0]] == i), None)
        if item is None:
            owned[i] = parent
        else:
            j, k, sign = item
            armature[k] = m.dof_armature[m.jnt_dofadr[j]]
            cen = c.DM(d.xanchor[j])
            rot0 = rot(d.xaxis[j] * sign, q[k])
            xo, r = transforms[parent]
            transforms[i] = (xo + r @ (cen - rot0 @ cen), r @ rot0)
            owned[i] = i
            groups[i] = []
    for i in range(1, m.nbody):
        groups[owned[i]].append(i)
    poses = []
    masses = []
    # Combine each moving body with its rigidly attached masses.
    for i, parts in groups.items():
        shift, r = transforms[i]
        mass = sum(m.body_mass[j] for j in parts)
        center0 = sum(m.body_mass[j] * d.xipos[j] for j in parts) / mass
        second = np.zeros((3, 3))
        for j in parts:
            rr = d.ximat[j].reshape(3, 3)
            second += rr @ np.diag(0.5 * m.body_inertia[j].sum() - m.body_inertia[j]) @ rr.T
            off = d.xipos[j] - center0
            second += m.body_mass[j] * np.outer(off, off)
        loc = shift + r @ c.DM(center0)
        poses.extend([loc, c.vec(r)])
        masses.append((mass, c.DM(second)))
    y = c.vertcat(*poses)
    dy = c.jtimes(y, q, v)
    ddy = c.jtimes(dy, q, v) + c.jtimes(y, q, a)
    loads = []
    for i, (mass, second) in enumerate(masses):
        start = i * 12
        loads.append(mass * (ddy[start : start + 3] + c.DM([0.0, 0.0, 9.81])))
        loads.append(c.vec(c.reshape(ddy[start + 3 : start + 12], 3, 3) @ second))
    # Project inertial loads and contact wrenches into generalized coordinates.
    effort = c.jtimes(y, q, c.vertcat(*loads), True) + a * c.DM(armature)
    soles = []
    for side, prefix in enumerate(fnames):
        i = m.body("leg_" + prefix + "_ankle_roll").id
        shift, r = transforms[i]
        sole = shift + r @ c.DM(d.site(prefix + "_sole").xpos)
        force = wrench[6 * side : 6 * side + 3]
        moment = wrench[6 * side + 3 : 6 * side + 6]
        moment += c.cross(center[side * 3 : side * 3 + 3] - sole, force)
        effort -= c.jtimes(sole, q, force, True) + c.jtimes(
            c.vec(r), q, c.vec(0.5 * c.skew(moment) @ r), True
        )
        soles.append(c.vertcat(sole, c.vec(r)))
    return c.Function(
        "bhl",
        [q, v, a, wrench, center],
        [effort, *soles],
        ["q", "v", "a", "w", "centers"],
        ["force", "left", "right"],
    )


def check_dynamics():
    from scipy.spatial.transform import Rotation

    model = mechanism()
    m, d = model_motion()
    reference = np.fromfile(WORK / "track_walk.bin", "<f4").reshape(-1, 70).astype(float)
    accel = np.gradient(reference[:, 22:44], 1 / 250, axis=0)
    for i in range(100, len(reference), 83):
        pose = reference[i]
        q = np.r_[0, 0, 0.41, pose[[68, 67, 69]], pose[:12], -pose[12], pose[17]]
        d.qpos[:3] = q[:3]
        d.qpos[3:7] = Rotation.from_euler("xyz", q[3:6]).as_quat(scalar_first=True)
        d.qpos[17:] = q[6:18]
        d.qpos[7] = -q[18]
        d.qpos[12] = q[19]
        v = np.r_[np.zeros(6), pose[22:34], -pose[34], pose[39]]
        a = np.r_[np.zeros(6), accel[i, :12], -accel[i, 12], accel[i, 17]]
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        d.qvel[16:] = v[6:18]
        d.qacc[16:] = a[6:18]
        d.qvel[6] = -v[18]
        d.qacc[6] = -a[18]
        d.qvel[11] = v[19]
        d.qacc[11] = a[19]
        mj.mj_fwdPosition(m, d)
        mj.mj_comVel(m, d)
        t = np.zeros(m.nv)
        mj.mj_rne(m, d, 1, t)
        t += m.dof_armature * d.qacc
        residual, lf, rf = model(q, v, a, np.zeros(12), np.zeros(6))
        f = np.array(residual).ravel()
        np.testing.assert_allclose(
            d.site("left_sole").xpos, np.array(lf).ravel()[:3], atol=1e-8
        )
        np.testing.assert_allclose(
            d.site("right_sole").xpos, np.array(rf).ravel()[:3], atol=1e-8
        )
        np.testing.assert_allclose(f[:3], t[:3], atol=1e-7)
        np.testing.assert_allclose(f[6:18], t[16:], atol=1e-7)
        np.testing.assert_allclose(f[18:], [-t[6], t[11]], atol=1e-7)
