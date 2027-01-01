import casadi as c
import numpy as np

from reference import load_reference

from .dynamics import mechanism, model_motion

rad = np.pi / 180.0


def reflect(q):
    j = c.DM([-1, -1, 1, 1, 1, -1])
    return c.vertcat(
        q[0, :],
        -q[1, :],
        q[2, :],
        -q[3, :],
        q[4, :],
        -q[5, :],
        j * q[12:18, :],
        j * q[6:12, :],
        q[19, :],
        q[18, :],
    )


def periodic_shift(v, i):
    n = v.size2()
    return v[:, (np.arange(n) + i) % n]


def solve_cycle(seed, grade):
    model = mechanism()
    m, _ = model_motion()
    M = 25
    n = 2 * M
    step = 0.229
    period = 0.880
    dt = period / n
    ds, heel, toe = 3, 3, 24
    width = 0.046
    p = np.arange(n) / n
    grid = p[:M]
    shoulder = np.radians(-11.2 * np.cos(2 * np.pi * (p - 0.018)) - 1.0)
    init = seed["q"][:, :M]
    on_slope = grade != 0
    opt = c.Opti()
    # Optimize the first half period. Reflecting the two sides gives the other half.
    z = opt.variable(20, M)
    f = opt.variable(12, M)
    scaling = c.DM(
        [0.15, 0.04, 0.4, 0.12, 0.08, 0.12]
        + [0.16, 0.16, 0.42, 0.66, 0.23, 0.15] * 2
        + [0.2, 0.2]
    )
    fs = c.DM([38, 31, 160, 4, 13, 3] * 2)
    q0 = z * c.repmat(scaling, 1, M)
    u = f * c.repmat(fs, 1, M)
    opt.set_initial(z, init / np.array(scaling))
    phase = np.clip(grid / (ds / n), 0, 1)
    load_fraction = phase**2 * (3 - 2 * phase)
    ui = seed["u"]
    opt.set_initial(f, ui / np.array(fs))
    q = c.horzcat(q0, reflect(q0))
    full = c.vertcat(q[0, :] + 2 * step * c.DM(p).T, q[1:, :])
    centers = c.repmat(c.DM([0.036, width, 0.0, 0.036 - step, -width, 0.0]), 1, M)

    def d1(t):
        return (periodic_shift(t, 1) - periodic_shift(t, -1)) / (2 * dt)

    def d2(t):
        return (periodic_shift(t, 1) + periodic_shift(t, -1) - 2 * t) / dt**2

    v = d1(q)
    vel = c.vertcat(v[0, :] + 2 * step / period, v[1:, :])
    acc = d2(q)
    # Solve in the surface frame and evaluate gravity in the world frame.
    slope = rad * grade
    cs, sn = np.cos(slope), np.sin(slope)
    Rg = c.DM([[cs, 0, -sn], [0, 1, 0], [sn, 0, cs]])

    def grounded(t):
        return c.vertcat(t[0, :] * cs, t[1, :], t[2, :] + sn * t[0, :], t[3:, :])

    def world(z):
        return c.vertcat(*[Rg @ z[i : i + 3, :] for i in range(0, z.size1(), 3)])

    def local(z):
        return c.vertcat(*[Rg.T @ z[i : i + 3, :] for i in range(0, z.size1(), 3)])

    force, L, R = model.map(M)(
        grounded(full[:, :M]),
        grounded(vel[:, :M]),
        grounded(acc[:, :M]),
        world(u),
        world(centers),
    )
    L, R = local(L), local(R)
    act = opt.variable(14, M) * 15.0
    opt.set_initial(act, seed["effort"][6:])
    opt.subject_to((act - force[6:, :]) / 15 == 0)
    effort = c.vertcat(force[:6, :], act)

    def positive(a):
        return c.fmax(a, 0)

    def avg(a):
        return c.sumsqr(a) / a.numel()

    def bound(x, low, high):
        opt.subject_to(opt.bounded(low, x, high))

    cost = []

    def loss(x, w=1.0):
        cost.append(avg(x) * w)

    follow = 65 if on_slope else 32
    loss(
        (q0 - c.DM(init))
        / c.repmat(
            c.DM(
                [0.025, 0.010, 0.008, 0.035, 0.04, 0.05]
                + [0.065, 0.065, 0.095, 0.135, 0.125, 0.055] * 2
                + [0.070, 0.070]
            ),
            1,
            M,
        ),
        follow,
    )
    loss((u - c.DM(ui)) / c.repmat(fs, 1, M), follow * 0.5)
    opt.subject_to(effort[:6, :] / c.repmat(c.DM([160, 160, 160, 15, 15, 15]), 1, M) == 0)
    bound(q0[0, :], -0.215, -0.008)
    bound(q0[1, :], -0.072, 0.072)
    bound(q0[2, :], 0.37, 0.449)
    bound(q0[3, :], -0.153, 0.153)
    bound(q0[4, :], -0.02, 0.112)
    bound(q0[5, :], -0.168, 0.168)
    loss(q0[5, :] / 0.09, 0.12)
    loss((q0[4, :] - 0.044) / 0.05, 0.26)
    pitch_weight = 1.4 if on_slope else 0.63
    loss((q0[4, :] - c.sum2(q0[4, :]) / M) / 0.021, pitch_weight)
    loss(v[4, :] / 0.42, pitch_weight * 0.4)
    loss(q0[3, :] / 0.115, 0.35)
    loss((q0[2, :] - 0.405) / 0.017, 0.2)
    loss(v[2, :] / 0.22, 0.03)
    loss(v[3, :] / 1.0, 0.13)
    loss(acc[2, :] / 3.0, 0.18)
    loss(acc[3, :] / 8, 0.20)
    loss(acc[4, :] / 4.4, 0.23)
    loss(acc[5, :] / 9, 0.13)
    loss(d1(acc[3:6, :]) / 345, 0.09)
    loss(acc[0, :] / 3.6, 0.03)
    loss(acc[1, :] / 2.3, 0.1)
    for i in range(6):
        joint = m.joint(11 + i)
        bound(
            q[6 + i, :], max(-0.66, joint.range[0] + 0.008), min(1.55, joint.range[1] - 0.008)
        )
    bound(q[9, :], 0.10, 1.347)
    bound(q[8, :], -38.0 * rad, 13.2 * rad)
    bound(q[10, :], -22.0 * rad, 21.0 * rad)
    bound(q[18, :], -0.44, 0.44)
    bound(q[11, :], -0.24, 0.24)
    for i in (6, 7):
        loss(q[i, :] / 0.26, 0.055)
        bound(q[i, :], -0.55, 0.55)
    loss(q[11, :] / 0.18, 0.055)
    arm = 1.1 if on_slope else 1.0
    loss((q[18, :] - c.DM(shoulder).T) / 0.085, arm * 0.8)
    loss(v[18, :] / 2.0, arm * 0.45)
    loss((q[18, :] + periodic_shift(q[18, :], M) + 0.03) / 0.13, arm * 0.52)
    # Mechanical positions are relative to the zero angle of the asset.
    for footno, pose in enumerate([L, R]):
        w = u[footno * 6 : footno * 6 + 6, :]
        fx, fy, fz, tx, ty, tz = c.vertsplit(w)
        pitch = pose[5, :]
        axis = pose[6:9, :]
        pos = pose[:3, :]
        target = centers[3 * footno : 3 * footno + 3, :]
        stance_end = M if footno == 0 else ds + 1
        contact = slice(0, stance_end)
        a = axis[:, contact]
        opt.subject_to(a[0, :] == 0)
        opt.subject_to(a[2, :] == 0)
        opt.subject_to(a[1, :] >= 0.95)
        opt.subject_to(pose[11, :] >= 0.005)
        if footno:
            opt.subject_to(w[:, ds:] == 0)
            opt.subject_to(pitch[:, contact] <= 0)
            lever = c.DM.ones(1, stance_end) * 0.11
            edge = list(range(ds))
            flat = []
        else:
            opt.subject_to(w[:, 0] == 0)
            if heel:
                opt.subject_to(pitch[:, :heel] >= 0)
            opt.subject_to(pitch[:, heel : min(toe + 1, M)] == 0)
            if toe + 1 < M:
                opt.subject_to(pitch[:, toe + 1 :] <= 0)
            lever = c.DM(
                np.where(np.arange(M) < heel, -0.11, np.where(np.arange(M) > toe, 0.11, 0.0))
            ).T
            edge = [*range(1, heel), *range(toe + 1, M)]
            flat = list(range(max(heel, 1), min(M, toe + 1)))
        opt.subject_to(
            (
                pos[:, contact]
                - target[:, contact]
                + (pose[3:6, contact] - c.repmat(c.DM([1, 0, 0]), 1, stance_end))
                * c.repmat(lever, 3, 1)
            )
            / 0.1
            == 0
        )
        if edge:
            opt.subject_to((ty[:, edge] + lever[:, edge] * fz[:, edge]) / 15 == 0)
            torsion = tz[:, edge] - lever[:, edge] * fy[:, edge]
            for s in [-1, 1]:
                opt.subject_to((s * torsion - 0.009 * fz[:, edge]) / 2 <= 0)
        if flat:
            for s in [-1, 1]:
                opt.subject_to((s * ty[:, flat] - 0.102 * fz[:, flat]) / 14 <= 0)
                opt.subject_to((s * tz[:, flat] - 0.029 * fz[:, flat]) / 4 <= 0)
        active = slice(1, M) if not footno else slice(0, ds)
        bound(fz[:, active], 0.1, 290.0)
        for w1, span in [(tx, 0.031), (fx, 0.51), (fy, 0.40)]:
            for s in [-1, 1]:
                opt.subject_to((s * w1[:, active] - span * fz[:, active]) / (160 * span) <= 0)
        load = c.DM(1 - load_fraction if footno else load_fraction).T
        loss((fz - load * 160) / 70, 0.15)
        loss(tx / 2.3, 0.06)
        loss(tz / 2.8, 0.03)
        loss(ty / 10, 0.09)
        if footno:
            t0 = ds / n
            x = np.clip((p[M:] - 0.5 - t0) / (0.5 - t0), 0, 1)
            hmin = 0.015 * np.minimum(1, np.sin(np.pi * x) ** 1.3 * 1.08)
            hmin += 0.002 * np.exp(-(((x - 0.14) / 0.125) ** 2)) * np.clip(x * 8, 0.0, 1.0)
            hmin += (
                0.008 * np.exp(-(((x - 0.85) / 0.19) ** 2)) * np.minimum(1, (1 - x) * 8) ** 1.5
            )
            for edge_x in (-1, 1):
                for edge_y in (-1, 1):
                    corner = (
                        pos[2, :] + edge_x * 0.11 * pose[5, :] + edge_y * 0.036 * pose[8, :]
                    )
                    opt.subject_to(corner[:, ds + 1 :] >= c.DM(hmin[ds + 1 :]).T)
            loss(pose[6, :] / 0.18, 0.06)
            loss(pose[8, :] / 0.16, 0.08)
            loss((pos[1, :] + width) / 0.047, 0.1)
            loss((pos[1, :] + width) / 0.047, 0.3)
            bound(pos[1, :], -0.195, -0.015)
            for edge_x in (-1, 1):
                bound(pos[1, :] + edge_x * 0.11 * pose[4, :], -0.25, -0.016)
                for zoff in (0, 0.04):
                    inner = (
                        pos[1, :]
                        + edge_x * 0.11 * pose[4, :]
                        + 0.036 * pose[7, :]
                        + zoff * pose[10, :]
                    )
                    opt.subject_to(inner[:, ds + 1 :] <= -(0.008 if on_slope else 0.006))
    total = u[:3, :] + u[6:9, :]
    bound(total[2, :], 5, 375)
    combined = c.horzcat(u[:6, :], c.repmat(c.DM([1, -1, 1, -1, 1, -1]), 1, M) * u[6:12, :])
    loss(d1(combined[2, :]) / 2400, 0.7)
    loss(d2(combined[2, :]) / 115000, 0.105)
    loss(d1(combined[:2, :]) / 750, 0.19)
    loss(d1(combined[3:, :]) / 230, 0.14)
    loss(d2(combined[3:, :]) / 14000, 0.035)
    loss(positive((c.fabs(total[0, :]) - 0.175 * total[2, :]) / 12), 0.48)
    loss(positive((c.fabs(total[1, :]) - 0.13 * total[2, :]) / 8), 0.18)
    loss((total[2, :] - 160) / 43, 0.34)
    loss(d1(combined[1, :]) / 1050, 0.10)
    loss(positive((c.fabs(combined[0, :]) - 0.23 * combined[2, :]) / 12), 0.35)
    loss(positive((c.fabs(combined[1, :]) - 0.18 * combined[2, :]) / 12), 0.2)
    loss(positive((c.sqrt(c.sum1(combined[:2, :] ** 2) + 1e-10) - 0.185 * combined[2, :]) / 9))
    loss(positive((c.fabs(combined[3, :]) - 0.023 * combined[2, :]) / 1.75), 0.6)
    loss(positive((c.fabs(combined[4, :]) - 0.071 * combined[2, :]) / 5.0), 0.55)
    signs = c.repmat(c.DM([-1, -1, 1, 1, 1, -1]), 1, M)
    leg_tau = c.horzcat(effort[6:12, :], signs * effort[12:18, :])
    speed = v[6:12, :]
    for j in range(6):
        tau = leg_tau[j, :]
        motor = 0.919 if j < 4 else 1.176
        volts = speed[j, :] * motor + tau * (0.152 if j < 4 else 0.382)
        loss(positive((c.fabs(volts) - 10) / 1.2), 0.48)
        loss(positive((c.fabs(tau) - 15.0) / 3), 0.55)
        loss(tau / 11.0, 0.065)
        loss(d1(tau) / 430.0, 0.04)
        loss(d2(tau) / 28000.0, 0.02)
        loss(d1(tau) / 450.0, 0.1)
        loss(acc[6 + j, :] / 115.0, 0.038)
        loss(d1(acc[6 + j, :]) / 4100.0, 0.035)
        bound(volts, -11.7, 11.7)
        bound(tau, -18.2, 18.2)
        lim = 10 if j > 3 else 12.8
        bound((periodic_shift(q[6 + j, :], 1) - q[6 + j, :]) / dt, -lim, lim)
    human = load_reference().canonical_mean_deg
    for j, (joint, weight, sigma, goal) in enumerate(
        zip(
            [-q[8, :], q[9, :], -q[10, :], q[18, :]],
            [1.5, 2.4, 9 if on_slope else 15, 0.58],
            [6.0, 7.0, 5.0, 5.0],
            [0.963, 0.967, 0.919, 0.91],
        )
    ):
        goal_curve = np.interp(
            (p + 0.015) % 1,
            np.linspace(0, 1, 101),
            human[["hip_ipsi", "knee_ipsi", "ankle_ipsi", "shoulder_ipsi"][j]],
        )
        if j == 2:
            goal_curve -= 2
            loss(positive(-q[10, :] / rad - 15) / 3.5)
        k = c.DM(goal_curve * rad).T
        loss((joint - k) / (rad * sigma), weight)
        center = joint - c.sum2(joint) / n
        k = k - np.mean(goal_curve) * rad
        corr = c.dot(center, k) / c.sqrt(c.sumsqr(center) * c.sumsqr(k) + 1e-14)
        loss(positive((goal - corr) / (0.04 if j != 2 else 0.062)), 1.7)
    loss(acc[18, :] / 26, 0.13)
    loss(v[18, :] / 1.8, 0.08)
    if on_slope:
        leg = -q[8, :] + c.sum2(q[8, :]) / n
        for other in (False, True):
            arm = q[18, :] - c.sum2(q[18, :]) / n
            if other:
                arm = -periodic_shift(arm, M)
            similarity = -c.dot(arm, leg) / c.sqrt(c.sumsqr(arm) * c.sumsqr(leg) + 1e-14)
            loss(positive((0.86 - similarity) / 0.035), 1.5)
    sup = np.where((p >= 0.35) & (p < 0.45))[0]
    opt.subject_to(c.sum2(-q[8, sup]) / len(sup) <= rad * 1.0)
    opt.subject_to(c.sum2(q[9, sup]) / len(sup) <= rad * 11.75)
    obj = sum(cost)
    opt.minimize(obj)
    sol = solve(opt)
    return {
        k: sol.value(a)
        for k, a in {
            "q": q,
            "full": full,
            "v": v,
            "tau": leg_tau,
            "u": u,
            "cost": obj,
            "residual": effort[:6, :],
            "L": L,
            "R": R,
            "effort": effort,
        }.items()
    } | {
        "step": step,
        "cycle": period,
        "take": ds / n + 0.5,
        "heel": heel / n,
        "toe": toe / n,
        "ph": p,
        "width": width,
        "slope": slope,
    }


def solve(opt):
    opt.solver(
        "ipopt",
        {"expand": False, "print_time": False},
        {
            "sb": "yes",
            "print_level": 0,
            "tol": 1e-5,
            "acceptable_tol": 1e-4,
            "max_iter": 90,
            "mu_strategy": "adaptive",
        },
    )
    return opt.solve()
