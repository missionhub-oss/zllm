import casadi as c
import numpy as np
from scipy.optimize import least_squares

from .dynamics import mechanism
from .periodic import solve


def rest(model, width):
    q = np.zeros(20)
    q[2] = 0.40895
    q[4] = 0.035
    q[18:] = -0.035
    q[6:18] = [0, 0, -0.126, 0.175, -0.084, 0] * 2
    nav = np.array([0.036, width, 0, 0.036, -width, 0])

    def output(x):
        w = q.copy()
        w[6:18] = x
        _, left, right = model(w, np.zeros(20), np.zeros(20), np.zeros(12), nav)
        return np.r_[
            np.array(left).ravel() - np.r_[nav[:3], np.eye(3).ravel()],
            np.array(right).ravel() - np.r_[nav[3:], np.eye(3).ravel()],
        ]

    ans = least_squares(output, q[6:18], gtol=1e-13)
    if not ans.success or np.abs(ans.fun).max() >= 1e-5 or np.min(ans.x[[3, 9]]) <= 0:
        raise ValueError("Standing pose could not reach both soles")
    q[6:18] = ans.x
    z = np.zeros(20)

    def res(w):
        return model(q, z, z, w, nav)[0].full().ravel()

    grav = res(np.zeros(12))[:6]
    matrix = np.stack([grav - res(w)[:6] for w in np.eye(12)], axis=1)
    wrench = np.linalg.lstsq(matrix, grav, rcond=None)[0]
    return q, wrench, res(wrench)


def solve_transition(profile, seed, launch):
    w = float(profile["width"])
    t = float(profile["cycle"])
    step = float(profile["step"])
    m = profile["u"].shape[1]
    dt = t / (2 * m)
    k = round(m * 0.58)
    start_id = -k if launch else 0
    end_id = m if launch else m + k
    at = np.arange(start_id + 1, end_id)
    sz = len(at)
    ds = round((profile["take"] - 0.5) * 2 * m)
    heel = round(profile["heel"] * 2 * m)
    toe = round(profile["toe"] * 2 * m)
    model = mechanism()
    still, wrench, tstill = rest(model, w)
    qs = profile["full"].copy()
    u = profile["u"]
    tqs = profile["effort"]
    refl = np.r_[1, -1, 1, -1, 1, -1]

    def flip(x):
        return np.r_[x[6:12] * refl, x[:6] * refl]

    # The terminal effort is a smoothing prior only. The stride compiler replaces
    # the last launch knot with the first mirrored stance sample.
    u1 = flip(u[:, 0])
    t1 = np.r_[tqs[:6, 0], flip(tqs[6:18, 0]), tqs[[19, 18], 0]]
    zero_left = still if launch else qs[:, 0]
    zero_right = qs[:, m] if launch else still
    force_left = wrench if launch else u[:, 0]
    force_right = u1 if launch else wrench
    torque_left = tstill if launch else tqs[:, 0]
    torque_right = t1 if launch else tstill
    pre = still if launch else qs[:, -1].copy()
    if not launch:
        pre[0] -= 2 * step
    post = qs[:, m + 1] if launch else still
    prefix = "start" if launch else "end"
    init = seed[prefix + "_q"][:, 1:-1]
    uu = seed[prefix + "_u"][:, 1:-1]
    opt = c.Opti()
    sp = c.DM(
        [0.15, 0.04, 0.4, 0.12, 0.08, 0.12]
        + [0.16, 0.16, 0.42, 0.66, 0.23, 0.15] * 2
        + [0.2, 0.2]
    )
    fs = c.DM([38, 31, 160, 4, 13, 3] * 2)

    def scale_var(scale, guess):
        h = opt.variable(len(guess), sz)
        opt.set_initial(h, guess / np.array(scale))
        return c.repmat(scale, 1, sz) * h

    q0 = scale_var(sp, init)
    f = scale_var(fs, uu)
    qp = c.horzcat(pre, zero_left, q0, zero_right, post)
    up = c.horzcat(force_left, f, force_right)
    anchor = np.r_[0.036, w, 0, 0.036 if launch else 0.036 - step, -w, 0]
    points = np.tile(anchor[:, None], (1, sz))
    if not launch:
        points[3, at >= m] = 0.036
    q = qp[:, 1:-1]

    def diff(z):
        return (z[:, 1:] - z[:, :-1]) / dt

    vel = (qp[:, 2:] - qp[:, :-2]) / (2 * dt)
    acc = diff(diff(qp))
    effort, lf, rf = model.map(sz)(q0, vel[:, 1:-1], acc[:, 1:-1], f, c.DM(points))
    opt.subject_to(effort[:6, :] / c.repmat(c.DM([155, 155, 155, 15, 15, 15]), 1, sz) == 0)
    tau = opt.variable(14, sz) * 15.0
    opt.subject_to((tau - effort[6:, :]) / 15 == 0)
    opt.set_initial(tau, seed[prefix + "_tau"][:, 1:-1])
    tp = c.horzcat(torque_left[6:], tau, torque_right[6:])

    def avg(val):
        return c.sumsqr(val) / val.numel()

    def positive(a):
        return c.fmax(a, 0)

    costs = []

    def loss(z, cost=1):
        costs.append(cost * avg(z))

    def bound(z, lo, hi):
        opt.subject_to(opt.bounded(lo, z, hi))

    loss(
        acc[:, [0, -1]]
        - c.DM(
            np.stack(
                [
                    np.zeros(20) if launch else (qs[:, 1] - 2 * zero_left + pre) / dt**2,
                    (qs[:, m - 1] - 2 * zero_right + post) / dt**2 if launch else np.zeros(20),
                ],
                axis=1,
            )
        ),
        0.012,
    )
    loss((q0[2, :] - 0.405) / 0.017, 0.5)
    loss((q0[4, :] - 0.035) / 0.05, 0.6)
    loss((q0[3, :]) / 0.125, 0.5)
    loss((q0[5, :]) / 0.15, 0.3)
    loss(vel[3:6, :] / 1.8, 0.21)
    loss(acc[3:6, :] / 10.0, 0.31)
    loss(acc[:3, :] / 3.0, 0.29)
    loss(diff(acc[:6, :]) / 230.0, 0.2)
    loss(acc[6:, :] / 80.0, 0.3)
    loss(diff(acc[6:, :]) / 2100.0, 0.31)
    loss(vel[6:, :] / 6.0, 0.32)
    loss((q0 - c.DM(init)) / c.repmat(sp, 1, sz), 0.72)
    loss((q0[18:, :] - c.DM(init[18:, :])) / 0.12, 1.15)
    loss(acc[18:, :] / 34, 0.28)
    loss(tau / 8.0, 0.33)
    loss(diff(tp) / 350.0, 0.28)
    loss(diff(diff(tp)) / 12000.0, 0.07)
    loss(diff(up[2::6, :]) / 1700.0, 0.37)
    loss(diff(diff(up[2::6, :])) / 57000.0, 0.20)
    loss(diff(up[[0, 1, 6, 7], :]) / 620.0, 0.26)
    loss(diff(up[[3, 4, 5, 9, 10, 11], :]) / 210.0, 0.15)
    loss((f[2::6, :] - c.DM(uu[2::6, :])) / 60.0, 0.34)
    bound(q0[3, :], -0.18, 0.18)
    bound(q0[2, :], 0.367, 0.446)
    bound(q0[4, :], -0.025, 0.125)
    bound(q0[5, :], -0.21, 0.21)
    for ix, pose in enumerate([lf, rf]):
        j = ix * 6
        b = j + 6
        bound(q0[b + 3, :], 0.078, 1.39)
        bound(q0[b + 4, :], -0.55, 0.53)
        bound(q0[b + 5, :], -0.239, 0.239)
        bound(q0[b : b + 2, :], -0.50, 0.50)
        bound(q0[b + 2, :], -0.91, 0.75)
        loss(positive((c.fabs(tau[j : j + 6, :]) - 14) / 2.5), 0.52)
        bound(tau[j : j + 6, :], -19.5, 19.5)
        motors = c.DM([0.919] * 4 + [1.176] * 2)
        volts = vel[b : b + 6, 1:-1] * c.repmat(motors, 1, sz) + tau[j : j + 6, :] * c.repmat(
            c.DM([0.152] * 4 + [0.382] * 2), 1, sz
        )
        loss(positive((c.fabs(volts) - 10) / 1.2), 0.75)
        bound(volts, -12.5, 12.5)
        if ix == 0:
            edge = np.where(at > toe, 0.11, 0.0) if launch else np.where(at < heel, -0.11, 0.0)
            floor = np.ones(sz, bool)
        else:
            edge = np.where(at >= -round(0.13 * m) if launch else at <= ds, 0.11, 0.0)
            if not launch:
                edge = np.where((at >= m) & (at < m + heel), -0.11, edge)
            floor = (at <= ds) | ((at >= m) & (not launch))
            air = np.flatnonzero(~floor)
            if len(air):
                opt.subject_to(f[j : j + 6, air] == 0)
                progress = (at[air] - ds) / (m - ds)
                hmin = 0.015 * np.minimum(1, np.sin(np.pi * progress) ** 1.3 * 1.12)
                for i in (-1.0, 1.0):
                    for k0 in (-1.0, 1.0):
                        zc = pose[2, air] + i * 0.11 * pose[5, air] + k0 * 0.036 * pose[8, air]
                        opt.subject_to(zc >= c.DM(hmin).T)
                loss((pose[1, air] + w) / 0.044, 0.3)
                loss(pose[6, air] / 0.19, 0.17)
                loss(pose[8, air] / 0.16, 0.14)
                bound(pose[1, air], -0.17, -0.025)
                for shift in (-0.11, 0.11):
                    opt.subject_to(pose[1, air] + shift * pose[4, air] <= -0.005)
                for xx in (-0.11, 0.11):
                    for zh in (0, 0.04):
                        inner = (
                            pose[1, air]
                            + xx * pose[4, air]
                            + 0.036 * pose[7, air]
                            + zh * pose[10, air]
                        )
                        opt.subject_to(inner <= -0.006)
        idx = np.flatnonzero(floor)
        lever = c.DM(edge[idx]).T
        pos = pose[:3, idx]
        opt.subject_to(pose[6, idx] == 0)
        opt.subject_to(pose[8, idx] == 0)
        opt.subject_to(pose[7, idx] >= 0.95)
        opt.subject_to(
            (
                pos
                - c.DM(points[ix * 3 : ix * 3 + 3, idx])
                + (pose[3:6, idx] - c.repmat(c.DM([1, 0, 0]), 1, len(idx)))
                * c.repmat(lever, 3, 1)
            )
            / 0.1
            == 0
        )
        flat = np.flatnonzero(floor & (edge == 0))
        toehinge = np.flatnonzero(floor & (edge > 0))
        heelhinge = np.flatnonzero(floor & (edge < 0))
        if len(flat):
            opt.subject_to(pose[5, flat] == 0)
        if len(toehinge):
            opt.subject_to(pose[5, toehinge] <= 0)
        if len(heelhinge):
            opt.subject_to(pose[5, heelhinge] >= 0)
        if ix == 1:
            trans = np.flatnonzero((at == ds) | ((at == m) & (not launch)))
            opt.subject_to(f[j : j + 6, trans] == 0)
            active = np.setdiff1d(idx, trans)
        else:
            active = idx
        R = f[j : j + 6, :]
        bound(R[2, active], 0, 290.0)
        hinge = np.intersect1d(active, np.flatnonzero(edge))
        if len(hinge):
            lev = c.DM(edge[hinge]).T
            opt.subject_to((R[4, hinge] + lev * R[2, hinge]) / 14 == 0)
            spin = R[5, hinge] - lev * R[1, hinge]
            for s in (-1.0, 1.0):
                opt.subject_to((s * spin - 0.009 * R[2, hinge]) / 2 <= 0)
        for s in (-1.0, 1.0):
            for y, mu in [(0, 0.46), (1, 0.4), (3, 0.031)]:
                opt.subject_to((s * R[y, active] - mu * R[2, active]) / (160 * mu) <= 0)
            if len(flat):
                opt.subject_to((s * R[4, flat] - 0.102 * R[2, flat]) / 14 <= 0)
                opt.subject_to((s * R[5, flat] - 0.029 * R[2, flat]) / 4 <= 0)
        loss(positive((c.sqrt(c.sum1(R[:2, :] ** 2) + 1e-10) - 0.18 * R[2, :]) / 10), 0.48)
        loss(positive((c.fabs(R[3, :]) - 0.022 * R[2, :]) / 1.75), 0.5)
        loss(positive((c.fabs(R[4, :]) - 0.071 * R[2, :]) / 5), 0.48)
    obj = sum(costs)
    opt.minimize(obj)
    sol = solve(opt)
    outputs = {
        "q": q,
        "v": vel,
        "u": up,
        "tau": tp,
        "cost": obj,
        "residual": effort[:6, :],
        "L": lf,
        "R": rf,
    }
    return {name: sol.value(a) for name, a in outputs.items()}
