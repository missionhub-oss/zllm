import argparse
import hashlib
from pathlib import Path

import casadi as c
import numpy as np

from .dynamics import check_dynamics, mechanism
from .export import samples, write_table
from .transition import rest


def solve():
    model = mechanism()
    # Start and finish in the same stance as the walking profile.
    step, w, height = 0.331, 0.046, 0.085
    still, forces, torque = rest(model, w)
    stop = still.copy()
    stop[0] += step
    dt = 9 * 0.004
    prep, span, overlap = 14, 21, 6
    a = prep
    b = a + span
    f = b + overlap
    d = f + span
    last = d + prep
    at = np.arange(1, last)
    n = len(at)
    qstart = np.tile(still[:, None], (1, n))

    def ease(t):
        t = np.clip(t, 0, 1)
        return t**3 * (10 + t * (-15 + 6 * t))

    center = (b + f) / 2
    qstart[0] = step * ease(0.5 + (at - center) / (1.78 * span + overlap))
    amp = np.sin(np.pi * at / last) ** 2
    qstart[4] = 0.035 + amp * 0.09
    swing = [(f, d), (a, b)]
    x = []
    z = []
    for u, v in swing:
        phase = (at - u) / (v - u)
        x.append(step * ease((phase - 0.1) / 0.8))
        z.append(height * ease(phase / 0.31) * ease((1 - phase) / 0.31))
    qstart[1] = (
        ease(at / (prep + 3))
        - 2 * ease(0.5 + (at - center) / (span * 0.72 + overlap))
        + ease(1 - (last - at) / (prep + 3))
    ) * 0.045
    h = np.full(n, still[2])
    for k in range(2):
        h = np.minimum(h, 0.10 + z[k] + np.sqrt(0.309**2 - (x[k] - qstart[0]) ** 2) - 0.003)
    qstart[2] = h
    for k in range(2):
        j = 6 + 6 * k
        dx = x[k] - qstart[0]
        dz = h - 0.10 - z[k]
        ke = np.arccos(
            np.clip((dx**2 + dz**2 - 0.15**2 - 0.16**2) / (0.30 * 0.16), -0.98, 0.999)
        )
        hi = np.arctan2(-dx, dz) - np.arctan2(0.16 * np.sin(ke), 0.15 + 0.16 * np.cos(ke))
        qstart[j : j + 2] -= qstart[1] * 2
        qstart[j + 2] = hi - qstart[4]
        qstart[j + 3] = ke
        qstart[j + 4] = -ke - hi
        qstart[j + 5] += qstart[1] * 3
    load = 0.5 + 0.5 * ease(at / a) - ease((at - b) / overlap) + 0.5 * ease((at - d) / prep)
    ui = np.tile(forces[:, None], (1, n))
    ui[:6] *= load * 2
    ui[6:] *= (1 - load) * 2
    opt = c.Opti()

    def var(guess, sizes):
        t = opt.variable(len(sizes), n)
        opt.set_initial(t, guess / np.array(sizes)[:, None])
        return t * c.repmat(c.DM(sizes), 1, n)

    scale = (
        [0.25, 0.08, 0.4, 0.15, 0.16, 0.18] + [0.2, 0.2, 0.5, 0.8, 0.34, 0.19] * 2 + [0.4, 0.4]
    )
    q = var(qstart, scale)
    u = var(ui, [38, 35, 160, 4, 11, 3] * 2)
    Q = c.horzcat(still, still, q, stop, stop)
    U = c.horzcat(forces, u, forces)
    centers = np.tile(np.array([0.036, w, 0.0, 0.036, -w, 0.0])[:, None], (1, n))
    centers[0] += x[0]
    centers[3] += x[1]

    def diff(m):
        return (m[:, 1:] - m[:, :-1]) / dt

    V = (Q[:, 2:] - Q[:, :-2]) / (2 * dt)
    A = diff(diff(Q))
    effort, left, right = model.map(n)(q, V[:, 1:-1], A[:, 1:-1], u, c.DM(centers))
    opt.subject_to(effort[:6, :] / c.repmat(c.DM([160, 160, 160, 15, 15, 15]), 1, n) == 0)
    tau = opt.variable(14, n) * 14
    opt.subject_to((tau - effort[6:, :]) / 15 == 0)
    T = c.horzcat(torque[6:], tau, torque[6:])

    def avg(x):
        return c.sumsqr(x) / x.numel()

    cost = []

    def loss(y, k=1):
        cost.append(avg(y) * k)

    def bound(y, lo, hi):
        opt.subject_to(opt.bounded(lo, y, hi))

    loss((q - c.DM(qstart)) / c.repmat(c.DM(scale), 1, n), 0.6)
    loss((q[0, :] - c.DM(qstart[0]).T) / 0.055, 0.18)
    loss((q[2, :] - 0.394) / 0.035, 0.5)
    loss((q[4, :] - 0.058) / 0.085, 0.24)
    loss(q[3, :] / 0.125, 0.27)
    loss(q[5, :] / 0.14, 0.22)
    loss(A[:, [0, -1]], 0.05)
    loss(A[:3, :] / 2.2, 0.18)
    loss(A[3:6, :] / 7.0, 0.3)
    loss(A[6:, :] / 34, 0.25)
    loss(diff(A[6:, :]) / 530, 0.26)
    loss(diff(A[:6, :]) / 70, 0.25)
    loss(V[6:, :] / 4.5, 0.12)
    loss(tau / 10, 0.24)
    loss(diff(T) / 155, 0.18)
    loss(diff(diff(T)) / 2100, 0.13)
    loss(diff(U[2::6, :]) / 650, 0.33)
    loss(diff(diff(U[2::6, :])) / 9900, 0.18)
    loss(diff(U[[0, 1, 6, 7], :]) / 290, 0.15)
    loss(diff(U[[3, 4, 5, 9, 10, 11], :]) / 115, 0.14)
    loss((u[2::6, :] - c.DM(ui[2::6, :])) / 45, 0.28)
    bound(q[2, :], 0.315, 0.44)
    bound(q[3, :], -0.16, 0.16)
    bound(q[4, :], -0.026, 0.29)
    bound(q[5, :], -0.26, 0.26)
    bound(q[18:, :], -0.43, 0.84)
    for k, leg in enumerate((left, right)):
        pre, post = swing[k]
        grounded = np.flatnonzero((at <= pre) | (at >= post))
        airborne = np.flatnonzero((at > pre) & (at < post))
        W = u[6 * k : 6 * k + 6, :]
        opt.subject_to(W[:, np.flatnonzero((at >= pre) & (at <= post))] == 0)
        opt.subject_to(
            (leg[:3, grounded] - c.DM(centers[k * 3 : k * 3 + 3, grounded])) / 0.1 == 0
        )
        opt.subject_to(leg[[4, 5, 8], grounded] == 0)
        opt.subject_to(leg[3, :] > 0.88)
        opt.subject_to(leg[7, :] > 0.88)
        H = leg[2, airborne]
        progress = (at[airborne] - pre) / (post - pre)
        minz = height * ease(progress / 0.31) * ease((1 - progress) / 0.31)
        # Constrain all four sole corners throughout the swing.
        for sx in (-1, 1):
            for sy in (-1, 1):
                opt.subject_to(
                    H + sx * 0.11 * leg[5, airborne] + sy * 0.036 * leg[8, airborne]
                    >= c.DM(minz * 0.9).T
                )
        opt.subject_to(
            leg[0, np.flatnonzero((at > pre) & (at <= pre + round(0.21 * span)))] <= 0.045
        )
        opt.subject_to(
            leg[0, np.flatnonzero((at < post) & (at >= post - round(0.21 * span)))]
            >= step + 0.018
        )
        for sx in (-1, 1):
            opt.subject_to(
                (1 - 2 * k) * (leg[1, airborne] + sx * 0.11 * leg[4, airborne]) > 0.043
            )
        loss((H - c.DM(z[k][airborne]).T) / 0.032, 0.35)
        loss((leg[0, :] - 0.036 - c.DM(x[k]).T) / 0.043, 0.22)
        loss((leg[1, :] - w * (1 - 2 * k)) / 0.022, 0.18)
        loss(leg[[4, 5, 8], :] / 0.18, 0.13)
        j = 6 + 6 * k
        bound(q[j : j + 2, :], -0.51, 0.53)
        bound(q[j + 2, :], -1.63, 0.7)
        bound(q[j + 3, :], 0.069, 2.08)
        bound(q[j + 4, :], -0.738, 0.74)
        bound(q[j + 5, :], -0.233, 0.233)
        bound(tau[j - 6 : j, :], -17.0, 17.0)
        supply = V[j : j + 6, 1:-1] * c.repmat(c.DM([0.919] * 4 + [1.176] * 2), 1, n) + tau[
            j - 6 : j, :
        ] * c.repmat(c.DM([0.152] * 4 + [0.382] * 2), 1, n)
        bound(supply, -10.45, 10.45)
        bound(diff(Q[j : j + 6, :]), -9.0, 9.0)
        active = np.flatnonzero((at < pre) | (at > post))
        pressure = W[2, active]
        bound(pressure, 0.1, 255.0)
        for znum, mu in [(0, 0.36), (1, 0.34), (3, 0.028), (4, 0.089), (5, 0.022)]:
            for sign in (1, -1):
                opt.subject_to((sign * W[znum, active] - mu * pressure) / (mu * 160) <= 0)
            loss(W[znum, active] / (mu * 150), 0.08)
        loss(c.fmax(0, (c.sqrt(c.sum1(W[:2, :] ** 2) + 1e-8) - 0.16 * W[2, :]) / 11), 0.15)
    obj = sum(cost)
    opt.minimize(obj)
    opt.solver(
        "ipopt",
        {"print_time": False},
        {
            "print_level": 0,
            "sb": "yes",
            "max_iter": 90,
            "tol": 1e-5,
            "acceptable_tol": 1e-4,
            "mu_strategy": "adaptive",
        },
    )
    result = opt.solve()
    return {
        "q": result.value(Q[:, 1:-1]),
        "u": result.value(U),
        "tau": result.value(T),
        "residual": result.value(effort[:6, :]),
        "cost": result.value(obj),
        "step": step,
        "dt": dt,
        "height": height,
        "width": w,
    }


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    check_dynamics()
    result = solve()
    residual = float(np.max(np.abs(result["residual"])))
    if not np.isfinite(residual) or residual > 0.001:
        raise ValueError("Unresolved base force or moment")
    source = out / "hurdle.npz"
    np.savez_compressed(source, **result)
    target = out / "hurdle.csv"
    write_table(["step"], [samples(source, True, 77)], target)
    print(f"step    objective {result['cost']:.6f}    residual {residual:.3g}")
    print("SHA256", hashlib.sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solve the hurdle crossing with IPOPT")
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out.resolve())
