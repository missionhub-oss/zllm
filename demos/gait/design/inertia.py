from pathlib import Path

import mujoco as mj
import numpy as np


def generate(model, header):
    m = mj.MjModel.from_xml_path(str(model))
    d = mj.MjData(m)
    d.qpos[:3] = 0
    mj.mj_forward(m, d)
    links = {0: []}
    owner = {0: 0}
    for i in range(1, m.nbody):
        j = m.body_jntadr[i]
        if j >= 0:
            owner[i] = int(j)
            links[int(j)] = []
        else:
            owner[i] = owner[m.body_parentid[i]]
        links[owner[i]].append(i)

    def emit(z):
        if np.ndim(z) == 0:
            return f"{z:.13g}"
        return "{" + ", ".join(emit(x) for x in z) + "}"

    with Path(header).open("w") as f:
        print("static const struct inertial links[] = {", file=f)
        for jj in range(23):
            j = 0 if jj == 0 else ((jj + 9) % 22) + 1
            parts = links[j]
            mass = sum(m.body_mass[i] for i in parts)
            c = sum(d.xipos[i] * m.body_mass[i] for i in parts) / mass
            S = np.zeros((3, 3))
            for i in parts:
                rot = d.ximat[i].reshape(3, 3)
                S += rot @ np.diag(0.5 * m.body_inertia[i].sum() - m.body_inertia[i]) @ rot.T
                S += m.body_mass[i] * np.outer(d.xipos[i] - c, d.xipos[i] - c)
            parent = jj - 1 if jj not in (0, 1, 7, 13, 18) else 0
            z = [
                parent,
                mass,
                m.dof_armature[m.jnt_dofadr[j]],
                d.xanchor[j],
                d.xaxis[j],
                c,
                S[0],
                S[1],
                S[2],
            ]
            print("    {" + ", ".join(emit(a) for a in z) + "},", file=f)
        print("};", file=f)
        print(f"static const double mass = {m.body_subtreemass[1]:.13g};", file=f)
