import mujoco as mj
import numpy as np

from build import CONFIG
from simulation.sensors import DT_NS

TRACK_FEATURES = ("gravel_stone", "gravel_free", "obstacles_log", "obstacles_sill")
FEATURES = (*TRACK_FEATURES, "hurdle")


def flight_events(support, clock_ns):
    # Count uninterrupted flight only on transfer to the opposite foot.
    airborne = support == 0
    edges = np.flatnonzero(np.diff(np.r_[False, airborne, False].astype(np.int8)))
    events = np.zeros(len(clock_ns))
    threshold = CONFIG["running"]["min_flight_ms"] * 1_000_000
    for start, stop in edges.reshape(-1, 2):
        if start == 0 or stop == len(support) or (stop - start) * DT_NS < threshold:
            continue
        before, after = int(support[start - 1]), int(support[stop])
        if (before, after) not in ((1, 2), (2, 1)):
            continue
        # Signed duration records the landing side. Positive means left.
        index = np.searchsorted(clock_ns, (stop + 1) * DT_NS)
        events[index] = (1 if after == 1 else -1) * (stop - start) * DT_NS / 1e6
    return events


class GroundLog:
    def __init__(self, model, data, terrain, n):
        self.model, self.data = model, data
        self.ground = {}
        features = {}
        self.feet = {model.geom(s + "_foot").id: i for i, s in enumerate(("left", "right"))}
        for i in range(model.ngeom):
            name = model.geom(i).name
            section = terrain.index(name)
            if section is not None:
                self.ground[i] = section
                for j, feature in enumerate(FEATURES):
                    if name.startswith("floor_" + feature):
                        features[i] = 1 << j
        self.codes = np.zeros((model.ngeom, model.ngeom), np.uint8)
        self.regions = np.zeros_like(self.codes)
        for gid in self.ground:
            for other in range(model.ngeom):
                if other not in self.ground:
                    flag = 1 << self.feet[other] if other in self.feet else 4
                    wall = "bollard" in model.geom(gid).name
                    if wall:
                        flag |= 4
                    self.codes[gid, other] = self.codes[other, gid] = flag | (
                        features.get(gid, 0) << 3
                    )
                    body = model.body(model.geom_bodyid[other]).name
                    if other in self.feet:
                        area = 16
                    elif body == "head":
                        area = 1
                    elif body == "base":
                        area = 2
                    elif body.startswith("arm_"):
                        area = 4
                    else:
                        area = 8
                    self.regions[gid, other] = self.regions[other, gid] = area | (
                        32 if wall else 0
                    )
        self.raw = np.empty(n * 8 + 64, np.uint8)
        self.raw_regions = np.empty_like(self.raw)
        self.head_force = np.zeros(len(self.raw))
        self.force = np.empty(6)
        self.velocity = np.empty(6)
        self.stats = np.zeros((n, 2, 3))
        self.sections = np.zeros((n, 2, len(terrain.names)), bool)
        self.count = 0

    def sample(self):
        pairs = self.data.contact.geom
        self.raw[self.count] = np.bitwise_or.reduce(self.codes[pairs[:, 0], pairs[:, 1]])
        parts = self.regions[pairs[:, 0], pairs[:, 1]]
        self.raw_regions[self.count] = np.bitwise_or.reduce(parts)
        if self.raw_regions[self.count] & 1:
            for j in np.flatnonzero(parts & 1):
                mj.mj_contactForce(self.model, self.data, j, self.force)
                self.head_force[self.count] += self.force[0]
        self.count += 1

    def point_speed(self, gid, point):
        if not self.model.geom_bodyid[gid]:
            return 0
        mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_GEOM, gid, self.velocity, 0)
        lever = point - self.data.geom_xpos[gid]
        return self.velocity[3:] + np.cross(self.velocity[:3], lever)

    def measure(self, i):
        # Force weighted tangential slip at the actual contact points.
        for j, pair in enumerate(self.data.contact.geom):
            a, b = map(int, pair)
            floor, sole = (a, b) if a in self.ground else (b, a)
            if sole not in self.feet or floor not in self.ground:
                continue
            side = self.feet[sole]
            self.sections[i, side, self.ground[floor]] = True
            c = self.data.contact[j]
            mj.mj_contactForce(self.model, self.data, j, self.force)
            if self.force[0] <= 0:
                continue
            v = self.point_speed(sole, c.pos) - self.point_speed(floor, c.pos)
            speed = np.linalg.norm(c.frame.reshape(3, 3)[1:] @ v)
            self.stats[i, side] += self.force[0] * np.array([1, c.friction[0], speed])

    def finish(self, trace):
        ticks = trace["clock_ns"]
        raw = self.raw[: self.count]
        offsets = (trace["sample_ns"] // DT_NS).astype(int)
        flags = np.bitwise_or.reduceat(raw, offsets)
        trace["nonfoot_contact"] = (flags & 4) != 0
        trace["flight_ms"] = flight_events(raw & 7, ticks)
        trace["ground_contacts"] = self.sections[: len(ticks)]
        trace["contacts"] = trace["ground_contacts"].any(axis=2)
        trace["feature_contacts"] = flags >> 3
        raw_regions = self.raw_regions[: self.count]
        trace["body_contact_count"] = np.column_stack(
            [
                np.add.reduceat(((raw_regions >> bit) & 1).astype(np.int16), offsets)
                for bit in range(5)
            ]
        )
        trace["wall_contact_count"] = np.add.reduceat(
            (raw_regions >> 5).astype(np.int16), offsets
        )
        force = self.head_force[: self.count]
        trace["head_force_n"] = np.maximum.reduceat(force, offsets)
        trace["head_impulse_ns"] = np.add.reduceat(force, offsets) * (DT_NS * 1e-9)
        normal, friction, speed = self.stats[: len(ticks)].transpose(2, 0, 1)
        trace["normal_n"] = normal
        trace["friction"] = friction / np.where(normal > 0, normal, 1.0)
        trace["slip_m_s"] = speed / np.where(normal > 0, normal, 1.0)
        return raw
