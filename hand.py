"""A hand made of scan lines, ready to use: copy this next to scene.py and make subject.py one line, `from hand import THING`.

Poses: two (two fingers up, a small light on each), reach, recoil, spread, closed, flick, press, fired, shaken. Add more to POSES as joint angles.

Units are centimeters. y runs up the fingers, x toward the thumb, z out of the palm.
"""
import numpy as np
from kit import F, unit

RAD = np.pi / 180

#            knuckle            bone lengths      radius at knuckle, joint, joint, tip   how far it curves toward the middle finger
FINGERS = {
    "index":  ((2.75, 8.8, .05), (4.0, 2.35, 1.75), (1.08, .98, .87, .76), -3.),
    "middle": ((.75, 9.2, .20),  (4.4, 2.75, 1.85), (1.10, 1.0, .89, .78), -.8),
    "ring":   ((-1.25, 8.7, .10), (4.0, 2.5, 1.8), (1.03, .94, .84, .73), 2.5),
    "pinky":  ((-3.05, 7.7, -.1), (3.2, 1.8, 1.55), (.92, .82, .74, .64), 4.),
}
THUMB = ((2.1, 2.2, .8), (4.3, 3.2, 2.3), (1.45, 1.22, 1.10, .92))
NAMES = ["thumb"] + list(FINGERS)

# Joint angles in degrees. Fingers: knuckle bend, sideways spread, middle joint, end joint.
# Thumb: swing out, lift off the palm, twist of the bending axis, middle joint, end joint.
# orb: how big the two small lights are, and where they float (0 = above the two fingertips, 1 = where thumb and finger meet).
POSES = {
    "two": dict(index=(7, 13, 15, 10), middle=(3, -6, 10, 7), ring=(80, -2, 100, 50), pinky=(78, -5, 94, 46), thumb=(26, 52, 40, 40, 30), orb=(1, 0)),
    "reach": dict(index=(22, 7, 26, 18), middle=(12, -13, 20, 13), ring=(84, -3, 102, 52), pinky=(82, -8, 98, 48), thumb=(26, 52, 40, 40, 30), orb=(1, 0)),
    "recoil": dict(index=(-9, 19, 10, 5), middle=(-7, 2, 5, 3), ring=(72, -2, 92, 44), pinky=(70, -4, 86, 40), thumb=(26, 52, 40, 40, 30), orb=(1, 0)),
    "spread": dict(index=(3, 25, 8, 6), middle=(1, -17, 7, 5), ring=(74, -2, 94, 46), pinky=(70, -6, 88, 42), thumb=(26, 52, 40, 40, 30), orb=(1, 0)),
    "closed": dict(index=(20, 2, 20, 12), middle=(15, 4, 22, 14), ring=(88, -3, 104, 54), pinky=(86, -7, 100, 50), thumb=(26, 52, 40, 40, 30), orb=(1, 0)),
    "flick": dict(index=(44, 5, 54, 26), middle=(60, 1, 52, 26), ring=(72, -3, 88, 44), pinky=(70, -9, 82, 40), thumb=(30, 48, 90, 12, 8), orb=(.12, 1)),
    "press": dict(index=(54, 3, 66, 34), middle=(66, 1, 60, 32), ring=(80, -3, 98, 50), pinky=(80, -7, 94, 48), thumb=(30, 48, 90, 12, 8), orb=(.12, 1)),
    "fired": dict(index=(16, 10, 26, 15), middle=(-4, 0, 9, 5), ring=(40, -5, 52, 28), pinky=(46, -13, 50, 26), thumb=(44, 26, 74, 8, 4), orb=(0, 1)),
    "shaken": dict(index=(7, 14, 20, 11), middle=(-10, 2, 5, 3), ring=(31, -8, 45, 24), pinky=(35, -19, 43, 22), thumb=(48, 22, 74, 4, 0), orb=(0, 1)),
}


def turn(v, axis, a):
    """Rotates v around an axis (Rodrigues)."""
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * np.dot(axis, v) * (1 - np.cos(a))


def bones(pose):
    """The 21 joints: wrist, then four per digit, plus the sideways axis of every digit."""
    joints, side = [np.zeros(3)], {}
    base, lens, _ = THUMB
    out, lift, twist, a, b = np.array(pose["thumb"]) * RAD
    d = np.array([np.sin(out) * np.cos(lift), np.cos(out) * np.cos(lift), np.sin(lift)])
    n = unit(np.cross(d, [0, 0, 1.]))
    n = turn(n, d, twist)
    p = np.array(base)
    joints.append(p)
    for l, bend in zip(lens, (0, a, b)):
        d = turn(d, n, bend)
        p = p + d * l
        joints.append(p)
    side["thumb"] = n
    for name, (base, lens, _, curve) in FINGERS.items():
        a, s, b, c = np.array(pose[name]) * RAD
        p, th = np.array(base), 0.
        joints.append(p)
        for l, bend in zip(lens, (a, b, c)):
            th += bend
            s += curve * RAD
            p = p + l * np.array([np.sin(s) * np.cos(th), np.cos(s) * np.cos(th), np.sin(th)])
            joints.append(p)
        s -= 2 * curve * RAD
        side[name] = np.array([np.cos(s), -np.sin(s), 0])
    return np.array(joints), side


def solve_thumb(pose, spot, comfort, face=0., stiff=.02):
    """Bends the thumb until its tip reaches a spot. comfort = the angles it would rather have."""
    rng, best = np.random.default_rng(3), np.array(comfort, float)

    def miss(th):
        j, _ = bones({**pose, "thumb": th})
        strain = np.sum(((np.asarray(th) - comfort) / np.array([30, 30, 40, 25, 25])) ** 2)
        along = unit(j[4] - j[3]) @ unit(j[12] - j[11])          # for a snap, both tips point the same way
        return max(np.linalg.norm(j[4] - spot(j)) - .02, 0) ** 2 + face * (1 - along) + stiff * strain + .02 * max(best_bend(th) - 62, 0)

    best_bend = lambda th: max(th[3], th[4] * 1.5)                  # a thumb only bends so far
    e, step = miss(best), 14.
    for _ in range(5000):
        c = best + rng.normal(0, step, 5) * (rng.random(5) < .5)
        m = miss(c)
        if m < e:
            best, e = c, m
        step = max(.3, step * .9992)
    return {**pose, "thumb": tuple(best)}


def pad(j):
    """Where the thumb tip rests when it presses on the middle fingertip."""
    away = unit(j[2] * .5 + j[3] * .5 - j[12])
    return j[12] + away * (THUMB[2][3] + FINGERS["middle"][2][3]) * .93


def over(j):
    """Across the front of the curled ring finger, the way a hand holds up two fingers."""
    return j[14] * .3 + j[15] * .7 + np.array([-.35, .15, 1.65])


for p in ("two", "reach", "recoil", "spread", "closed"):
    POSES[p] = solve_thumb(POSES[p], over, (22, 50, 100, 38, 22))
for p in ("flick", "press"):
    POSES[p] = solve_thumb(POSES[p], pad, (34, 50, 90, 14, 10), .25)


def mix(a, b, t):
    a, b = (POSES[p] if isinstance(p, str) else p for p in (a, b))
    return {k: tuple(np.array(a[k], float) * (1 - t) + np.array(b[k], float) * t) for k in a}


# ---------------------------------------------------------------- skin

SIDE = np.array([[0, 0, 0]] + [[1., 0, 0]] * 4)          # roughly sideways, to tell the inside of a finger from its back


def cone(p, a, b, ra, rb):
    """Distance to a limb that goes from a (radius ra) to b (radius rb)."""
    ab = (b - a).astype(F)
    t = np.clip(((p - a.astype(F)) @ ab) / float(ab @ ab), 0, 1)
    return np.linalg.norm(p - a.astype(F) - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)


def blend(ds, k):
    ds = np.stack(ds)
    m = ds.min(0)
    return m - k * np.log(np.exp(-(ds - m) / k).sum(0))


def palm(p, j):
    v = lambda *c: np.array(c, float)
    d = [cone(p, v(-1.2 + .9 * i, .6, -.1), np.array(FINGERS[n][0]) - v(0, .5, .1), 1.15, r) for i, (n, r) in enumerate((("pinky", .92), ("ring", 1.02), ("middle", 1.1), ("index", 1.06)))]
    d += [cone(p, v(-2.0, 1.6, .55), v(-2.75, 5.6, .45), 1.05, .85)]                      # heel of the hand
    d += [cone(p, np.array(j[1]) - v(.7, .7, .4), j[1] * .25 + j[2] * .75, 1.35, 1.38)]   # the fleshy base of the thumb
    d += [cone(p, v(.9, 3.0, .7), j[1] * .45 + j[2] * .55 - v(.7, 0, .2), 1.05, 1.15)]
    d += [cone(p, v(2.1, 6.9, .2), j[1] * .3 + j[2] * .7, .95, .95), cone(p, v(1.7, 5.4, .3), j[1] * .5 + j[2] * .5, 1.0, 1.0)]   # skin between thumb and index
    root = [j[k] + unit(j[k + 1] - j[k]) * 1.45 for k in (5, 9, 13, 17)]                  # skin between the fingers: the palm reaches past the knuckles
    d += [cone(p, a * .8 + b * .2, a * .2 + b * .8, r, r) for a, b, r in zip(root, root[1:], (.80, .80, .72))]
    d += [cone(p * np.array([.60, 1, 1], F), v(-.05, 1.2, 0), v(-.05, -14, 0), 1.50, 2.25)]  # wrist and forearm, wider than deep
    return blend(d, .40)


def limb(p, j, k):
    """One digit (k = 0 thumb .. 4 pinky)."""
    r = THUMB[2] if k == 0 else FINGERS[NAMES[k]][2]
    a = j[1 + 4 * k:5 + 4 * k]
    d = [cone(p, a[i], a[i + 1], r[i], r[i + 1]) for i in range(3)]
    d += [np.linalg.norm(p - a[i].astype(F), axis=1) - r[i] * 1.02 for i in (1, 2)]       # knuckles
    if k:                                                                                # soft pads on the inside of every bone
        for i in range(3):
            along, inside = a[i + 1] - a[i], np.cross(j[5 + 4 * (k - 1)] * 0 + SIDE[k], unit(a[i + 1] - a[i]))
            lo, hi = ((.42, .76), (.28, .72), (.30, .92))[i]
            d += [cone(p, a[i] + along * lo - inside * r[i + 1] * .20, a[i] + along * hi - inside * r[i + 1] * .20, (r[i] + r[i + 1]) / 2 * .97, r[i + 1] * (.97 if i < 2 else .98))]
    return blend(d, .14)


def distance(p, j, own=None):
    """Distance to the skin. own = only the digit each point grew on, so touching fingers do not melt together."""
    hand = palm(p, j)
    if own is None:
        return np.min([blend([limb(p, j, k), hand], .22) for k in range(5)], 0)
    d = hand.copy()
    near = (own == 5) & (p[:, 1] > .5)
    if near.any():
        d[near] = np.min([blend([limb(p[near], j, k), hand[near]], .22) for k in range(5)], 0)
    for k in range(5):
        at = own == k
        if at.any():
            d[at] = blend([limb(p[at], j, k), hand[at]], .22)
    return d


class Skin:
    """Points laid out in rings, so the hand looks like something a scanner is sweeping over."""

    def __init__(self, gap=.15, per_cm=26, loose=.22, seed=5):
        rng = np.random.default_rng(seed)
        own, s, a, mark = [], [], [], []
        for k, name in enumerate(NAMES):
            _, lens, r = THUMB if k == 0 else FINGERS[name][:3]
            total = sum(lens) + r[3]
            for q in np.arange(-1.3, total - .02, gap * .85):
                n = int(2 * np.pi * np.mean(r) * per_cm)
                own += [k] * n; s += [q] * n; a += list(rng.random(n) * 2 * np.pi)
        for q in np.arange(-12.5, 11.6, gap):
            n = int(20 * per_cm)
            own += [5] * n; s += [q] * n; a += list(rng.random(n) * 2 * np.pi)
        self.own, self.s, self.a = np.array(own), np.array(s, F), np.array(a, F)
        off = rng.random(len(own)) < loose
        self.s = self.s + np.where(off, rng.normal(0, gap, len(own)), rng.normal(0, .007, len(own))).astype(F)
        for k, name in enumerate(NAMES):                               # no stripes where a bend pulls the rings apart
            lens = THUMB[1] if k == 0 else FINGERS[name][1]
            for c in np.cumsum(lens)[:2]:
                bend = (self.own == k) & (np.abs(self.s - c) < 1.0)
                self.s[bend] += rng.normal(0, gap * .55, bend.sum()).astype(F)
            tip = (self.own == k) & (self.s > sum(lens) - .45)          # and no target rings on the fingertips
            self.s[tip] = np.minimum(self.s[tip] + rng.normal(0, gap * .9, tip.sum()).astype(F), sum(lens) + (THUMB[2][3] if k == 0 else FINGERS[name][2][3]) * .995)
        self.weight = np.where(off, .45, 1.).astype(F)
        root = (self.own > 0) & (self.own < 5)                         # finger and palm share the skin around the knuckles
        self.weight[root] *= .45 + .55 * np.clip((self.s[root] - .6) / 1.2, 0, 1)
        self.weight[self.own == 5] *= 1 - .5 * np.clip((self.s[self.own == 5] - 9.6) / .8, 0, 1)
        k = 7000                                                      # specks per light
        self.which = np.repeat([0, 1], k)
        self.lat = np.round(np.arcsin(rng.uniform(-1, 1, 2 * k)) * 7) / 7 + rng.normal(0, .012, 2 * k)
        self.lon = rng.random(2 * k) * 2 * np.pi
        self.n = len(own) + 2 * k

    def place(self, pose):
        """Skin points, their outward directions, how bright each may be, and the 21 joints."""
        j, side = bones(pose)
        p, up = np.zeros((len(self.own), 3), F), np.zeros((len(self.own), 3), F)
        detail = np.ones(len(self.own), F)
        for k, name in enumerate(NAMES):
            at = np.flatnonzero(self.own == k)
            _, lens, r = THUMB if k == 0 else FINGERS[name][:3]
            a, s, ang = j[1 + 4 * k:5 + 4 * k], self.s[at], self.a[at]
            ends = np.cumsum(lens)
            seg = np.clip(np.searchsorted(ends, s), 0, 2)
            t = (s - np.r_[0, ends][seg]) / np.array(lens)[seg]
            before = unit(a[0] - np.array([-.05, .4, .1])) if k else unit(a[1] - a[0])
            dirs = np.array([before] + [unit(a[i + 1] - a[i]) for i in range(3)])
            c, d = a[0] + s[:, None] * dirs[0], np.repeat(dirs[:1], len(s), 0)
            for i, corner in enumerate(np.r_[0, ends[:2]]):            # walk along the bones, rounding every bend
                w = r[i] * .95
                u = np.clip((s - corner + w) / (2 * w), 0, 1)[:, None]
                arc = (1 - u) ** 2 * (a[i] - w * dirs[i]) + 2 * u * (1 - u) * a[i] + u ** 2 * (a[i] + w * dirs[i + 1])
                in_bend, after = (u[:, 0] > 0) & (u[:, 0] < 1), u[:, 0] >= 1
                c[in_bend], c[after] = arc[in_bend], (a[i] + (s - corner)[:, None] * dirs[i + 1])[after]
                d = np.where(u > 0, dirs[i] * (1 - u) + dirs[i + 1] * u, d)
            d = unit(d)
            sd = unit(side[name] - (d @ side[name])[:, None] * d)
            bk = np.cross(d, sd)
            rad = np.interp(s, np.r_[0, ends], r)
            past = np.clip((s - ends[2]) / r[3], 0, 1)
            rad = rad * np.sqrt(np.maximum(1 - past ** 2, .0004))
            o = np.cos(ang)[:, None] * sd + np.sin(ang)[:, None] * bk
            p[at], up[at] = c + o * rad[:, None], o
            # nail: a bright rim on the back of the last bone. bk points away from the palm or toward it, so check.
            back = np.sign(-(bk[-1] @ np.cross(sd[-1], a[3] - a[2])) or 1.)
            e = ((t - .80) / .36) ** 2 + ((np.mod(ang - back * np.pi / 2 + np.pi, 2 * np.pi) - np.pi) / .86) ** 2
            last = seg == 2
            detail[at] *= np.where(last & (np.abs(e - 1) < .17), 3.4, np.where(last & (e < .83), 1.7, 1.)) * np.sqrt(np.maximum(1 - past ** 2, .02))
            for c in ends[:2]:
                detail[at] *= 1 - .55 * np.exp(-((s - c) / .09) ** 2) - .30 * np.exp(-((s - c + .34) / .07) ** 2)      # creases
        at = np.flatnonzero(self.own == 5)
        s, ang = self.s[at], self.a[at]
        wide = np.interp(s, [-12.5, 0, 3, 8, 11.6], [3.2, 2.5, 3.6, 4.4, 3.4])
        front = np.interp(s, [0, 2.2, 5, 8, 10], [1.6, 2.9, 3.4, 2.6, 1.6])      # start outside the thumb's flesh, so none of it stays bare
        p[at] = np.stack([np.cos(ang) * wide - .1, s, np.sin(ang) * np.where(np.sin(ang) > 0, front, 1.6)], 1)
        up[at] = np.stack([np.cos(ang) * .5, 0 * ang, np.sin(ang)], 1)
        for i in range(7):                                           # slide every point onto the skin
            dist = distance(p, j, self.own)
            g = np.stack([distance(p + np.eye(3, dtype=F)[c] * .02, j, self.own) - dist for c in range(3)], 1) / .02
            g = unit(g)
            p -= g * np.clip(dist, -1.2, 1.2)[:, None]
        up = g
        dist = distance(p, j, self.own)
        shown = (np.abs(dist) < .05) & (distance(p, j) > -.12)       # drop what ended up inside another part
        shown &= ~((self.own == 5) & (p[:, 1] > 11.0))
        detail *= np.clip((p[:, 1] + 11.5) / 7, 0, 1)                # the forearm fades out
        op, oup = self.lights(j, *pose["orb"])
        return np.r_[p, op], np.r_[up, oup].astype(F), np.r_[detail * self.weight * shown, np.full(len(op), 1.5 * min(1, pose["orb"][0]), F)], j

    def lights(self, j, size, met):
        """The two small balls: rings of points, floating above the index and middle fingertip."""
        up = np.stack([np.cos(self.lat) * np.cos(self.lon), np.sin(self.lat), np.cos(self.lat) * np.sin(self.lon)], 1).astype(F)
        tips = np.stack([j[8] + unit(j[8] - j[7]) * 2.35, j[12] + unit(j[12] - j[11]) * 2.35])
        at = tips * (1 - met) + (j[4] + j[12]) / 2 * met
        return (at[self.which] + up * 1.25 * size).astype(F), up


class Hand:
    """The same interface as kit.Thing, so the rest of the code does not care that this one bends."""

    def __init__(self):
        self.name, self.poses, self.first, self.skin = "hand", POSES, "two", Skin()
        self.n = self.skin.n
        parts = lambda d: ("cmc", "mcp", "ip", "tip") if d == "thumb" else ("mcp", "pip", "dip", "tip")
        self.joints = ["wrist"] + [f"{d}_{p}" for d in NAMES for p in parts(d)]
        self.groups = {d: list(range(1 + 4 * k, 5 + 4 * k)) for k, d in enumerate(NAMES)}
        self.bones = [pair for row in self.groups.values() for pair in zip([0] + row, row)]
        s, own = self.skin.s, self.skin.own
        self.order = np.r_[np.where(own < 5, .62 + .38 * np.clip(s / 9, 0, 1), np.clip((s + 12.5) / 23, 0, 1) * .75), np.ones(len(self.skin.which))]
        self.loose = np.arange(self.n) >= len(own)                     # the two lights
        self.team = np.r_[np.full(len(own), -1), 1 - self.skin.which]   # 0 = blue (middle finger), 1 = red (index finger), -1 = either

    def place(self, a, b, t):
        p, up, seen, j = self.skin.place(mix(a, b, t))
        fit = lambda q: ((q - np.array([0, 6.4, 1.2])) * .076).astype(F)
        return fit(p), up, np.minimum(seen, 3.), fit(j)


THING = Hand()
