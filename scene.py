"""Hollow Purple, told by the dust itself. Each beat is one short function, and the video shows these exact lines while they run.

    two      a hand holds up two fingers, with a small light on each
    blue     pulls: everything is dragged into one ringed ball, along a spiral
    red      pushes: half of it is punched out into a second, spiked ball. Each of three shoves forces the fingers further apart
    circle   the fingers press the two together. Twice they almost touch and are thrown apart, circling faster each time
    merge    they become one point between thumb and finger, with a halo around it
    hush     the halo falls into the point. No sound at all
    flick    the finger lets go
    purple   a hollow beam races at the camera
    swirl    the beam slows and stands up, and the hand unravels into it
    rebuild  it tightens into the hand again, wrist first

w.goal is a planned place for every speck (shapes are in kit.py). w.stay(.3) keeps 30% of the dust on the hand.
"""
import numpy as np
from kit import circle as disc, drag_in, halo, keys, mix, planet, rot, smooth, spikes, tunnel, whirl

T, FPS = 7.0, 30
BEATS = {"two": 0., "blue": .45, "red": 1.25, "circle": 2.10, "merge": 3.20, "hush": 4.00, "flick": 4.36, "purple": 4.43,
         "swirl": 5.26, "rebuild": 5.64, "home": 6.72}
HITS = ("red", "merge", "purple")
HALO = .68                                     # reach of the ring around the flick
MID = np.array([.02, .25, .15])                  # the two balls circle this point
TILT = rot(0, 24, -14)
SHOVES = (0., .22, .44)                        # when red pushes, counted from its beat
NEAR = (.42, .80)                              # when the two almost touch and are thrown apart, counted from circle
TURNS, HURRY = 2.25, 2.6                       # how often they circle, and how sharply they speed up
PINCH = "thumb_tip", "middle_tip"


def two(w, u):
    w.hold = True
    w.pose = mix("two", "reach", 1.1 * u ** 2)


def blue(w, u):
    w.stay(.40, only=0)
    w.pose = mix("two", "reach", .22 + 2.6 * u)
    at = pair(w.t)[0]
    w.goal = drag_in(w, at, TILT, *ringed(w), u)


def red(w, u):
    w.stay(.40)
    w.pose = mix("reach", "spread", forced(u))
    w.goal = where(w, shove(u))


def circle(w, u):
    w.stay(.40)
    w.pose = mix("closed", "spread", gap(w.t + .09))
    w.goal = where(w, 1 - .45 * u / 1.1)
    late = w.r[:, 1] % .5 > .30
    part = smooth(u / .4)
    w.goal[late] += part * (wake(w, late) - w.goal[late])


def merge(w, u):
    w.stay(.66)
    w.pose = mix("closed", "flick", u / .16)
    if u > .16:
        w.pose = mix("flick", "press", (u - .16) / .6)
    grow = HALO * smooth(u / .22)
    w.goal = lit(w) + halo(*dealt(w), grow, .12 * u)


def hush(w, u):
    w.stay(.66)
    w.pose = "press"
    left = .02 + HALO * (1 - smooth(u / .30))
    w.goal = lit(w) + halo(*dealt(w), left, .1)


def flick(w, u):
    w.stay(.66)
    w.pose = mix("press", "fired", u / .07)
    w.goal = lit(w) + halo(*dealt(w), .02, .1)


def purple(w, u):
    w.stay(.40)
    shake = .5 - .5 * np.cos(2 * np.pi * 8.6 * u)
    w.pose = mix("fired", "shaken", shake)
    wide = .20 + .75 * u ** 1.6
    w.goal = tunnel(*dealt(w), u, lit(w), EYE, wide)


def swirl(w, u):
    w.pose = "fired"
    w.pull, w.goal = whirl(w, lit(w), BEATS["swirl"], landing(w))
    w.grip = 1 - w.pull


def rebuild(w, u):
    s = smooth(1 - (landing(w) - w.t) / .46)
    w.grip = smooth(s * 5 - 4)
    w.goal = whirl(w, lit(w), BEATS["swirl"], landing(w))[1]
    w.pull = 1 - w.grip


def home(w, u):
    w.grip = 1.0
    w.settle = smooth(u / .20)


# ---------------------------------------------------------------- the shapes, put in their places

EYE = np.array([0, 0, 4.0])                    # where the camera is


def landing(w):
    """When each speck is home: the wrist first, the fingertips last."""
    return BEATS["rebuild"] + .46 + w.along * .52


def dealt(w):
    return w.r[:, 2], w.r[:, 3]


def lit(w):
    """The point between thumb and finger, kept where it was when the finger let go."""
    if w.t < BEATS["flick"] + 1e-6 or not hasattr(w, "spot"):
        w.spot = w.at(*PINCH) + [0, 0, .13]                # just in front of the fingertips, so nothing hides it
    return w.spot


def pair(t):
    """The middles of the two balls. They circle each other, closer and faster, until they touch."""
    x = np.clip((t - BEATS["circle"]) / (BEATS["merge"] - BEATS["circle"]), 0, 1)
    a, far = 2 * np.pi * TURNS * x ** HURRY, .45 * gap(t)
    arm = far * np.array([np.cos(a), .52 * np.sin(a), .70 * np.sin(a)])
    kick = sum(.07 * np.exp(-(t - BEATS["red"] - s) / .09) * (t >= BEATS["red"] + s) for s in SHOVES)
    mid = MID + [0, .15 * smooth(x / .45), 0]                                    # pushed up, so the fingers show under them
    return mid - arm - [kick, 0, 0], mid + arm


def forced(u):
    """Every shove forces the fingers further apart, and they give a little too much before they catch it."""
    return sum(.30 * smooth((u - s) / .04) + .22 * np.exp(-(u - s) / .07) * smooth((u - s) / .03) * (u >= s) for s in SHOVES) + .10 * smooth((u - .5) / .3)


def gap(t):
    """How far apart the two are. The fingers go first and the balls follow. They almost touch, get thrown apart, and finally slam."""
    u, (a, b), end = t - BEATS["circle"], NEAR, BEATS["merge"] - BEATS["circle"]
    if u > b + .10:
        return .50 * (1 - np.clip((u - b - .10) / (end - b - .10), 0, 1) ** 2)
    return keys(u, (0, 1.), (a, .42), (a + .09, .80), (b, .12), (b + .10, .50)) + .02 * np.sin(2 * np.pi * 13 * u) * smooth(u / .1) * (1 - smooth((u - b) / .1))


def effort(t):
    """What the whole hand does meanwhile: it rises into the squeeze, twists after the balls, and is kicked down when they part."""
    x = np.clip((t - BEATS["circle"]) / (BEATS["merge"] - BEATS["circle"]), 0, 1)
    a, after = 2 * np.pi * TURNS * x ** HURRY, 1 - smooth((t - BEATS["merge"]) / .16)
    return after * smooth(x / .15) * np.array([.10 * (1 - gap(t)) if x < 1 else .10, 9 * np.sin(a) * x ** .5 * (1 - .6 * x), 7 * np.cos(a) * x ** .5 * (1 - .6 * x)])


def ringed(w):
    return planet(*dealt(w), .40, 9 * (w.t - BEATS["blue"]))


def shove(u):
    """Red grows with every push, and jumps past its size each time."""
    return sum(.34 * smooth((u - s) / .05) + .5 * np.exp(-(u - s) / .07) * (u >= s) for s in SHOVES)


def where(w, size):
    """Half of the dust belongs to blue, the other half to red."""
    a, b = pair(w.t)
    shrink = min(size, 1) if w.t >= BEATS["circle"] else 1.
    r, angle, up = ringed(w)
    turn = rot(200 * (w.t - BEATS["red"]), 0, 20)
    return np.where(w.r[:, 1:2] < .5, a + disc(r * shrink, angle, up * shrink, TILT), b + spikes(*dealt(w), .40 * size) @ turn.T)


def wake(w, who):
    """The trail each ball leaves behind: the same path, a little later."""
    back = w.r[who, 2] ** 1.3 * .34
    k = np.linspace(0, .34, 24)
    path = np.array([pair(max(w.t - s, BEATS["circle"])) for s in k])
    red_, thin = (w.r[who, 1] >= .5).astype(int), .012 + .05 * back[:, None]
    i = np.minimum((back / .34 * 23).astype(int), 22)
    f = (back / .34 * 23 - i)[:, None]
    spin = 40 * back + 2 * np.pi * np.floor(w.r[who, 3] * 4) / 4
    tube = np.stack([0 * spin, np.cos(spin), np.sin(spin)], 1) * thin
    return path[i, red_] * (1 - f) + path[i + 1, red_] * f + tube


def stand(name, u):
    """Where the hand is: how it is turned, its position, its size. The first and last beat must match."""
    t = BEATS[name] + u if name != "home" else 0.
    k = lambda *v: keys(t, *zip((0, .45, .85, 2.1, 3.20, 3.36, 4.36, 4.43, 5.36, 5.64), v))
    lift, twist, tip = effort(t)
    return rot(k(-14, -11, -2, -8, 0, 32, 40, 30, 22, -14) + twist, k(4, 5, -4, 2, -6, 18, 24, 10, 10, 4), k(5, 3, 7, -5, 4, 6, 3, -5, -8, 5) + tip), \
        np.array([k(0, 0, .03, -.03, 0, -.34, -.34, -.32, -.32, 0), k(-.22, -.21, -.70, -.72, -.70, -.14, -.14, -.18, -.20, -.22) + lift, k(0, 0, -.1, -.1, -.1, .35, .45, .2, .15, 0)]), \
        k(.95, .95, .84, .84, .84, 1.12, 1.12, 1.08, 1.05, .95)


# ================ LOOKS: nothing below this line reruns the physics, so camera and sound changes are quick ================

RUMBLE = ("circle", "purple")                  # the camera trembles
COVER = 2.03                                   # second to use for the cover


def things(t, at):
    """Extra targets that get their own box: name, middle, reach."""
    a, b = pair(t)
    small = 1 - .4 * np.clip((t - BEATS["circle"]) / 1.1, 0, 1)
    out = [("blue", a, .44 * small, BLUE)] * (BEATS["blue"] + .3 < t < BEATS["merge"]) + [("red", b, .42 * small, RED)] * (BEATS["red"] + .06 < t < BEATS["merge"])
    return out + [("purple", at(*PINCH), .27, PURPLE)] * (BEATS["merge"] + .1 < t < BEATS["flick"])


BLUE, RED, PURPLE = (.10, .42, 1.7), (1.8, .10, .10), (1.05, .22, 2.1)


def colors(t):
    """The color of each half of the dust. They turn purple when they merge, and split again on the way home."""
    p = keys(t, (BEATS["merge"], 0.), (BEATS["merge"] + .10, 1.), (BEATS["rebuild"] + .25, 1.), (BEATS["rebuild"] + .75, 0.))
    return [np.array(c) * (1 - p) + np.array(PURPLE) * p for c in (BLUE, RED)]


def camera(t):
    """Yaw, pitch and roll in degrees, and zoom. Everything has to end where it began."""
    yaw = keys(t, (.45, 0), (1.2, -20), (2.1, 14), (3.1, -10), (3.3, 0), (5.3, 0), (6.1, -16), (6.8, 0))
    pitch = keys(t, (.45, 0), (1.2, 12), (2.1, 4), (2.8, 12), (3.3, 0), (5.3, 0), (6.0, 15), (6.8, 0))
    roll = keys(t, (.45, 0), (1.2, 5), (1.3, -5), (2.1, 0), (3.1, 9), (3.3, 0), (4.43, 0), (4.6, 6), (5.5, 0))
    zoom = keys(t, (0, 1.), (.45, 1.04), (1.2, .94), (1.32, 1.08), (2.1, .96), (3.15, 1.12), (3.3, .94), (4.0, 1.02), (4.36, 1.10), (4.55, .92), (5.36, 1.), (6.7, 1.))
    return yaw, pitch, roll, zoom


def exposure(t):
    """How bright the picture is. The beam fills the frame, so it is turned down as it arrives, and the halo as it falls in."""
    return keys(t, (4.0, 1.), (4.1, .55), (4.3, .7), (4.36, 1.), (4.47, 1.), (4.62, .36), (5.26, .60), (5.38, 1.20), (5.46, 1.05), (5.56, .62), (5.70, .62), (6.0, .85), (6.25, 1.))


SILENCE = ("hush", "flick")                    # nothing at all plays between these two, so the last hit lands


VOICE = "storm"                                # which voices.py set the balls speak with: storm, song or steel, or a mix of them


def sound(s):
    """Every sound and when it plays. s = sound.py. Use the times in BEATS, never typed seconds."""
    import voices
    B = BEATS
    blue_, red_, circle_, merge_, home_ = voices.pick(VOICE)
    return [
        blue_(B["blue"], B["red"]), *[red_(B["red"] + at, k) for k, at in enumerate(SHOVES)],
        circle_(B["circle"], B["merge"], [B["circle"] + n for n in NEAR]), merge_(B["merge"], B["hush"]),
        s.suck(B["hush"], .45, 250, 5200, 140, .55),
        s.click(B["flick"] + .05) * .9, s.hit(B["purple"], 1.35, 300), s.burst(B["purple"], 350, 7000, .08, 320) * 1.5, s.roar(B["purple"], B["swirl"] + .55, .42) * .95,
        s.flight(B["swirl"], B["home"]) * .75, s.regroup(B["rebuild"], B["home"]), home_(B["home"] - .05),
    ]
