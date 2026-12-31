"""The voices of the two balls. Three sets, picked with VOICE in scene.py:

    storm   blue is deep water and glass running backwards, red is lightning. They merge into a bright glass bell
    deep    the same, but they merge into a giant low bell. thunder: into a thunderclap
    song    blue is a choir, red is brass on a note that clashes with it. When they merge, the clash resolves into one chord
    steel   blue is a magnet pulling in iron filings, red is a blade

Each set has five parts: blue (pulls), red (pushes, and no two strikes are alike), circle (both fly around each other,
and you hear each one where its ball is), merge (they become one), home (a small echo of both as the lights land).
Only the final blast gets the floor-shaking boom from sound.py, so nothing before it wears it out.
"""
import numpy as np
import scene
from sound import HZ, N, SR, T, between, boom, burst, drop, noise, since, smooth, sweep, t, tone

K = np.linspace(0, T, 2100)
PATH = np.array([scene.pair(k) for k in K])                          # where the two balls are
GAP = np.interp(t, K, [float(scene.gap(k)) for k in K])              # how far apart they are, from 1 to 0
after = lambda at: np.maximum(since(at), 0)
on = lambda at: since(at) >= 0
saw = lambda f, start=0.: 2 * ((np.cumsum(np.broadcast_to(f, N)) / SR + start) % 1) - 1
share = lambda a, b: np.clip((t - a) / (b - a), 0, 1)
peak = lambda x: x / np.abs(x).max()


def shape(x, curve):
    """Keeps more or less of each pitch."""
    return np.fft.irfft(np.fft.rfft(x) * curve, N)


def below(f):
    return 1 / (1 + (HZ / f) ** 4)


def band(f, wide):
    return np.exp(-(np.log2(np.maximum(HZ, 1) / f) / wide) ** 2)


def room(x, long, wet, seed=90):
    """The space around a sound."""
    x = np.broadcast_to(x, (2, N))
    ring = np.random.default_rng(seed).normal(size=(2, N)) * np.exp(-3 * np.arange(N) / SR / long)
    ring /= np.sqrt((ring ** 2).sum(1, keepdims=True))
    return x + wet * np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ring) * below(5200), N)


def at_ball(x, who, a, b):
    """Puts a sound where blue (0) or red (1) is: left or right, near or far."""
    side = np.clip(np.interp(t, K, PATH[:, who, 0]) / .42, -1, 1) * .85
    close = .45 + .55 * smooth(np.interp(t, K, PATH[:, who, 2]) / .5 + .2)
    return np.array([x * np.sqrt((1 - side) / 2), x * np.sqrt((1 + side) / 2)]) * close * between(a, b, .10, .012) * 1.4


def passing(who):
    """How much the pitch bends as a ball comes closer or flies off, like a passing siren."""
    speed = np.gradient(PATH[:, who, 2], K)
    return 2 ** np.interp(t, K, np.clip(speed * .10, -.45, .45))


def strain(f, wobble):
    """The effort of pressing the two together: louder and higher the closer they get."""
    near = np.clip(1 - GAP, 0, 1)
    return near ** 2, f * 2 ** (1.4 * near), .55 + .45 * np.sin(2 * np.pi * wobble * t)


def metal(at, notes, ring, seed=0):
    """Something metal is struck: many notes that do not belong together."""
    r, s = np.random.default_rng(seed), after(at)
    return sum(np.sin(2 * np.pi * f * s + 6 * r.random()) * np.exp(-s / (ring * (notes[0] / f) ** .6)) / (1 + .35 * i) for i, f in enumerate(notes)) * on(at)


# ---------------------------------------------------------------- storm: water and lightning

def bubbles(a, b, count, seed, gain, later=.6):
    """Bubbles, more and more of them, swirling from side to side."""
    out, r = np.zeros((2, N)), np.random.default_rng(seed)
    s = np.arange(int(.16 * SR)) / SR
    for k in range(count):
        u = r.random() ** later
        f, long = 240 * 2 ** (2.8 * r.random()) * (1.35 - .6 * u), .010 + .022 * r.random()
        x = np.sin(2 * np.pi * f * (s + 5 * s ** 2)) * np.minimum(s / .002, 1) * np.exp(-s / long)
        drop(out, a + (b - a) * u * .95, x, np.sin(k * 2.4) * (1 - .6 * u) - .3 * u, gain * (.45 + .8 * u))
    return out


def crackle(at, long, seed, every=.004):
    """An electric arc: sparks at random moments, dying away."""
    r, x = np.random.default_rng(seed), np.zeros(N)
    when = np.cumsum(r.exponential(every, int(4 * long / every)))
    x[(np.round((at + when) * SR).astype(int)) % N] = r.normal(size=len(when)) * np.exp(-when / long)
    return peak(shape(x, band(3600, 1.5)))


def bolt(at, high, long, seed):
    """One strike: a crack, a zap that dives in pitch, and a buzzing arc."""
    s = after(at)
    dive = np.cumsum(140 + high * np.exp(-s / .016)) / SR
    zap = np.sin(2 * np.pi * dive + 3.2 * np.sin(2 * np.pi * dive * 1.41)) * np.exp(-s / .045) * on(at)
    buzz = shape(np.sign(tone(np.full(N, 118.))) * np.abs(noise(20, 90, seed + 1)), below(2600)) * np.exp(-s / long) * on(at)
    return np.array([burst(at, 1600, 15000, .010, seed + 2 + i) * .55 for i in range(2)]) + zap * .62 + crackle(at, long, seed) * .55 + buzz * .16


def storm_blue(a, b):
    u = share(a, b)
    under = sweep(2600 * (170 / 2600) ** u * 2 ** (.5 * np.sin(2 * np.pi * np.cumsum(4 + 15 * u) / SR)), 210, .45) * u ** 1.1 * .17
    turn = .5 + .45 * np.sin(2 * np.pi * np.cumsum(2 + 7 * u) / SR)
    glass = sum(g * tone(np.full(N, 392. * f)) * np.exp((np.minimum(t, b) - b) / r) for f, g, r in ((1, .20, .26), (2.76, .13, .20), (5.4, .08, .13), (8.93, .05, .09)))
    deep = tone(74 * (38 / 74) ** u) * (.35 + .65 * u) * .30
    s = after(b - .11)
    gulp = np.sin(2 * np.pi * np.cumsum(70 + 520 * np.exp(-s / .030)) / SR) * np.exp(-((s - .045) / .026) ** 2) * .55
    x = np.array([under * np.sqrt(turn), under * np.sqrt(1 - turn)]) * 1.4 + glass + deep + gulp + bubbles(a, b, 130, 21, .15)
    return x * between(a, b - .008, .05, .010)                       # stops dead, so the first strike comes out of nothing


def storm_red(at, k):
    if k == 0:
        x = bolt(at, 2600, .050, 310)
    elif k == 1:                                                     # a stutter: three quick ones, each higher
        x = sum(bolt(at + d, f, .028, 330 + 9 * i) * g for i, (d, f, g) in enumerate(((0, 3600, .75), (.045, 4800, .8), (.085, 6400, .9))))
    else:                                                            # one that tears on and rolls away
        s = after(at)
        roll = noise(38, 210, 350) * np.exp(-s / .24) * smooth(s / .05) * (.6 + .4 * np.sin(2 * np.pi * 9 * s)) * on(at)
        x = bolt(at, 5200, .17, 340) * 1.1 + roll * .34
    s = after(at)
    slap = np.sin(2 * np.pi * (150 + 25 * k) * s) * np.exp(-s / .028) * on(at) * .55
    return room(x + slap, .35 + .25 * k, .16, 95 + k) * (.95, .85, 1.05)[k]


def storm_circle(a, b, near):
    u, climb = share(a, b), 2 ** (1.1 * share(a, b))
    b = b - .070                                                     # a blink of nothing before they collide
    water = sweep(420 * climb * passing(0), 230, .5) * (.14 + .12 * u) + tone(196 * climb * passing(0)) * .06
    arc = shape(saw(92 * climb * passing(1)), below(3800)) * (.5 + .5 * np.abs(noise(30, 160, 240))) * (.10 + .09 * u)
    loud, f, shake = strain(620, 27)
    out = at_ball(water, 0, a, b) + at_ball(arc, 1, a, b) + (tone(f) + .6 * tone(f * 1.51)) * loud * shake * between(a, b, .1, .012) * .075
    for i, n in enumerate(near):                                     # thrown apart: a spark on one side, a splash on the other
        out = out + bolt(n, 3000 + 2600 * i, .035, 370 + 11 * i) * np.array([[.35], [.75]]) * (.55 + .2 * i) + bubbles(n, n + .10, 22, 380 + i, .16, 1.) * np.array([[1.], [.4]])
    return out


def dread(at, end):
    """What stays after the slam: a dark, growling note that swells while the ring of light hangs there."""
    u = share(at, end)
    x = np.tanh(3 * (saw(np.full(N, 49.)) + saw(np.full(N, 49.6), .5) + .5 * saw(np.full(N, 73.7), .2)))
    return shape(x, below(260) + .55 * band(480, .6)) * (.35 + .65 * u) * (.7 + .3 * np.sin(2 * np.pi * np.cumsum(5 + 9 * u) / SR)) * .20


def plunge(at, high, low, long):
    """The floor drops out."""
    s = after(at)
    return np.tanh(1.8 * np.sin(2 * np.pi * np.cumsum((low + (high - low) * np.exp(-s / .07)) * on(at)) / SR)) * np.exp(-s / long) * smooth(s / .003) * on(at)


def storm_merge(at, end):
    """A bright glass bell, struck hard, with what is left of the storm raining down."""
    s, out, r = after(at), np.zeros((2, N)), np.random.default_rng(400)
    strike = 1 + 6.0 * np.exp(-s / .028)                             # the punch: the first moment is much louder than the ring
    glass = sum(g * np.sin(2 * np.pi * 294 * f * s) * np.exp(-s / d) for f, g, d in ((1, .20, .8), (1.5, .16, .7), (2, .15, .6), (2.76, .11, .5), (4.07, .09, .35), (5.4, .07, .25))) * strike * on(at)
    drip = np.arange(int(.12 * SR)) / SR
    for k in range(46):
        v = r.random()
        drop(out, at + .03 + .72 * v ** 1.4, np.sin(2 * np.pi * 294 * r.choice((4, 6, 8, 9, 12)) * drip) * np.exp(-drip / .022), r.uniform(-.9, .9), .055 * (1.2 - v))
    knock = np.sin(2 * np.pi * np.cumsum(118 + 260 * np.exp(-s / .012)) / SR) * np.exp(-s / .045) * smooth(s / .001) * on(at) * 1.25
    fall = np.sin(2 * np.pi * np.cumsum(36 + 60 * np.exp(-s / .10)) / SR) * np.exp(-s / .34) * smooth(s / .006) * on(at) * .60
    snap = burst(at, 2500, 14000, .018, 410) * 1.4 + burst(at, 500, 2600, .032, 411) * 1.5
    return room(glass * 1.12 + knock + fall + snap + bolt(at, 6400, .05, 415) * .40 + out, .8, .20) * between(at - .001, end, .001, .05)


def deep_merge(at, end):
    """A giant bell, struck by lightning: low enough to feel, driven hard enough to growl on a phone."""
    s = after(at)
    turn = np.cumsum(98 * (1 + .35 * np.exp(-s / .022)) * on(at)) / SR                      # it gives a little when it is struck
    bell = sum(g * np.sin(2 * np.pi * f * turn + f) * np.exp(-s / d) for f, g, d in
               ((.5, .75, 1.3), (1, 1., 1.0), (1.2, .70, .9), (1.5, .45, .7), (2, .60, .6), (2.52, .30, .35), (3.01, .28, .28), (4.1, .20, .16), (5.4, .13, .09))) * on(at)
    grit = shape(np.tanh(7 * bell * (1 + .5 * np.exp(-s / .05))), band(430, .75)) * np.exp(-s / .55) * on(at)      # phones cannot play the low part, but the ear fills it in from this
    bell = np.tanh(1.5 * bell) * .56 + grit * .50
    clang = burst(at, 180, 1400, .060, 430) * .54 + burst(at, 1800, 12000, .018, 431) * .50
    return room(bell + clang + plunge(at, 130, 34, .38) * .55 + bolt(at, 4200, .07, 415) * .40, 1.1, .24) * between(at - .001, end, .001, .05) + dread(at, end) * between(at, end, .10, .05)


def thunder_merge(at, end):
    """No bell at all: three bolts at once and a thunderclap that rolls on."""
    s = after(at)
    crack = sum(bolt(at + d, f, l, 440 + 9 * i) * g for i, (d, f, l, g) in enumerate(((0, 5200, .10, .75), (.028, 3300, .12, .60), (.070, 2100, .16, .50))))
    clap = np.array([np.tanh(1.6 * noise(55, 420, 460 + i)) * np.exp(-s / .20) + noise(280, 1300, 464 + i) * np.exp(-s / .16) * 1.05 for i in range(2)]) * smooth(s / .002) * on(at) * .55
    roll = np.array([noise(35, 190, 470 + i) for i in range(2)]) * smooth(s / .12) * np.exp(-s / .45) * (.55 + .45 * np.sin(2 * np.pi * 7.5 * s + 1)) * on(at) * .42
    return room(crack + clap + roll + plunge(at, 170, 30, .50) * .75, 1.2, .24) * between(at - .001, end, .001, .05) + dread(at, end) * between(at, end, .10, .05)


def storm_home(at):
    out, s = np.zeros((2, N)), np.arange(int(.1 * SR)) / SR
    drop(out, at, np.sin(2 * np.pi * 520 * (s + 5 * s ** 2)) * np.exp(-s / .020) * np.minimum(s / .002, 1), -.6, .32)
    return out + bolt(at + .10, 3000, .015, 420) * np.array([[.06], [.20]])


# ---------------------------------------------------------------- song: choir and brass

D = 146.83                                                           # the note everything comes home to
MOUTH = {"oo": ((310, 1., .32), (800, .22, .28), (2400, .03, .3)), "ah": ((720, 1., .30), (1180, .62, .24), (2750, .20, .22), (3600, .10, .25))}


def choir(freq, open_, seed, people=8):
    """People singing one note, none of them perfectly. open_ goes from oo (0) to ah (1)."""
    r, x = np.random.default_rng(seed), np.zeros((2, N))
    for k in range(people):
        sway = 1 + .007 * np.sin(2 * np.pi * (4.6 + r.random()) * t + 6.3 * r.random())
        one = saw(freq * sway * 2 ** (r.normal(0, 9) / 1200), r.random())
        x[k % 2] += one; x[1 - k % 2] += .3 * one
    air = noise(1500, 9000, seed + 1) * .5
    oo, ah = (peak(shape(x + air, sum(g * band(f, w) for f, g, w in MOUTH[m]))) for m in ("oo", "ah"))
    return oo * (1 - open_) + ah * open_


def brass(at, notes, long, seed):
    """A hard stab that starts bright and closes."""
    s, r = after(at), np.random.default_rng(seed)
    x = sum(saw(np.full(N, f * 2 ** (c / 1200)), r.random()) for f in notes for c in (-13, -5, 4, 12))
    x = np.tanh(1.6 * x / np.abs(x).max() * 2)
    soft, mid, hard = (shape(x, below(f)) for f in (500, 1900, 8500))
    return (soft * .55 + mid * .55 * np.exp(-s / .13) + hard * .60 * np.exp(-s / .045)) * smooth(s / .006) * np.exp(-s / long) * on(at)


def song_blue(a, b):
    u = share(a, b)
    slide = 2 ** (7 / 12 * (1 - smooth(u * 1.5)))
    voice = choir(D * slide, u ** 1.5, 500) * .62 + choir(D * 1.5 * slide, u ** 2, 510) * .34 + choir(D / 2 * slide, u, 520) * .34
    breath = np.array([sweep(500 * 8 ** u, 530 + 9 * i, .5) for i in range(2)]) * u ** 3 * .12
    return room(voice * (.10 + .90 * u ** 1.7) + breath, .5, .18) * between(a, b - .008, .06, .010)


def song_red(at, k):
    note = D * 2 ** ((1, 4, 7)[k] / 12)                              # half a step above blue, then climbing
    x = brass(at, (note, note * 2) if k < 2 else (note / 2, note, note * 1.414, note * 2), (.085, .085, .26)[k], 540 + k) * (.85, .85, 1.05)[k]
    if k == 1:                                                       # a pickup note, so the middle one swings
        x = x * .9 + brass(at + .10, (note * 1.06, note * 2.12), .05, 545) * .75
    return room(x + burst(at, 1500, 9000, .012, 548 + k) * .22 + boom(at, 78, 60, (.05, .05, .16)[k], 1.5) * .30, .4 + .2 * k, .18, 97 + k)


def song_circle(a, b, near):
    u = share(a, b)
    base = D * 2 * 2 ** (u * 7 / 12)
    clash = 2 ** (6 * np.clip(GAP, 0, 1) / 12)                       # they disagree by as much as they are apart, and agree when they touch
    low = choir(base * passing(0) ** .3, .3 + .7 * u, 550).mean(0) * (.42 + .30 * u)
    high = shape(np.tanh(2.2 * (saw(base * clash * passing(1) ** .3) + saw(base * clash * 1.008, .4))), below(3200)) * (.10 + .12 * u)
    out = at_ball(low, 0, a, b) + at_ball(high, 1, a, b)
    for i, n in enumerate(near):
        out = out + brass(n, (D * 2 ** ((18, 21)[i] / 12), D * 2 ** ((19, 23)[i] / 12)), .07, 560 + i) * (.5 + .12 * i)
    return room(out, .4, .12) * between(a - .01, b, .02, .012)


def song_merge(at, end):
    s, u = after(at), share(at, end)
    chord = sum(choir(np.full(N, D * 2 ** (n / 12)), .9 - .5 * u, 570 + n + 12) * g for n, g in ((-12, .34), (0, .36), (7, .26), (12, .30), (15, .22), (19, .16)))
    bell = sum(g * np.sin(2 * np.pi * D * 4 * f * s) * np.exp(-s / d) for f, g, d in ((1, .16, .8), (2, .09, .5), (2.76, .06, .4), (5.4, .04, .2))) * on(at)
    drum = np.sin(2 * np.pi * (D / 2 * s + 1.4 * (1 - np.exp(-s / .02)))) * np.exp(-s / .30) * smooth(s / .003) * on(at) * .55
    return room(chord * smooth(s / .02) * (1 - .35 * smooth(s / .3)) * on(at) + bell + drum, .9, .25) * between(at - .001, end, .001, .05)


def song_home(at):
    x = choir(np.full(N, D * 2), .2, 590) * between(at - .02, at + .20, .04, .14) * np.array([[.30], [.12]])
    return x + choir(np.full(N, D * 3), .6, 595) * between(at + .08, at + .28, .03, .14) * np.array([[.10], [.26]])


# ---------------------------------------------------------------- steel: magnet and blade

def filings(a, b, count, seed, gain):
    """Bits of iron flying onto a magnet, faster and faster."""
    out, r = np.zeros((2, N)), np.random.default_rng(seed)
    s = np.arange(int(.07 * SR)) / SR
    for k in range(count):
        v = r.random() ** 1.8                                        # 0 = the last to land
        f = 1500 * 2 ** (2.0 * r.random())
        x = sum(np.sin(2 * np.pi * f * m * s + m) * g for m, g in ((1, 1.), (1.58, .6), (2.41, .35))) * np.exp(-s / (.004 + .010 * r.random()))
        drop(out, b - .05 - (b - a - .08) * v, x, np.sin(k * 2.4) * (.3 + .6 * v) - .25, gain * (.4 + .6 * (1 - v)) * (.5 + r.random()))
    return out


def slash(at, low, high, back, seed):
    """Air being cut. back = the blade comes from the other side."""
    u = np.clip((t - at + .085) / .15, 0, 1)
    x = sweep(low * (high / low) ** np.sin(np.pi * np.clip(u * 1.1, 0, 1)), seed, .4) * np.sin(np.pi * u) ** 2
    side = (2 * smooth(u) - 1) * (-1 if back else 1) * .8
    return np.array([x * np.sqrt((1 - side) / 2), x * np.sqrt((1 + side) / 2)]) * 1.4


def ring(at, note, long, seed):
    """The blade keeps singing after the cut."""
    s = after(at)
    shine = metal(at, [note * f for f in (1, 1.51, 2.13, 2.82, 3.52)], long, seed) * (.75 + .25 * np.sin(2 * np.pi * 13 * s))
    return np.array([shine, np.roll(shine, 40)]) * .24 + np.array([burst(at, 3800, 15000, .035, seed + i) for i in range(2)]) * .34


def steel_blue(a, b):
    u = share(a, b)
    hum = shape(saw(48 * 2 ** (1.3 * u ** 1.5)) + .7 * saw(48.7 * 2 ** (1.3 * u ** 1.5), .3), below(900)) * (.6 + .4 * np.sin(2 * np.pi * np.cumsum(7 + 24 * u) / SR)) * (.25 + .75 * u) * .26
    sing = sweep(180 * 9 ** u * 2 ** (.35 * np.sin(2 * np.pi * np.cumsum(5 + 18 * u) / SR)), 610, .22) * u ** 1.3 * .15
    lock = metal(b - .075, (172, 411, 634, 1187, 2210), .045, 620) * .42 + burst(b - .075, 900, 7000, .008, 625) * .4
    return room((hum + sing) * between(a, b - .075, .10, .010) + filings(a, b, 190, 630, .13) + lock, .25, .12) * between(a, b - .006, .03, .010)


def steel_red(at, k):
    if k < 2:
        x = slash(at, 900 + 500 * k, 6500 + 1500 * k, k, 640 + 20 * k) * .50 + ring(at + .012, (1870, 2620)[k], .16, 650 + 10 * k) * (.95, 1.0)[k]
    else:                                                            # the last one hits something
        x = slash(at, 700, 8000, 0, 680) * .45 + ring(at, 1480, .42, 690) * 1.1 + metal(at, (233, 587, 941, 1613, 2741), .16, 695) * .34
    s = after(at)
    chop = np.sin(2 * np.pi * (118 + 20 * k) * s) * np.exp(-s / (.030 + .02 * (k == 2))) * on(at) * .60
    return room(x + chop, .3 + .3 * k, .16, 99 + k)


def steel_circle(a, b, near):
    u, climb = share(a, b), 2 ** (.9 * share(a, b))
    heavy = shape(saw(82 * climb * passing(0)) + saw(82.9 * climb * passing(0), .5), below(1100)) * (.14 + .10 * u)
    keen = sweep(2300 * climb * passing(1), 700, .3) * (.09 + .09 * u) + tone(740 * climb * passing(1)) * .05
    loud, _, shake = strain(900, 46)
    grind = noise(2300, 5200, 720) * loud * shake ** 2 * between(a, b, .1, .012) * .085
    out = at_ball(heavy, 0, a, b) + at_ball(keen, 1, a, b) + grind
    for i, n in enumerate(near):                                     # blade on blade
        out = out + ring(n, (2230, 3050)[i], .12, 730 + 9 * i) * (.65 + .2 * i) + metal(n, ((640, 1390, 2170), (810, 1720, 2660))[i], .06, 740 + i) * .22
    return out


def steel_merge(at, end):
    """A temple bell, struck once."""
    s = after(at)
    bell = sum(g * np.sin(2 * np.pi * 110 * f * s) * (1 + .3 * np.sin(2 * np.pi * w * s)) * np.exp(-s / d) for f, g, d, w in
               ((1, .34, 1.2, 1.1), (2, .24, 1.0, 1.7), (2.4, .20, .8, 2.3), (3, .13, .7, 2.9), (4, .13, .5, 3.7), (5.33, .08, .35, 4.1), (6.7, .06, .25, 5.3), (8.9, .04, .18, 6.1))) * on(at)
    fall = np.sin(2 * np.pi * np.cumsum(40 + 50 * np.exp(-s / .06)) / SR) * np.exp(-s / .22) * smooth(s / .004) * on(at) * .45
    return room(bell + fall + ring(at, 1240, .4, 750) * .7, 1.0, .26) * between(at - .001, end, .001, .05)


def steel_home(at):
    return metal(at, (880, 2110, 3300), .05, 760) * np.array([[.16], [.06]]) + ring(at + .10, 2620, .10, 765) * np.array([[.10], [.26]])


VOICES = {"storm": (storm_blue, storm_red, storm_circle, storm_merge, storm_home), "deep": (storm_blue, storm_red, storm_circle, deep_merge, storm_home),
          "thunder": (storm_blue, storm_red, storm_circle, thunder_merge, storm_home),
          "song": (song_blue, song_red, song_circle, song_merge, song_home),
          "steel": (steel_blue, steel_red, steel_circle, steel_merge, steel_home)}


LEVEL = {"storm": (.95, .88, .80, .92, 1), "deep": (.95, .88, .80, 1., 1), "thunder": (.95, .88, .80, 1., 1), "song": (1.05, .85, .88, .95, 1), "steel": (.80, .58, .74, .78, .8)}      # so the sets are equally loud, and purple beats them all


def pick(voice):
    """One set for everything, or a mix: {"blue": "storm", "red": "steel", "circle": "steel", "merge": "song", "home": "song"}."""
    def level(name, i):
        return lambda *a: VOICES[name][i](*a) * LEVEL[name][i]
    names = [voice if isinstance(voice, str) else voice[p] for p in ("blue", "red", "circle", "merge", "home")]
    return [level(name, i) for i, name in enumerate(names)]
