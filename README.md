# Hollow Purple

Gojo's Hollow Purple from Jujutsu Kaisen, done with a hand made of about 150,000 specks of dust. Blue pulls them in, red pushes them out, and the two are squeezed together until they fire. A 7 second video that loops, with sound, in plain Python.

![A dust hand squeezes a blue and a red ball together, fires a purple blast, and is rebuilt from what is left](docs/preview.gif)

**[See it on my site](https://ericsamuel.dev/hollow-purple)**

## Run it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reel.py --draft           # half size, under a minute
python reel.py                   # full 1080x1920 video with sound, plus a cover
python reel.py --look            # just the subject, from three sides
```

Everything lands in `out/`.

## How it works

- **The hand** is a skeleton with skin made of points. The points sit in rings, so it looks like a laser scanner is sweeping over it.
- **The movement** is a list of short functions in `scene.py`, one per beat. They run in order, and each one says where the dust should go.
- **The dust** never flies at random. Every speck has a planned place in each shape: a ringed ball, a ball of spikes, a ring of light, a tunnel. It chases that place like it is on a spring.
- **The ending** is one unbroken move. The tunnel of the blast slows down, stands up, and tightens into the hand.
- **The boxes** are the real positions of 84 tracked points, with their distance from the camera. The dotted lines show where each one goes next.
- **The code on screen** is the real source with real line numbers. The function running right now is always at the top.
- **The sound** is math too. Blue is water, red is lightning, and you hear each one from where it is on the screen. Set `VOICE` in `scene.py` to `song` for a choir and brass, or `steel` for a magnet and a blade.

| File | What it does |
|---|---|
| `hand.py`, `subject.py` | The hand: its bones, skin and poses |
| `scene.py` | What happens, the camera and the sound cues |
| `engine.py` | The physics |
| `draw.py` | Dust, boxes, wires, radar and the code panel |
| `sound.py`, `voices.py` | The sounds, and the voices of blue and red |
| `kit.py` | Shapes and small helpers |
| `reel.py`, `check.py` | Runs it all, writes the video and measures it |

To make it yours, change the times in `BEATS` in `scene.py`, or the angles in `POSES` in `hand.py`.

---

Made by [Eric Samuel](https://ericsamuel.dev). If you like it, a star would make my day.

The code-wired-to-the-picture look is inspired by [@terneinchernaja](https://www.instagram.com/reel/DhksokquSJ3/). All code here is original and under the MIT License. Hollow Purple and Jujutsu Kaisen belong to Gege Akutami and Shueisha. This is a fan project and is not connected to them.
