"""Builds every WAV in sounds/ (needs numpy + scipy; the finished files ship with the game, so players do not need scipy).

    py -3.13 make_sounds.py            # (re)build all sounds that are missing
    py -3.13 make_sounds.py --force    # rebuild everything

The ghost's voice is a small formant synthesiser: a pulsing glottal source (high, wobbling female pitch, breath noise)
pushed through vowel resonances ("ee" for the giggles, "aa" for the wail), then rendered at four distances:
    __near  dry and bright            __mid   duller, with a short room tail
    __far   dark, long corridor echo  __muf   heavily muffled (used while the player hides in a cupboard)
Drop your own recordings into sounds/ under the same names and the game uses them instead.
"""
import os
import sys
import wave

import numpy as np
from scipy import signal

SR = 22050
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sounds")
rng = np.random.default_rng(1307)


# ------------------------------------------------------------------ basics
def T(sec):
    return np.arange(int(SR * sec)) / SR


def noise(sec):
    return rng.standard_normal(int(SR * sec)).astype(np.float64)


def lp(x, fc, order=2):
    b, a = signal.butter(order, min(fc, SR * 0.45) / (SR / 2), "low")
    return signal.lfilter(b, a, x)


def hp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), "high")
    return signal.lfilter(b, a, x)


def bp(x, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (SR / 2), min(hi, SR * 0.45) / (SR / 2)], "band")
    return signal.lfilter(b, a, x)


def resonator(x, f, bw):
    r = np.exp(-np.pi * bw / SR)
    a = [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r]
    return signal.lfilter([1 - r], a, x)


def norm(x, peak=0.9):
    m = np.max(np.abs(x)) or 1.0
    return x / m * peak


def env(n, attack, release):
    e = np.ones(n)
    a, r = max(1, int(SR * attack)), max(1, int(SR * release))
    e[:a] *= np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def reverb(x, tail, wet, damp=3500.0, pre=0.012):
    """Convolution reverb with a synthetic impulse response: decaying noise that gets duller as it dies."""
    n = int(SR * tail)
    t = np.arange(n) / SR
    ir = noise(tail) * np.exp(-t * (6.9 / tail))
    ir = lp(ir, damp) * 0.6 + lp(ir, damp / 3) * 0.6
    ir[: int(SR * pre)] = 0
    ir[0] = 1.0
    wetsig = np.pad(signal.fftconvolve(x, ir), (0, 1))[: len(x) + n]
    wetsig = wetsig / (np.max(np.abs(wetsig)) or 1) * np.max(np.abs(x))
    dry = np.concatenate([x, np.zeros(n)])
    return dry * (1 - wet) + wetsig * wet


def trim(x, thresh=0.002):
    idx = np.where(np.abs(x) > thresh)[0]
    return x[: idx[-1] + int(SR * 0.05)] if len(idx) else x


def save(name, x, peak=0.9):
    x = norm(trim(x), peak) if peak else x
    os.makedirs(OUT, exist_ok=True)
    pcm = (np.clip(x, -1, 1) * 32000).astype(np.int16)
    with wave.open(os.path.join(OUT, name + ".wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def loopable(x, fade=1.0):
    """Cross-fade the tail into the head so the loop has no seam."""
    f = int(SR * fade)
    body = x[:-f].copy()
    body[:f] = body[:f] * np.linspace(0, 1, f) + x[-f:] * np.linspace(1, 0, f)
    return body


def distances(x, name, near=1.0, mid=0.8, far=0.55, muf=0.7, tails=(0.9, 2.6)):
    """Write the four distance versions of a dry sound."""
    x = x / (np.max(np.abs(x)) or 1)
    save(name + "__near", reverb(x, 0.5, 0.12, 5000) * near)
    save(name + "__mid", reverb(lp(x, 3600), tails[0], 0.28, 3200) * mid)
    save(name + "__far", reverb(lp(hp(x, 180), 1900), tails[1], 0.62, 2200) * far)
    save(name + "__muf", reverb(lp(x, 650, 3), 0.35, 0.18, 900) * muf)


# ------------------------------------------------------------------ the voice
VOWELS = {                 # (frequency, bandwidth, gain) for three formants
    "i": ((310, 70, 1.0), (2250, 130, 0.55), (3000, 200, 0.25)),
    "a": ((780, 90, 1.0), (1250, 110, 0.6), (2650, 180, 0.3)),
    "e": ((480, 80, 1.0), (1900, 120, 0.55), (2750, 190, 0.28)),
    "o": ((460, 80, 1.0), (850, 100, 0.5), (2600, 190, 0.2)),
}


def voice(f0, vowel="i", breath=0.25, rough=0.0, morph=None):
    """f0: per-sample pitch contour in Hz. morph: (second_vowel, per-sample 0..1 blend)."""
    n = len(f0)
    ph = np.cumsum(f0 / SR)
    ph = ph + 0.012 * np.cumsum(rng.standard_normal(n)) / np.sqrt(np.arange(1, n + 1))   # slight jitter
    src = 2 * (ph % 1.0) - 1                                                              # sawtooth glottal source
    src = np.diff(src, prepend=0)                                                         # pulse-like (differentiated)
    src = src / (np.max(np.abs(src)) or 1)
    if rough:
        src = np.tanh(src * (1 + 4 * rough)) + rough * 0.4 * np.sign(np.sin(2 * np.pi * 70 * np.arange(n) / SR)) * src
    src = src + breath * rng.standard_normal(n) * 0.6

    def tract(v):
        return sum(resonator(src, f, bw) * g for f, bw, g in VOWELS[v])

    y = tract(vowel)
    if morph is not None:
        v2, w = morph
        y = y * (1 - w) + tract(v2) * w
    return y


def pitch(n, f_start, f_end, vib=5.5, depth=0.035, drift=0.0):
    t = np.arange(n) / SR
    base = np.linspace(f_start, f_end, n)
    wob = 1 + depth * np.sin(2 * np.pi * vib * t + rng.uniform(0, 6)) + drift * np.sin(2 * np.pi * 0.9 * t)
    return base * wob


def syllable(f_start, f_end, dur, vowel="i", breath=0.3, rough=0.0, vol=1.0, attack=0.03):
    n = int(SR * dur)
    y = voice(pitch(n, f_start, f_end, 6.5, 0.04), vowel, breath, rough)
    e = np.sin(np.linspace(0, np.pi, n)) ** 0.8
    e *= np.minimum(1, np.arange(n) / (SR * attack))
    return y * e * vol


def sequence(parts):
    """parts: list of (offset_seconds, array)."""
    end = max(int(SR * o) + len(a) for o, a in parts)
    out = np.zeros(end)
    for o, a in parts:
        i = int(SR * o)
        out[i:i + len(a)] += a
    return out


def shimmer(x, amount=0.25):
    """The 'not quite human' layer: a faint detuned copy an octave up plus a slow ring-mod wobble."""
    n = len(x)
    up = signal.resample(x, n // 2)
    up = np.concatenate([up, np.zeros(n - len(up))])
    t = np.arange(n) / SR
    return x * (1 - amount * 0.5) + up * amount * 0.6 + x * np.sin(2 * np.pi * 37 * t) * amount * 0.25


def giggle(n_syl, f_hi, rush, breath=0.45, vol=1.0):
    """Soft 'hi-hi-hi-hi' - a falling little phrase that speeds up and fades."""
    parts, t0 = [], 0.0
    for k in range(n_syl):
        dur = max(0.07, 0.17 - 0.012 * k * rush)
        a = syllable(f_hi * (1.0 - 0.04 * k) * rng.uniform(0.97, 1.04), f_hi * (0.80 - 0.03 * k), dur, "i", breath, 0.0,
                     vol * (1 - 0.07 * k))
        parts.append((t0, a))
        t0 += dur + max(0.04, 0.085 - 0.006 * k * rush)
    return shimmer(sequence(parts), 0.18)


def long_laugh(f_hi, rise=1.0):
    """The classic drawn-out kind: staccato 'hi hi hi hi' climbing in pitch, then one long falling wail."""
    parts, t0 = [], 0.0
    for k in range(6):
        dur = 0.15
        a = syllable(f_hi * (0.88 + 0.045 * k * rise), f_hi * (0.78 + 0.045 * k * rise), dur, "i", 0.35, 0.05, 0.75 + 0.05 * k)
        parts.append((t0, a))
        t0 += dur + 0.075
    wl = 2.3
    n = int(SR * wl)
    t = np.arange(n) / SR
    f = pitch(n, f_hi * 1.18, f_hi * 0.55, 5.2, 0.05 + 0.04 * t / wl, 0.02)
    w = np.clip(t / (wl * 0.55), 0, 1)
    y = voice(f, "i", 0.28, 0.1, ("a", w))
    y = y * np.minimum(1, t / 0.12) * np.exp(-((t / wl) ** 2) * 2.2) * (0.85 + 0.15 * np.sin(2 * np.pi * 8 * t))
    parts.append((t0 + 0.02, y * 1.1))
    return shimmer(sequence(parts), 0.3)


def sudden_laugh(f_hi):
    """A harsh, startling 'HAA-hi-hi-hiiii' with almost no build-up."""
    parts = [(0.0, syllable(f_hi * 0.85, f_hi * 0.7, 0.26, "a", 0.2, 0.55, 1.3, 0.008))]
    t0 = 0.30
    for k in range(4):
        parts.append((t0, syllable(f_hi * (1.0 - 0.05 * k), f_hi * (0.8 - 0.05 * k), 0.13, "e", 0.3, 0.3, 1.0 - 0.1 * k, 0.01)))
        t0 += 0.20
    n = int(SR * 0.9)
    t = np.arange(n) / SR
    y = voice(pitch(n, f_hi * 1.05, f_hi * 0.6, 7, 0.06), "i", 0.3, 0.25, ("o", np.clip(t / 0.9, 0, 1)))
    parts.append((t0, y * np.exp(-t * 2.2) * np.minimum(1, t / 0.02)))
    return np.tanh(shimmer(sequence(parts), 0.25) * 1.6)


def wail(f_hi):
    """A long, hollow, wavering wail with a second voice sliding underneath."""
    wl = 5.2
    n = int(SR * wl)
    t = np.arange(n) / SR
    f1 = pitch(n, f_hi * 0.8, f_hi * 1.25, 4.6, 0.045, 0.03)
    f1 = np.where(t > wl * 0.6, f1 * np.linspace(1, 0.55, n), f1)
    y1 = voice(f1, "o", 0.35, 0.05, ("i", np.clip(np.sin(np.pi * t / wl), 0, 1)))
    y2 = voice(f1 * 0.5 * (1 + 0.01 * np.sin(2 * np.pi * 0.5 * t)), "a", 0.5, 0.0) * 0.4
    e = np.sin(np.pi * np.clip(t / wl, 0, 1)) ** 1.2 * (0.8 + 0.2 * np.sin(2 * np.pi * 3.1 * t))
    return shimmer((y1 + y2) * e, 0.3)


def whisper_voice(words, base=2500):
    """Unvoiced speech-like whispering: bursts of band-limited noise with moving vowel resonances."""
    parts, t0 = [], 0.0
    for dur, vow in words:
        n = int(SR * dur)
        x = noise(dur)
        v = VOWELS[vow]
        y = sum(resonator(x, f * 1.05, bw * 2.5) * g for f, bw, g in v)
        y = y + 0.4 * hp(noise(dur), 4500) * np.hanning(n)                      # the 's'
        e = np.hanning(n) ** 0.7
        parts.append((t0, y * e))
        t0 += dur * 0.85
    return sequence(parts)


def breathing(cycles=2, slow=1.0):
    parts, t0 = [], 0.0
    for k in range(cycles):
        for d, lo, hi in ((0.9 * slow, 600, 3800), (1.2 * slow, 350, 2400)):         # inhale, exhale
            n = int(SR * d)
            x = bp(noise(d), lo, hi)
            e = np.hanning(n) ** 1.4 * (0.9 + 0.1 * np.sin(2 * np.pi * 9 * np.arange(n) / SR))
            parts.append((t0, x * e * (0.8 if d < 1.0 * slow else 1.0)))
            t0 += d * 0.95
        t0 += 0.25
    return sequence(parts) + 0.0


# ------------------------------------------------------------------ ambience
def amb_wind(sec=22.0):
    t = T(sec)
    gust = 0.45 + 0.55 * (np.sin(2 * np.pi * 0.085 * t + 1) * 0.5 + 0.5) ** 2 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * t) ** 2)
    base = lp(noise(sec), 420) * 4.0 * gust
    whistle = np.zeros(len(t))
    for fc, lfo, a in ((820, 0.047, 0.7), (1310, 0.031, 0.45), (610, 0.061, 0.5)):          # wind in broken window frames
        f = fc * (1 + 0.18 * np.sin(2 * np.pi * lfo * t + fc))
        n = noise(sec)
        w = np.zeros(len(t))
        for k in range(0, len(t), 2048):                                                # retune a resonator block by block
            seg = n[k:k + 2048]
            w[k:k + len(seg)] = resonator(seg, f[k], 40)[:len(seg)]
        whistle += w * a
    whistle = whistle / (np.max(np.abs(whistle)) or 1) * 0.5 * (gust ** 2)
    x = base + whistle
    x = reverb(x, 1.6, 0.35, 2500)[:len(t) + int(SR * 1.0)]
    return norm(loopable(x[: len(t) + int(SR * 1.0)], 1.0), 0.7)


def amb_room(sec=18.0):
    t = T(sec)
    x = lp(noise(sec), 160) * 5 * (0.7 + 0.3 * np.sin(2 * np.pi * 0.13 * t))
    x += 0.15 * np.sin(2 * np.pi * 50 * t) + 0.08 * np.sin(2 * np.pi * 100 * t)                        # fluorescent-transformer hum
    x += 0.05 * hp(noise(sec), 6000) * (0.4 + 0.6 * (np.sin(2 * np.pi * 0.07 * t) > 0.8))
    return norm(x, 0.6)                                                                              # integer cycles -> seamless


def amb_pad(sec=26.0):
    t = T(sec)
    x = np.zeros(len(t))
    for f, a, lfo in ((41.2, 1.0, 0.04), (43.65, 0.8, 0.057), (82.4, 0.35, 0.071), (61.7, 0.3, 0.033)):   # E1/F1 clash + fifth-ish
        x += a * np.sin(2 * np.pi * f * t + 0.8 * np.sin(2 * np.pi * lfo * t)) * (0.7 + 0.3 * np.sin(2 * np.pi * lfo * 1.7 * t))
    for f, lfo in ((739.99, 0.021), (1108.7, 0.017)):                                                  # faint glassy overtone
        x += 0.035 * np.sin(2 * np.pi * f * t) * (np.sin(2 * np.pi * lfo * t) > 0.3)
    x = reverb(x, 2.2, 0.4, 1800)[: len(t) + int(SR * 1.5)]
    return norm(loopable(x, 1.5), 0.6)


def drone_near(sec=8.0):
    t = T(sec)
    x = (np.sin(2 * np.pi * 36 * t) + np.sin(2 * np.pi * 37.5 * t) + 0.5 * np.sin(2 * np.pi * 72.6 * t)
         + 0.25 * np.sin(2 * np.pi * 108.9 * t + 0.4 * np.sin(2 * np.pi * 0.25 * t)))
    return norm(x * (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t)), 0.8)


def heart(period):
    n = int(SR * period)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for s, a in ((0.0, 1.0), (period * 0.31, 0.72)):
        tt = np.clip(t - s, 0, None)
        y += np.sin(2 * np.pi * (55 - 12 * np.minimum(tt, 0.1) * 5) * tt) * np.exp(-tt * 16) * (t >= s) * a
    return norm(y, 0.9)


def one_shot_bang(vol_tail=3.2):
    t = T(0.9)
    x = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 9) + lp(noise(0.9), 700) * np.exp(-t * 14) * 1.5
    x += 0.5 * bp(noise(0.9), 1200, 3500) * np.exp(-t * 30)
    return reverb(x, vol_tail, 0.55, 2400)


def one_shot_metal(sec=2.4):
    t = T(sec)
    x = np.zeros(len(t))
    for f, d, a in ((312, 3.0, 0.7), (471, 3.6, 0.5), (744, 4.0, 0.35), (1180, 6.0, 0.25)):
        x += np.sin(2 * np.pi * f * t * (1 + 0.004 * np.sin(2 * np.pi * 3 * t))) * np.exp(-t * d) * a
    x += bp(noise(sec), 2000, 6000) * np.exp(-t * 40) * 0.5
    return reverb(x * env(len(t), 0.002, 0.5), 3.0, 0.6, 2800)


def one_shot_creak(sec=2.2):
    t = T(sec)
    f = 230 + 150 * np.sin(np.pi * t / sec) + 24 * np.sin(2 * np.pi * 8 * t)
    x = (2 * ((np.cumsum(f) / SR) % 1) - 1) * 0.5
    x = bp(x, 180, 1500) * 1.4 + bp(noise(sec), 200, 1000) * 0.6
    x *= env(len(t), 0.2, 0.7) * (0.6 + 0.4 * np.sin(2 * np.pi * 5.5 * t) ** 2)
    return reverb(x, 2.4, 0.45, 2200)


def one_shot_steps(n=5):
    parts = []
    t0 = 0.0
    for k in range(n):
        t = T(0.2)
        s = np.sin(2 * np.pi * 85 * t) * np.exp(-t * 34) + lp(noise(0.2), 800) * np.exp(-t * 26) * 1.6
        parts.append((t0, s * (1 - 0.1 * k)))
        t0 += 0.56 + rng.uniform(-0.04, 0.05)
    return reverb(sequence(parts), 3.6, 0.7, 2000)


def one_shot_scratch(sec=1.6):
    t = T(sec)
    x = bp(noise(sec), 2500, 7000) * (np.sin(2 * np.pi * 6 * t) > 0.1) * np.hanning(len(t)) * 0.6
    return reverb(x, 1.8, 0.4, 3000)


def one_shot_tap(sec=1.2):
    parts = []
    for off in (0.0, 0.31, 0.5):
        t = T(0.1)
        parts.append((off, np.sin(2 * np.pi * 420 * t) * np.exp(-t * 55) + lp(noise(0.1), 1500) * np.exp(-t * 60) * 0.5))
    return reverb(sequence(parts), 2.0, 0.5, 2600)


def one_shot_drip():
    t = T(0.25)
    x = np.sin(2 * np.pi * (1300 - 2600 * t) * t) * np.exp(-t * 22)
    return reverb(x, 2.8, 0.7, 3000)


# ------------------------------------------------------------------ build
def build(force=False):
    os.makedirs(OUT, exist_ok=True)
    if not force and os.path.exists(os.path.join(OUT, "ghost_laugh_long_a__far.wav")):
        return False
    print("building sounds/ ... (a minute or so)")
    # --- laughs, three voices of slightly different pitch so no two sound alike
    distances(giggle(5, 760, 1.0, vol=0.8), "ghost_giggle_a", near=0.55, mid=0.5, far=0.5)
    distances(giggle(7, 690, 1.6, 0.55), "ghost_giggle_b", near=0.55, mid=0.5, far=0.5)
    distances(giggle(4, 840, 0.7, 0.4), "ghost_giggle_c", near=0.55, mid=0.5, far=0.5)
    distances(long_laugh(620), "ghost_laugh_long_a")
    distances(long_laugh(700, 1.2), "ghost_laugh_long_b")
    distances(sudden_laugh(660), "ghost_laugh_sudden", near=1.0, mid=0.85)
    distances(wail(560), "ghost_wail", near=0.85, mid=0.75, far=0.5, tails=(1.2, 3.2))
    # --- whispers and breathing
    distances(whisper_voice([(0.35, "i"), (0.4, "a"), (0.5, "o"), (0.7, "e")]), "ghost_whisper_a", near=0.8, far=0.5)
    distances(whisper_voice([(0.6, "o"), (0.35, "i"), (0.35, "i"), (0.8, "a")]), "ghost_whisper_b", near=0.8, far=0.5)
    distances(breathing(2), "ghost_breath_a", near=0.8, far=0.45)
    distances(breathing(2, 1.25), "ghost_breath_b", near=0.8, far=0.45)
    # --- the school itself
    save("amb_wind", amb_wind(), 0.0)
    save("amb_wind__muf", lp(amb_wind(), 500, 3) * 0.9, 0.0)
    save("amb_room", amb_room(), 0.0)
    save("amb_pad", amb_pad(), 0.0)
    save("amb_pad__muf", lp(amb_pad(), 420, 3), 0.0)
    save("amb_drone_near", drone_near(), 0.0)
    save("amb_heart", heart(0.85), 0.0)
    save("amb_heart_fast", heart(0.56), 0.0)
    for i in range(2):
        save("amb_door_far_%s" % "ab"[i], one_shot_bang(2.6 + 1.4 * i))
        save("amb_metal_%s" % "ab"[i], one_shot_metal(2.0 + 0.8 * i))
    save("amb_creak_far", one_shot_creak())
    save("amb_steps_far", one_shot_steps())
    save("amb_scratch_far", one_shot_scratch())
    save("amb_tap_far", one_shot_tap())
    print("done:", len(os.listdir(OUT)), "files in", OUT)
    return True


# ------------------------------------------------------------------ doors and searching (second batch)
def door_creak(sec, base, wobble, stick=0.5):
    """A rusty hinge: a squealing sawtooth whose pitch drifts, chopped by stick-slip, over a low wooden groan."""
    n = int(SR * sec)
    t = np.arange(n) / SR
    drift = np.cumsum(rng.standard_normal(n)) / np.sqrt(n) * 0.55
    f = base * (1 + 0.45 * np.sin(np.pi * t / sec) + wobble * np.sin(2 * np.pi * 3.1 * t)) * (1 + 0.12 * drift)
    sq = 2 * ((np.cumsum(f) / SR) % 1) - 1
    slip = 0.55 + 0.45 * np.sign(np.sin(2 * np.pi * (11 + 6 * np.sin(2 * np.pi * 0.7 * t)) * t)) * (rng.random(n) > 0.0)
    slip = lp(slip, 60) * (0.7 + 0.3 * np.sin(2 * np.pi * 2.3 * t + 1.0) ** 2)
    sq = bp(sq, 500, 3200) * slip
    groan = lp(noise(sec), 260) * 5 * (0.5 + 0.5 * np.sin(2 * np.pi * 5.0 * t) ** 2)
    e = np.sin(np.pi * np.clip(t / sec, 0, 1)) ** 0.7 * np.minimum(1, t / 0.06)
    x = (sq * 1.1 + groan * stick) * e
    return reverb(x, 1.1, 0.22, 3000)


def door_close_sound(base):
    cr = door_creak(0.75, base * 1.05, 0.05, 0.4)[: int(SR * 0.75)]
    t = T(0.35)
    thud = np.sin(2 * np.pi * 70 * t) * np.exp(-t * 20) + lp(noise(0.35), 600) * np.exp(-t * 24) * 1.4 + 0.3 * bp(noise(0.35), 1500, 3500) * np.exp(-t * 90)
    return sequence([(0.0, cr * 0.8), (0.62, thud * 1.1)])


def drawer_slide(sec=0.9):
    """A wooden drawer dragged open: gritty scraping that ends in a dull knock."""
    t = T(sec)
    x = bp(noise(sec), 250, 2200) * (0.4 + 0.6 * np.abs(np.sin(2 * np.pi * 9 * t))) * np.sin(np.pi * np.clip(t / (sec * 0.8), 0, 1)) * 1.6
    k = T(0.2)
    knock = (np.sin(2 * np.pi * 120 * k) * np.exp(-k * 35) + lp(noise(0.2), 700) * np.exp(-k * 30)) * 0.9
    return sequence([(0.0, x), (sec * 0.8, knock)])


def cupboard_open_sound(sec=1.1):
    cr = door_creak(sec * 0.8, 210, 0.04, 0.5)
    t = T(0.3)
    hollow = (np.sin(2 * np.pi * 95 * t) * np.exp(-t * 14) + lp(noise(0.3), 450) * np.exp(-t * 18)) * 0.8
    return sequence([(0.0, cr[: int(SR * sec * 0.8)] * 0.8), (sec * 0.7, hollow)])


def rummage_paper(sec=1.3):
    t = T(sec)
    bursts = lp(np.abs(noise(sec)), 18) * 9
    bursts = np.clip(bursts, 0, 1) ** 2
    x = (hp(noise(sec), 2500) * 0.8 + bp(noise(sec), 800, 2500) * 0.5) * bursts * np.hanning(len(t)) ** 0.5
    return x * 1.6


def rummage_clink(sec=1.4):
    parts = []
    for off in sorted(rng.uniform(0.0, sec - 0.4, 5)):
        t = T(0.35)
        f = rng.uniform(1800, 4200)
        parts.append((off, (np.sin(2 * np.pi * f * t) * np.exp(-t * rng.uniform(14, 28)) + 0.4 * np.sin(2 * np.pi * f * 1.52 * t) * np.exp(-t * 35)) * rng.uniform(0.3, 0.8)))
    base = rummage_paper(sec) * 0.45
    return sequence([(0, base)] + parts)


def rummage_cloth(sec=1.5):
    t = T(sec)
    x = lp(noise(sec), 1100) * (0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 2.6 * t + 0.3))) * np.hanning(len(t)) ** 0.6 * 2.5
    return x + rummage_paper(sec) * 0.35


def nothing_here(sec=0.7):
    t = T(sec)
    x = lp(noise(sec), 500) * np.exp(-t * 7) * 1.5 + np.sin(2 * np.pi * 80 * t) * np.exp(-t * 18) * 0.5
    return x + 0.12 * hp(noise(sec), 5000) * np.exp(-t * 9)


def build_extra(force=False):
    if not force and os.path.exists(os.path.join(OUT, "door_creak_a.wav")):
        return False
    for i, (base, wob) in enumerate(((330, 0.05), (260, 0.09), (410, 0.04))):      # synthesised fallback (only if no recording)
        for nm, fn in (("door_creak_", lambda: door_creak((1.9, 2.4, 1.6)[i], base, wob)), ("door_close_", lambda: door_close_sound(base))):
            if force or not os.path.exists(os.path.join(OUT, nm + "abc"[i] + ".wav")):
                save(nm + "abc"[i], fn())
    for i in range(2):
        save("search_drawer_" + "ab"[i], drawer_slide((0.9, 1.15)[i]))
        save("search_cupboard_" + "ab"[i], cupboard_open_sound((1.1, 1.4)[i]))
    for nm, fn in (("paper", rummage_paper), ("clink", rummage_clink), ("cloth", rummage_cloth)):
        for v in "ab":
            save("rummage_%s_%s" % (nm, v), fn())
    for v in "ab":
        save("search_empty_" + v, nothing_here())
    return True


if __name__ == "__main__":
    build("--force" in sys.argv)
    build_extra("--force" in sys.argv)
