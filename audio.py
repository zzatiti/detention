"""Sound for the school: everything is synthesised with numpy (no audio files needed).

The game engine just appends event names to game.events ("gstep", "key", "hide_desk", ...);
Audio.handle() turns each one into a sound, panned left/right by where it happens and
quieter with distance. If no audio device exists the game still runs, silently.

Design rule from the brief: the ghost's sounds tell you it is NEAR (louder, heartbeat, drone)
but never give away exactly where it is (its direction is blurred with random jitter).
"""
import math
import os
import random

import numpy as np
import pygame

from world import line_of_sight

SR = 22050
SOUND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
_rng = np.random.default_rng(7)


# ------------------------------------------------------------------ synthesis
def _t(sec):
    return np.arange(int(SR * sec)) / SR


def _noise(sec):
    return _rng.uniform(-1, 1, int(SR * sec)).astype(np.float32)


def _lowpass(x, cutoff):
    k = max(2, int(SR / cutoff))
    kernel = np.exp(-np.arange(k * 4) / k).astype(np.float32)
    return np.convolve(x, kernel / kernel.sum(), mode="same")


def _bandpass(x, lo, hi):
    return _lowpass(x, hi) - _lowpass(x, lo)


def _env(n, attack=0.005, release=0.1):
    e = np.ones(n, np.float32)
    a, r = max(1, int(SR * attack)), max(1, int(SR * release))
    e[:a] *= np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def _snd(mono, gain=0.8):
    m = np.clip(mono * gain, -1, 1)
    st = np.repeat((m * 32000).astype(np.int16)[:, None], 2, axis=1)
    return pygame.mixer.Sound(buffer=np.ascontiguousarray(st).tobytes())


def _stereo_snd(left, right, gain=0.8):
    st = np.stack([np.clip(left * gain, -1, 1), np.clip(right * gain, -1, 1)], 1)
    return pygame.mixer.Sound(buffer=np.ascontiguousarray((st * 32000).astype(np.int16)).tobytes())


def make_all():
    S = {}
    t = _t(0.16)
    for i, tone in enumerate((95, 80)):                          # two footstep variants
        thud = np.sin(2 * np.pi * tone * t) * np.exp(-t * 38)
        scuff = _lowpass(_noise(0.16), 900) * np.exp(-t * 30) * 2.2
        S["step%d" % i] = _snd(thud + scuff, 0.9)
    t = _t(0.6)                                                    # ghost landing: heavy wet cloth thump
    thump = np.sin(2 * np.pi * 52 * t) * np.exp(-t * 9) + 0.5 * np.sin(2 * np.pi * 104 * t) * np.exp(-t * 16)
    slap = _lowpass(_noise(0.6), 500) * np.exp(-t * 14) * 2.5
    drag = _bandpass(_noise(0.6), 200, 1400) * np.exp(-((t - 0.18) / 0.12) ** 2) * 1.2
    S["ghost_land"] = _snd((thump + slap + drag) * _env(len(t), 0.002, 0.2), 0.9)
    t = _t(0.05)
    S["click"] = _snd(np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 160) + _noise(0.05) * np.exp(-t * 120) * 0.4, 0.8)
    t = _t(0.9)                                                    # door creak: swept band-pass noise + wobble
    sweep = np.sin(2 * np.pi * (170 + 130 * t + 25 * np.sin(2 * np.pi * 9 * t)) * t)
    S["creak"] = _snd((sweep * 0.4 + _bandpass(_noise(0.9), 150, 900) * 1.6) * _env(len(t), 0.08, 0.3) *
                      (0.6 + 0.4 * np.sin(2 * np.pi * 7 * t) ** 2), 0.8)
    t = _t(0.25)
    S["close"] = _snd((np.sin(2 * np.pi * 70 * t) * np.exp(-t * 22) + _lowpass(_noise(0.25), 700) * np.exp(-t * 25)) * 1.2, 0.9)
    t = _t(0.6)                                                    # desk scrape
    S["scrape"] = _snd(_bandpass(_noise(0.6), 120, 1100) * _env(len(t), 0.05, 0.25) * (0.5 + 0.5 * np.sin(2 * np.pi * 11 * t) ** 2) * 3, 0.7)
    t = _t(0.45)                                                   # rummaging / rustling paper
    pops = (np.sin(2 * np.pi * 3 * t * 7) > 0.2).astype(np.float32)
    S["rustle"] = _snd(_bandpass(_noise(0.45), 1500, 6000) * _env(len(t), 0.01, 0.15) * (0.4 + 0.6 * _lowpass(pops, 60)) * 2.4, 0.6)
    S["drawer"] = _snd(_bandpass(_noise(0.5), 100, 800) * _env(len(_t(0.5)), 0.04, 0.2) * 3, 0.7)
    t = _t(1.2)                                                    # key pickup: bright metallic chime
    ring = sum(np.sin(2 * np.pi * f * t) * np.exp(-t * d) * a
               for f, d, a in ((2093, 5, 0.5), (3136, 7, 0.35), (4186, 9, 0.25), (1568, 4, 0.4)))
    S["key"] = _snd(ring * _env(len(t), 0.001, 0.4), 0.7)
    t = _t(0.3)
    S["nothing"] = _snd((np.sin(2 * np.pi * 120 * t) * np.exp(-t * 20) + _lowpass(_noise(0.3), 800) * np.exp(-t * 18)) * 0.8, 0.6)
    t = _t(0.7)                                                    # door handle rattled
    rat = np.zeros(len(t), np.float32)
    for k in range(7):
        i = int(SR * (0.02 + 0.08 * k + 0.01 * (k % 2)))
        seg = np.exp(-_t(0.05) * 90) * np.sin(2 * np.pi * (700 + 60 * k) * _t(0.05))
        rat[i:i + len(seg)] += seg
    S["rattle"] = _snd(rat + _lowpass(_noise(0.7), 300) * 0.3 * _env(len(t), 0.1, 0.4), 0.8)
    t = _t(1.8)                                                    # ghost whisper / moan
    form = _bandpass(_noise(1.8), 700, 1300) + 0.7 * _bandpass(_noise(1.8), 1800, 2800)
    S["whisper"] = _snd(form * (0.5 + 0.5 * np.sin(2 * np.pi * 4.3 * t) ** 2) * _env(len(t), 0.5, 0.7) * 1.8 +
                        np.sin(2 * np.pi * (110 - 25 * t) * t) * 0.15 * _env(len(t), 0.4, 0.8), 0.7)
    t = _t(0.8)                                                    # knocks
    kn = np.zeros(len(t), np.float32)
    for off in (0.0, 0.22, 0.5):
        i = int(SR * off)
        seg = np.sin(2 * np.pi * 150 * _t(0.12)) * np.exp(-_t(0.12) * 45) + _lowpass(_noise(0.12), 600) * np.exp(-_t(0.12) * 40)
        kn[i:i + len(seg)] += seg
    S["knock"] = _snd(kn, 0.9)
    t = _t(1.3)                                                    # distant slam
    S["bang"] = _snd((np.sin(2 * np.pi * 45 * t) * np.exp(-t * 6) + _lowpass(_noise(1.3), 400) * np.exp(-t * 5) * 2) * _env(len(t), 0.002, 0.3), 0.9)
    t = _t(0.18)
    S["drip"] = _snd(np.sin(2 * np.pi * (1400 - 3500 * t) * t) * np.exp(-t * 28), 0.5)
    t = _t(1.1)                                                    # jump-scare shriek (only when caught)
    shr = np.sin(2 * np.pi * (650 + 900 * t + 120 * np.sin(2 * np.pi * 14 * t)) * t) * 0.5 + _noise(1.1) * 0.7
    S["scare"] = _snd(np.tanh(shr * 2.2) * _env(len(t), 0.01, 0.5), 0.9)
    t = _t(1.6)
    S["win"] = _snd(sum(np.sin(2 * np.pi * f * t) * a for f, a in ((392, 1.0), (494, 0.8), (587, 0.7))) * _env(len(t), 0.2, 0.9) * 0.3, 0.6)
    # loops
    t = _t(0.85)
    beat = sum(np.sin(2 * np.pi * 52 * np.clip(t - s, 0, None)) * np.exp(-np.clip(t - s, 0, None) * 18) * (t >= s) * a
               for s, a in ((0.0, 1.0), (0.26, 0.7)))
    S["heart"] = _snd(beat, 0.9)
    t = _t(4.0)
    S["drone"] = _snd((np.sin(2 * np.pi * 48 * t) + np.sin(2 * np.pi * 49.5 * t) + 0.4 * np.sin(2 * np.pi * 96 * t)) * 0.35, 0.8)
    n = _lowpass(_noise(7.0), 260) * 5.0                           # hallway air: low rumble + slow gusts, seam crossfaded
    n = n * (0.65 + 0.35 * np.sin(2 * np.pi * 0.31 * _t(7.0)) ** 2)
    fade = int(SR * 1.0)
    loop = n[:-fade].copy()
    loop[:fade] = loop[:fade] * np.linspace(0, 1, fade) + n[-fade:] * np.linspace(1, 0, fade)
    S["air"] = _snd(loop, 0.5)
    return S


# --------------------------------------------------------------------- player
LAUGHS = {             # type -> files (each exists as name__near / __mid / __far / __muf in sounds/)
    "giggle": ["ghost_giggle_a", "ghost_giggle_b", "ghost_giggle_c"],
    "long": ["ghost_laugh_long_a", "ghost_laugh_long_b"],
    "sudden": ["ghost_laugh_sudden"],
    "wail": ["ghost_wail"],
}
WHISPERS = ["ghost_whisper_a", "ghost_whisper_b"]
BREATHS = ["ghost_breath_a", "ghost_breath_b"]
AMBIENT_ONESHOTS = ["amb_door_far_a", "amb_door_far_b", "amb_metal_a", "amb_metal_b", "amb_creak_far",
                    "amb_steps_far", "amb_scratch_far", "amb_tap_far"]
DARKER = {"near": "mid", "mid": "far", "far": "far", "muf": "muf"}


def _load_dir():
    """Load every .wav in sounds/ (building them first if they are missing and scipy is available)."""
    if not os.path.exists(os.path.join(SOUND_DIR, "ghost_wail__far.wav")):
        try:
            import make_sounds
            make_sounds.build()
        except Exception as exc:
            print("(sounds/ is missing and could not be built: %s)" % exc)
    out = {}
    if os.path.isdir(SOUND_DIR):
        for f in os.listdir(SOUND_DIR):
            if f.lower().endswith((".wav", ".ogg")):
                try:
                    out[os.path.splitext(f)[0]] = pygame.mixer.Sound(os.path.join(SOUND_DIR, f))
                except Exception as exc:
                    print("(could not load %s: %s)" % (f, exc))
    return out


class Audio:
    def __init__(self):
        self.ok = False
        self.S = {}
        self.F = {}                            # files from sounds/
        self._step = 0
        self._next_ambient = 0.0
        self.vox = None                        # the ghost voice currently playing {ch, base, kind}
        self.t = 0.0
        self.next_laugh = 20.0
        self.next_breath = 30.0
        self.next_amb = 12.0
        self.last_state = None
        self.sm = {}                           # smoothed loop volumes
        try:
            pygame.mixer.init(SR, -16, 2, 512)
            pygame.mixer.set_num_channels(28)
            pygame.mixer.set_reserved(3)       # channel 0: ghost voice, 1: whispers / breathing, 2: doors (never starved)
            self.vch, self.wch, self.dch = pygame.mixer.Channel(0), pygame.mixer.Channel(1), pygame.mixer.Channel(2)
            self.S = make_all()
            self.F = _load_dir()
            self.loops = {}
            for name in ("air", "heart", "drone"):
                ch = self.S[name].play(loops=-1)
                ch.set_volume(0.0, 0.0)
                self.loops[name] = ch
            # seamless file loops (each one gets its own channel and is only ever faded, never restarted)
            for key, fn in (("wind", "amb_wind"), ("wind_m", "amb_wind__muf"), ("pad", "amb_pad"), ("pad_m", "amb_pad__muf"),
                            ("room", "amb_room"), ("bgm", "bgm_night"), ("bgm_m", "bgm_night__muf"), ("gdrone", "amb_drone_near"), ("hfast", "amb_heart_fast")):
                if fn in self.F:
                    ch = self.F[fn].play(loops=-1)
                    if ch is not None:
                        ch.set_volume(0.0, 0.0)
                        self.loops[key] = ch
            self.ok = True
        except Exception as exc:               # no sound card, headless box, ...
            print("(audio disabled: %s)" % exc)

    # ---- one-shots
    def play(self, name, vol=1.0, pan=0.0):
        if not self.ok or vol <= 0.01:
            return
        ch = self.S[name].play()
        if ch is not None:
            a = (pan + 1) * math.pi / 4
            ch.set_volume(min(1.0, vol) * math.cos(a), min(1.0, vol) * math.sin(a))

    def _pan_to(self, game, x, y, jitter=0.0):
        dx, dy = x - game.px, y - game.py
        rel = math.atan2(dy, dx) - game.angle
        return max(-1.0, min(1.0, math.sin(rel) + random.uniform(-jitter, jitter)))

    def _ghost_vol(self, game, reach=18.0):
        reach = reach * getattr(game, 'K', 1.0)
        d = game.ghost_dist()
        v = max(0.0, 1.0 - d / reach) ** 1.4
        if not game.ghost_sees:                       # walls muffle it
            if not line_of_sight(game.tall, game.pcell, game.gcell):
                v *= 0.55
        if game.hidden:
            v *= 0.8
        return v

    # ------------------------------------------------------- ghost voice (spatial)
    def _geom(self, game):
        """Where the ghost is relative to the player: metres, pan -1..1, behind (0..1), and whether walls are in the way."""
        K = getattr(game, "K", 1.0)
        dx, dy = game.gx - game.px, game.gy - game.py
        dm = math.hypot(dx, dy) / K
        rel = math.atan2(dy, dx) - game.angle
        pan = math.sin(rel)
        behind = max(0.0, -math.cos(rel))
        walled = (not game.ghost_sees) and not line_of_sight(game.tall, game.pcell, game.gcell)
        return dm, pan, behind, walled

    def _variant(self, game, dm, behind, walled):
        """Pick the pre-rendered distance version. Hiding muffles everything; behind you / through walls is darker."""
        if game.hidden:
            return "muf"
        v = "far" if dm > 17 else "mid" if dm > 8 else "near"
        if behind > 0.35 or walled:
            v = DARKER[v]
        return v

    def _vox_level(self, game, dm, behind, walled, base):
        v = base * max(0.0, 1.0 - dm / 36.0) ** 1.25
        if walled:
            v *= 0.65
        if game.hidden:
            v *= 0.85
        return v * (1.0 - 0.18 * behind)

    @staticmethod
    def _lr(vol, pan, behind):
        pan = pan * (1.0 - 0.35 * behind)                       # sounds behind you are wider and more diffuse
        a = (max(-1.0, min(1.0, pan)) + 1) * math.pi / 4
        v = min(1.0, vol)
        return v * math.cos(a), v * math.sin(a)

    def _start_voice(self, game, kind, base=1.0, force_variant=None):
        files = LAUGHS.get(kind) or (WHISPERS if kind == "whisper" else BREATHS)
        stem = random.choice(files)
        dm, pan, behind, walled = self._geom(game)
        var = force_variant or self._variant(game, dm, behind, walled)
        snd = self.F.get("%s__%s" % (stem, var))
        if snd is None:
            return
        ch = self.wch if kind in ("whisper", "breath") else self.vch
        if ch.get_busy():
            return                                              # never stack voices
        vol = self._vox_level(game, dm, behind, walled, base)
        if vol < 0.02:
            return
        l, r = self._lr(vol, pan, behind)
        ch.set_volume(l, r)
        ch.play(snd)
        self.vox_cur = getattr(self, "vox_cur", {})
        self.vox_cur[ch] = base

    def _track_voices(self, game):
        """While a voice plays it follows the ghost: pan and loudness change as it moves (and fade as it leaves)."""
        for ch, base in list(getattr(self, "vox_cur", {}).items()):
            if not ch.get_busy():
                del self.vox_cur[ch]
                continue
            dm, pan, behind, walled = self._geom(game)
            if game.status != "playing":
                base = base * 0.0
            l, r = self._lr(self._vox_level(game, dm, behind, walled, base), pan, behind)
            ch.set_volume(l, r)

    def _schedule_ghost(self, game, dt):
        """Randomised silence between sounds; the closer / angrier the ghost, the shorter it is."""
        dm, pan, behind, walled = self._geom(game)
        chase = game.ghost_state == "CHASE"
        hidden_near = game.hidden and dm < 9
        if chase:
            lo, hi = 3.0, 7.0
        elif dm < 8:
            lo, hi = 6.0, 13.0
        elif dm < 18:
            lo, hi = 18.0, 36.0
        else:
            lo, hi = 34.0, 65.0
        prev = getattr(self, "prev_dm", 99.0)
        self.prev_dm = dm
        self.laugh_cool = max(0.0, getattr(self, "laugh_cool", 0.0) - dt)
        if self.t < 8:
            return
        if prev >= 12.0 > dm and self.laugh_cool <= 0 and not self.vch.get_busy():
            # it has just come within earshot: it laughs straight away, so you know it is close
            self.laugh_cool = 22.0
            self.next_laugh = random.uniform(7.0, 13.0)
            self._start_voice(game, random.choice(("giggle", "long", "giggle", "sudden")), 1.0)
            return
        if self.t < 20 or self.vch.get_busy():                   # quiet first moments
            return
        self.next_laugh -= dt
        if self.next_laugh > 0:
            return
        self.next_laugh = random.uniform(lo, hi) * (0.85 if hidden_near else 1.0)
        if dm > 45 and not chase:
            return                                               # too far to hear anything: save it
        r = random.random()
        if chase:
            kind = "long" if r < 0.35 else "giggle" if r < 0.7 else "sudden" if r < 0.9 else "wail"
            base = 1.0
        elif dm < 4.5:
            kind = "sudden" if r < 0.45 else "giggle" if r < 0.8 else "long"      # the sudden chilling laugh right behind you
            base = 1.0
        elif dm < 11:
            kind = "giggle" if r < 0.5 else "long" if r < 0.8 else "wail"
            base = 0.9
        else:
            kind = "wail" if r < 0.15 else "long" if r < 0.55 else "giggle"
            base = 0.75
        self._start_voice(game, kind, base)

    def _schedule_whispers(self, game, dt):
        dm, pan, behind, walled = self._geom(game)
        if dm > 14 or self.t < 25:
            return
        self.next_breath -= dt
        if self.next_breath > 0 or self.wch.get_busy():
            return
        self.next_breath = random.uniform(9, 19) if dm < 7 else random.uniform(16, 32)
        self._start_voice(game, "whisper" if random.random() < 0.55 else "breath", 0.9 if dm < 7 else 0.6)

    def _schedule_ambient(self, game, dt):
        self.next_amb -= dt
        if self.next_amb > 0:
            return
        self.next_amb = random.uniform(9, 24) * (0.6 if game.threat > 0.3 else 1.0)
        snd = self.F.get(random.choice(AMBIENT_ONESHOTS))
        if snd is None:
            return
        ch = snd.play()
        if ch is not None:
            vol = random.uniform(0.25, 0.6) * (0.5 if game.hidden else 1.0)
            pan = random.uniform(-1, 1)
            ch.set_volume(*self._lr(vol, pan, 0.0))

    def fplay(self, names, vol=1.0, pan=0.0, fallback=None):
        """Play a random file from sounds/ (names = list of stems); fall back to a built-in synthesised sound."""
        have = [n for n in names if n in self.F]
        if not have:
            if fallback:
                self.play(fallback, vol, pan)
            return None
        ch = self.F[random.choice(have)].play()
        if ch is not None:
            ch.set_volume(*self._lr(vol, pan, 0.0))
        return ch

    def door_sound(self, names, vol, fallback):
        have = [n for n in names if n in self.F]
        if not have:
            self.play(fallback, vol)
            return
        self.dch.set_volume(min(1.0, vol), min(1.0, vol))
        self.dch.play(self.F[random.choice(have)])

    def _approach_music(self, game, dt):
        """The Pontianak track swells when the ghost closes in and keeps going if it catches you."""
        snd = self.F.get("caught_pontianak")
        if snd is None:
            return
        self.appr_cool = max(0.0, getattr(self, "appr_cool", 0.0) - dt)
        ch = getattr(self, "appr_ch", None)
        dm, pan, behind, walled = self._geom(game)
        chase = game.ghost_state == "CHASE"
        busy = ch is not None and ch.get_busy()
        close = dm < 7.0 or (chase and dm < 14.0)
        if not busy and close and self.appr_cool <= 0 and self.t > 20:
            self.appr_ch = ch = snd.play()
            self.appr_cool = 40.0                       # do not repeat straight away
            busy = ch is not None
        if busy:
            vol = max(0.3, min(1.0, 1.15 - dm / 14.0)) * (0.55 if game.hidden else 1.0)
            ch.set_volume(vol, vol)
            if dm > 18.0 and not chase:                 # it wandered off: fade the track out
                ch.fadeout(2500)

    def _fade(self, key, target, dt, rate=1.5):
        ch = self.loops.get(key)
        if ch is None:
            return
        v = self.sm.get(key, 0.0)
        v += (target - v) * min(1.0, dt * rate)
        self.sm[key] = v
        ch.set_volume(v, v)

    def handle(self, ev, game):
        if not self.ok:
            return
        if ev.startswith("pstep_"):
            kind = ev[6:]
            self._step ^= 1
            self.play("step%d" % self._step, {"walk": 0.30, "sprint": 0.55, "sneak": 0.10}[kind],
                      pan=(-0.15 if self._step else 0.15))
        elif ev == "gstep":
            # the ghost's landing thud now comes from where it really is and is muffled when you hide
            dm, pan, behind, walled = self._geom(game)
            v = 1.15 * self._ghost_vol(game) * (0.55 if game.hidden else 1.0)
            self.play("ghost_land", v, pan * (1 - 0.3 * behind))
        elif ev == "whisper":
            self._start_voice(game, "whisper", 0.5 + 0.5 * game.threat)
        elif ev == "ambient":
            self._schedule_ambient_now(game)
        elif ev == "search":
            o = game.searching["obj"] if game.searching else None
            if o is not None and o["kind"] == "cupboard":
                self.fplay(["search_cupboard_a", "search_cupboard_b"], 0.7, 0.0, "drawer")
            else:
                self.fplay(["search_drawer_a", "search_drawer_b"], 0.7, 0.0, "drawer")
        elif ev == "rummage":
            self.fplay(["rummage_paper_a", "rummage_paper_b", "rummage_clink_a", "rummage_clink_b", "rummage_cloth_a", "rummage_cloth_b"],
                       0.6, random.uniform(-0.2, 0.2), "rustle")
        elif ev == "key":
            self.play("key", 0.8)
        elif ev == "nothing":
            self.fplay(["search_empty_a", "search_empty_b"], 0.6, 0.0, "nothing")
        elif ev == "hide_cupboard":
            self.fplay(["hide_click"], 0.9, 0.0, "click")
            self.next_laugh = min(self.next_laugh, random.uniform(2.5, 6.0)) if game.ghost_dist() / getattr(game, "K", 1.0) < 14 else self.next_laugh
        elif ev == "hide_desk":
            self.fplay(["hide_click"], 0.9, 0.0, "click")
        elif ev == "unhide":
            self.fplay(["hide_click"], 0.8, 0.0, "click")
        elif ev == "inspect":
            o = game.inspect["obj"] if game.inspect else None
            pan = self._pan_to(game, game.gx, game.gy, 0.1)
            self.play("rattle" if o and o["hide_type"] == "cupboard" else "scrape", 0.9 * max(self._ghost_vol(game, 14), 0.25), pan)
            if random.random() < 0.5:                      # it laughs right outside your hiding place
                self._start_voice(game, random.choice(("giggle", "sudden")), 1.0)
        elif ev == "door_open":
            self.door_sound(["door_creak_a", "door_creak_b", "door_creak_c"], 1.0, "creak")
        elif ev == "door_close":
            self.door_sound(["door_close_a", "door_close_b", "door_close_c"], 1.0, "close")
        elif ev == "gdoor":
            dm, pan, behind, walled = self._geom(game)
            gv = 0.6 * max(self._ghost_vol(game, 14), 0.3) * (0.6 if game.hidden else 1.0)
            self.fplay(["door_creak_a", "door_creak_b", "door_creak_c"], gv, pan, "bang")
        elif ev == "scare":
            self.vch.stop()
            self.wch.stop()
            snd = self.F.get("caught_pontianak")
            if snd is not None:                       # her own recording; the synthesised shriek is only the fallback
                ap = getattr(self, "appr_ch", None)
                if ap is not None and ap.get_busy():  # it was already playing as the ghost closed in: carry on, full volume
                    self.caught_ch = ap
                else:
                    self.caught_ch = snd.play()
                if self.caught_ch is not None:
                    self.caught_ch.set_volume(1.0, 1.0)
            else:
                self.play("scare", 1.0)
        elif ev == "note":
            self.fplay(["rummage_paper_a", "rummage_paper_b"], 0.7, 0.0, "rustle")
        elif ev == "win":
            self.play("win", 0.8)

    def _schedule_ambient_now(self, game):
        self.next_amb = min(self.next_amb, 0.0)

    def update(self, game, dt):
        """Continuous layers (wind, pad, room tone, drone, heartbeat) blend smoothly with what is happening."""
        if not self.ok:
            return
        self.t += dt
        playing = game.status == "playing"
        th = game.threat if playing else 0.0
        chase = playing and game.ghost_state == "CHASE"
        hid = game.hidden
        # --- original layers
        air = 0.20 * (0.55 if hid else 1.0)
        self.loops["air"].set_volume(air, air)
        hv = min(1.0, th ** 1.3 * 1.2) * 0.9
        self.loops["heart"].set_volume(hv * (0.4 if chase else 1.0), hv * (0.4 if chase else 1.0))
        dv = min(1.0, th ** 1.2) * 0.45
        self.loops["drone"].set_volume(dv, dv)
        # --- the abandoned school: hollow wind + a deep pad, always present but quiet; muffled when hiding
        bg = "bgm" in self.loops                         # your night-ambience recording is the main bed when present
        k = 0.5 if bg else 1.0                           # ...so the synthesised wind and pad sit lower underneath it
        base_wind = (0.20 + 0.15 * th) * k
        self._fade("wind", 0.0 if hid else base_wind, dt, 1.2)
        self._fade("wind_m", base_wind * 0.8 if hid else 0.0, dt, 1.2)
        pad = (0.13 + 0.22 * th + (0.10 if chase else 0.0)) * k
        bgv = (0.55 + 0.15 * th + (0.1 if chase else 0.0)) if playing else 0.0
        self._fade("bgm", 0.0 if hid else bgv, dt, 1.0)
        self._fade("bgm_m", bgv * 0.8 if hid else 0.0, dt, 1.0)
        self._fade("pad", 0.0 if hid else pad, dt, 0.8)
        self._fade("pad_m", pad * 0.8 if hid else 0.0, dt, 0.8)
        self._fade("room", 0.06 * (0.6 if hid else 1.0), dt, 1.0)
        self._fade("gdrone", min(1.0, th ** 1.1) * 0.5, dt, 1.0)
        self._fade("hfast", (0.85 if chase else 0.0), dt, 2.5)
        if playing and not getattr(self, "cine", False):           # no ghost sounds during the opening sequence
            self._schedule_ghost(game, dt)
            self._schedule_whispers(game, dt)
            self._schedule_ambient(game, dt)
            self._approach_music(game, dt)
        self._track_voices(game)
        cc = getattr(self, "caught_ch", None)
        if cc is not None and playing:                 # a new round started: cut the caught sound
            cc.fadeout(400)
            self.caught_ch = None
            self.appr_ch, self.appr_cool = None, 0.0
        if not playing:
            for ch in (self.vch, self.wch):
                ch.fadeout(600)
            if cc is not None:                         # the loops fall silent so only the recording is heard
                for k in self.loops:
                    self._fade(k, 0.0, dt, 4.0) if k not in ("air", "heart", "drone") else self.loops[k].set_volume(0, 0)

    def click(self):
        self.play("click", 0.6)
