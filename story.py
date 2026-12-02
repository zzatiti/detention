"""DETENTION - title screen, story text, opening sequence and the notes the player finds.

Pure drawing / timing code: it draws onto the pygame HUD surface that play_gl.py composites over the 3D view.
"""
import math
import random

import pygame

TITLE = "DETENTION"
TAGLINE = "SOME SCHOOLS NEVER LET YOU LEAVE."

STORY = [
    "It was supposed to be an ordinary day. After getting into trouble, you were given detention and told to stay behind after school.",
    "Exhausted, you eventually fell asleep at your desk.",
    "When you woke up, the classroom was empty. The lights were flickering, the clock had stopped, and the school was completely silent.",
    "You tried to leave, but every exit was locked.",
    "As you explored the abandoned corridors, strange things began happening. You heard footsteps, whispers, and a woman's laughter echoing through the school.",
    "Something was still here.",
    "Find the keys, uncover the school's secrets, and escape before it finds you.",
]

# Pieces of the story the player finds with each key. They hint, they never explain.
NOTES = [
    ("A crumpled detention slip",
     ["DETENTION - STAY UNTIL THE LAST BELL",
      "Four names are written on it. Only three are crossed out.",
      "Somebody has underlined the fourth name until the paper tore."]),
    ("A class photograph, 1987",
     ["Rows of smiling students in front of this very school.",
      "In the back row, one face has been scratched away.",
      "On the back, in pencil: \"She was never marked absent.\""]),
    ("A page torn from a diary",
     ["\"If you hear laughing after the bell, do not answer it.",
      "Do not look for it. It always knows when you are listening.",
      "The doors only open for those who carry the keys.\""]),
    ("A scrap of paper pinned to the wall",
     ["\"Seat 14 has been empty for years.",
      "But every night, the chair is pulled out.\""]),
]


def _font(size, bold=False, italic=False):
    return pygame.font.SysFont("palatinolinotype,bookantiqua,georgia,timesnewroman,serif", size, bold=bold, italic=italic)


class Fonts:
    def __init__(self, W, H):
        s = H / 720.0
        self.title = _font(int(118 * s), True)
        self.tag = _font(int(24 * s))
        self.menu = _font(int(26 * s))
        self.body = _font(int(21 * s))
        self.cap = _font(int(32 * s), False, True)
        self.small = _font(int(18 * s), False, True)
        self.note_h = _font(int(22 * s), True)
        self.note_b = _font(int(21 * s), False, True)


def _spaced(font, text, color, spacing):
    glyphs = [font.render(c, True, color) for c in text]
    w = sum(g.get_width() for g in glyphs) + spacing * (len(text) - 1)
    h = max(g.get_height() for g in glyphs)
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    x = 0
    for g in glyphs:
        s.blit(g, (x, 0))
        x += g.get_width() + spacing
    return s


def _wrap(font, text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.size(t)[0] <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _glitch(t):
    """0..1 brightness of a failing light: mostly steady, with sudden dips and stutters."""
    g = math.sin(t * 13.0) * math.sin(t * 5.3 + 1.0) + 0.5 * math.sin(t * 31.0 + 2.0)
    if g > 1.05:
        return 0.15
    if math.sin(t * 0.9) > 0.985:
        return 0.35
    return 0.88 + 0.12 * math.sin(t * 2.2)


def draw_menu(surf, F, t, W, H, page="menu", skip_item=True):
    surf.fill((3, 3, 5, 255))
    # a dim, slowly breathing glow behind the title, so the black is not flat
    glow = pygame.Surface((W, H), pygame.SRCALPHA)
    pulse = 0.5 + 0.5 * math.sin(t * 0.8)
    for r, a in ((int(H * 0.62), 10), (int(H * 0.42), 14), (int(H * 0.26), 16)):
        pygame.draw.circle(glow, (90, 12, 12, int(a * (0.6 + 0.4 * pulse))), (W // 2, int(H * 0.33)), r)
    surf.blit(glow, (0, 0))
    fade = min(1.0, t / 3.0)
    f = _glitch(t) * fade
    title = _spaced(F.title, TITLE, (205, 190, 165), int(F.title.get_height() * 0.10))
    tx, ty = W // 2 - title.get_width() // 2, int(H * 0.17)
    if f < 0.4:                                                    # when the light dips, a red afterimage shows
        red = _spaced(F.title, TITLE, (150, 15, 15), int(F.title.get_height() * 0.10))
        red.set_alpha(int(200 * fade))
        surf.blit(red, (tx + random.randint(-4, 4), ty + random.randint(-3, 3)))
    title.set_alpha(int(255 * f))
    surf.blit(title, (tx, ty))
    tag_a = max(0.0, min(1.0, (t - 2.0) / 2.0)) * (0.6 + 0.4 * _glitch(t * 0.7))
    tag = _spaced(F.tag, TAGLINE, (175, 160, 140), 3)
    tag.set_alpha(int(255 * tag_a))
    surf.blit(tag, (W // 2 - tag.get_width() // 2, int(H * 0.17) + title.get_height() + int(H * 0.025)))

    if page == "menu":
        a = max(0.0, min(1.0, (t - 3.5) / 1.5))
        items = ["ENTER   -   START", "S   -   STORY"] + (["I   -   START, SKIP THE INTRO"] if skip_item else []) + ["ESC   -   QUIT"]
        for i, it in enumerate(items):
            img = F.menu.render(it, True, (185, 175, 160))
            img.set_alpha(int(255 * a * (0.8 + 0.2 * math.sin(t * 1.3 + i))))
            surf.blit(img, (W // 2 - img.get_width() // 2, int(H * 0.58) + i * int(H * 0.065)))
        hint = ["WASD move   |   mouse look   |   F flashlight   |   E open / hide   |   Q search",
                "Shift sprint   |   Ctrl sneak   |   B AI view   |   P pause"]
        for i, ln in enumerate(hint):
            img = F.small.render(ln, True, (120, 112, 104))
            img.set_alpha(int(255 * a))
            surf.blit(img, (W // 2 - img.get_width() // 2, int(H * 0.89) + i * int(H * 0.04)))
    else:                                                          # the story page
        col_w = int(W * 0.70)
        y = int(H * 0.45)
        shown = int((t - 0.2) * 70)                                 # slow typewriter-style reveal
        used = 0
        for para in STORY:
            for ln in _wrap(F.body, para, col_w):
                if used >= shown:
                    break
                txt = ln[: max(0, shown - used)]
                used += len(ln) + 1
                img = F.body.render(txt, True, (190, 180, 165))
                surf.blit(img, (W // 2 - col_w // 2, y))
                y += int(F.body.get_height() * 1.18)
            y += int(F.body.get_height() * 0.30)
        img = F.small.render("press any key to return", True, (120, 112, 104))
        surf.blit(img, (W // 2 - img.get_width() // 2, int(H * 0.955)))
    # film grain
    for _ in range(int(W * H / 9000)):
        x, y2 = random.randrange(W), random.randrange(H)
        surf.set_at((x, y2), (255, 255, 255, random.randint(8, 30)))


# ---------------------------------------------------------------- opening sequence
# (start, end, text) in seconds
CAPTIONS = [
    (0.8, 4.4, "The last bell rang an hour ago."),
    (4.8, 8.4, "Everyone went home."),
    (10.2, 13.0, "Except you."),
    (13.6, 17.4, "Detention. Stay behind and wait."),
    (18.2, 21.6, "You are so tired."),
    (22.0, 25.0, "Just for a moment..."),
    (32.0, 35.0, "The classroom is empty."),
    (35.6, 38.6, "The clock has stopped."),
    (39.2, 42.4, "Where is everyone?"),
    (46.2, 50.0, "Find the keys. Get out."),
]
END = 50.5
T_CORRIDOR_END, T_DESK, T_SLEEP_END, T_WAKE = 9.4, 9.6, 25.5, 28.0
T_BELL, T_TICK_START, T_TICK_STOP = 25.2, 26.4, 36.0                # the bell, then a clock that suddenly stops
T_BACK = 43.6                                                       # fade out of the classroom, into the corridor


def _smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def cine_state(t, desk_cam, start_cam):
    """Camera, eyelids and fade for time t of the intro.
    desk_cam / start_cam = (x, z, yaw) in world units.  Returns dict(x, z, y, yaw, pitch, fade, lids, caption)."""
    out = dict(pitch=0.0, lids=0.0, fade=0.0, y=150.0)
    if t < T_DESK:                                                       # 1. the empty corridor after school
        out.update(x=start_cam[0], z=start_cam[1] - 340.0 * t / T_CORRIDOR_END, yaw=start_cam[2], y=150.0,
                   pitch=-0.03, fade=1.0 - _smooth(t / 2.5) + _smooth((t - 8.0) / 1.4))
    elif t < T_WAKE + 0.01 and t >= T_DESK:                              # 2. sitting at the desk, then drifting off
        k = (t - T_DESK)
        sway = math.sin(t * 0.7) * 0.03
        sleep = _smooth((t - 15.5) / 9.0)                                # 0 -> 1 between 15.5 s and 24.5 s
        out.update(x=desk_cam[0], z=desk_cam[1], yaw=desk_cam[2] + sway, y=108.0 - 24.0 * sleep,
                   pitch=-0.05 - 0.55 * sleep + 0.015 * math.sin(t * 1.9),
                   lids=0.08 * math.sin(t * 0.5) ** 2 + 0.92 * _smooth((t - 17.0) / 8.0) + (0.5 if (19.0 < t < 19.35) else 0.0),
                   fade=1.0 - _smooth(k / 1.6))
        if t > 24.8:
            out["fade"] = 1.0
    elif t < T_BACK:                                                     # 3. waking in the dark, empty classroom
        k = t - T_WAKE
        wake = _smooth(k / 5.5)
        flick = 0.0
        if t > 29.5:
            g = math.sin(t * 17.0) * math.sin(t * 6.1 + 0.7) + 0.5 * math.sin(t * 37.0)
            flick = 0.85 if g > 1.0 else 0.0
        out.update(x=desk_cam[0], z=desk_cam[1], yaw=desk_cam[2] + 0.25 * math.sin(t * 0.5) * wake, y=84.0 + 28.0 * wake,
                   pitch=-0.6 + 0.58 * wake + 0.01 * math.sin(t * 1.3),
                   lids=1.0 - _smooth(k / 4.0), fade=max(flick, 1.0 - _smooth(k / 1.2)) if k < 1.2 else flick)
        if t > T_BACK - 1.6:
            out["fade"] = max(out["fade"], _smooth((t - (T_BACK - 1.6)) / 1.6))
    else:                                                                # 4. back in the corridor: the game begins
        k = t - T_BACK
        out.update(x=start_cam[0], z=start_cam[1], yaw=start_cam[2], y=150.0, pitch=0.0, fade=1.0 - _smooth(k / 2.0))
    cap, alpha = "", 0.0
    for a, b, txt in CAPTIONS:
        if a <= t <= b:
            cap, alpha = txt, min(1.0, (t - a) / 0.7, (b - t) / 0.7)
    out["caption"] = (cap, max(0.0, alpha))
    return out


def draw_cine(surf, F, st, t, W, H):
    """Eyelids, black fade and caption for the opening sequence (the 3D view is already drawn underneath)."""
    surf.fill((0, 0, 0, 0))
    lids = st["lids"]
    if lids > 0.01:
        h = int(H * 0.5 * min(1.0, lids))
        soft = int(H * 0.10)
        pygame.draw.rect(surf, (0, 0, 0, 255), (0, 0, W, h))
        pygame.draw.rect(surf, (0, 0, 0, 255), (0, H - h, W, h))
        for i in range(8):                                               # soft, blurry edge to the lids
            a = int(255 * (1 - (i + 1) / 9.0) * min(1.0, lids * 1.5))
            pygame.draw.rect(surf, (0, 0, 0, a), (0, h + i * soft // 8, W, soft // 8 + 1))
            pygame.draw.rect(surf, (0, 0, 0, a), (0, H - h - (i + 1) * soft // 8, W, soft // 8 + 1))
    cap, a = st["caption"]
    if cap and a > 0.01:
        img = F.cap.render(cap, True, (225, 215, 200))
        img.set_alpha(int(255 * a))
        surf.blit(img, (W // 2 - img.get_width() // 2, int(H * 0.80)))
    if st["fade"] > 0.003:
        veil = pygame.Surface((W, H), pygame.SRCALPHA)
        veil.fill((0, 0, 0, int(255 * min(1.0, st["fade"]))))
        surf.blit(veil, (0, 0))
        if cap and a > 0.01 and st["fade"] > 0.5:                        # keep the words readable over black
            img = F.cap.render(cap, True, (225, 215, 200))
            img.set_alpha(int(255 * a))
            surf.blit(img, (W // 2 - img.get_width() // 2, int(H * 0.80)))
    skip = F.small.render("SPACE  skip", True, (110, 104, 98))
    surf.blit(skip, (W - skip.get_width() - 24, H - skip.get_height() - 18))


def draw_note(surf, F, note, age, W, H):
    """A paper clue on screen for a few seconds after you find a key."""
    title, lines = note
    a = min(1.0, age / 0.6, max(0.0, (10.5 - age) / 1.0))
    if a <= 0:
        return
    pw = int(W * 0.46)
    wrapped = []
    for ln in lines:
        wrapped += _wrap(F.note_b, ln, pw - 56)
    ph = int(F.note_h.get_height() * 2.0 + len(wrapped) * F.note_b.get_height() * 1.2 + 36)
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    panel.fill((22, 18, 13, 215))
    pygame.draw.rect(panel, (90, 74, 52, 255), (0, 0, pw, ph), 2)
    panel.blit(F.note_h.render(title, True, (205, 180, 130)), (24, 14))
    y = 14 + int(F.note_h.get_height() * 1.6)
    for ln in wrapped:
        panel.blit(F.note_b.render(ln, True, (205, 195, 175)), (28, y))
        y += int(F.note_b.get_height() * 1.2)
    panel.set_alpha(int(255 * a))
    surf.blit(panel, (W // 2 - pw // 2, int(H * 0.08)))
