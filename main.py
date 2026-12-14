"""Loaf Achieved: a flour-dusted kitchen robot hoists its first sourdough.

Pure standard-library renderer: signed-distance shapes (ellipses, rounded
rectangles, capsules, polygons) blended with smoothstep anti-aliasing over a
float RGB buffer, written out as a 1024x1024 PNG by a hand-rolled encoder.
Deterministic (fixed seeds), no network, no fonts, no PIL.
"""
import math
import os
import random
import struct
import zlib
from array import array

W = 1024
H = 1024
buf = [array("f", [0.0]) * (W * 3) for _ in range(H)]


def C(hexstr):
    return (int(hexstr[1:3], 16), int(hexstr[3:5], 16), int(hexstr[5:7], 16))


def mix(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t)


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def paint(x0, y0, x1, y1, sdf, color, alpha=1.0, soft=1.6):
    """Blend a shape over its bounding box. sdf(x, y) <= 0 inside.
    color is an RGB tuple or a function f(x, y) -> RGB tuple."""
    x0 = max(0, int(math.floor(x0)))
    y0 = max(0, int(math.floor(y0)))
    x1 = min(W - 1, int(math.ceil(x1)))
    y1 = min(H - 1, int(math.ceil(y1)))
    if x1 < x0 or y1 < y0:
        return
    is_fn = callable(color)
    inv = 1.0 / soft
    for y in range(y0, y1 + 1):
        row = buf[y]
        for x in range(x0, x1 + 1):
            d = sdf(x + 0.5, y + 0.5)
            cov = clamp(0.5 - d * inv)
            if cov <= 0.0:
                continue
            a = cov * alpha
            if a >= 0.999:
                r, g, b = color(x, y) if is_fn else color
                i = x * 3
                row[i] = r
                row[i + 1] = g
                row[i + 2] = b
            else:
                r, g, b = color(x, y) if is_fn else color
                i = x * 3
                ia = 1.0 - a
                row[i] = row[i] * ia + r * a
                row[i + 1] = row[i + 1] * ia + g * a
                row[i + 2] = row[i + 2] * ia + b * a


def grad_y(y_top, y_bot, c_top, c_bot):
    span = max(1.0, y_bot - y_top)
    ct = C(c_top) if isinstance(c_top, str) else c_top
    cb = C(c_bot) if isinstance(c_bot, str) else c_bot

    def f(x, y):
        return mix(ct, cb, clamp((y - y_top) / span))
    return f


def ellipse(cx, cy, rx, ry, color, alpha=1.0, rot=0.0, soft=1.6):
    cr = math.cos(rot)
    sr = math.sin(rot)
    ex = math.sqrt((rx * cr) ** 2 + (ry * sr) ** 2) + soft + 2
    ey = math.sqrt((rx * sr) ** 2 + (ry * cr) ** 2) + soft + 2

    def sdf(x, y):
        dx = x - cx
        dy = y - cy
        u = (dx * cr + dy * sr) / rx
        v = (-dx * sr + dy * cr) / ry
        return (math.sqrt(u * u + v * v) - 1.0) * min(rx, ry)
    paint(cx - ex, cy - ey, cx + ex, cy + ey, sdf, color, alpha, soft)


def soft_blob(cx, cy, rx, ry, color, alpha=0.5, rot=0.0):
    """Feathered ellipse for flour, glow and shadows."""
    cr = math.cos(rot)
    sr = math.sin(rot)
    ex = math.sqrt((rx * cr) ** 2 + (ry * sr) ** 2) + 3
    ey = math.sqrt((rx * sr) ** 2 + (ry * cr) ** 2) + 3

    def sdf(x, y):
        dx = x - cx
        dy = y - cy
        u = (dx * cr + dy * sr) / rx
        v = (-dx * sr + dy * cr) / ry
        q = math.sqrt(u * u + v * v)
        return (q - 0.72) * min(rx, ry) / 0.28 * 0.5
    paint(cx - ex, cy - ey, cx + ex, cy + ey, sdf, color, alpha,
          soft=min(rx, ry) * 0.55)


def rrect(cx, cy, hw, hh, r, color, alpha=1.0, rot=0.0, soft=1.6):
    cr = math.cos(rot)
    sr = math.sin(rot)
    ex = abs(hw * cr) + abs(hh * sr) + soft + 2
    ey = abs(hw * sr) + abs(hh * cr) + soft + 2
    ix = hw - r
    iy = hh - r

    def sdf(x, y):
        dx = x - cx
        dy = y - cy
        u = abs(dx * cr + dy * sr) - ix
        v = abs(-dx * sr + dy * cr) - iy
        ax = u if u > 0 else 0.0
        ay = v if v > 0 else 0.0
        return math.sqrt(ax * ax + ay * ay) + min(max(u, v), 0.0) - r
    paint(cx - ex, cy - ey, cx + ex, cy + ey, sdf, color, alpha, soft)


def capsule(x1, y1, x2, y2, r, color, alpha=1.0, soft=1.6):
    dx = x2 - x1
    dy = y2 - y1
    len2 = dx * dx + dy * dy or 1.0

    def sdf(x, y):
        t = clamp(((x - x1) * dx + (y - y1) * dy) / len2)
        px = x1 + dx * t - x
        py = y1 + dy * t - y
        return math.sqrt(px * px + py * py) - r
    paint(min(x1, x2) - r - soft - 2, min(y1, y2) - r - soft - 2,
          max(x1, x2) + r + soft + 2, max(y1, y2) + r + soft + 2,
          sdf, color, alpha, soft)


def poly(points, color, alpha=1.0, soft=1.6):
    n = len(points)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    def sdf(x, y):
        dmin = 1e18
        inside = False
        for i in range(n):
            ax, ay = points[i]
            bx, by = points[(i + 1) % n]
            dx = bx - ax
            dy = by - ay
            len2 = dx * dx + dy * dy or 1.0
            t = clamp(((x - ax) * dx + (y - ay) * dy) / len2)
            px = ax + dx * t - x
            py = ay + dy * t - y
            d2 = px * px + py * py
            if d2 < dmin:
                dmin = d2
            if (ay > y) != (by > y):
                if x < ax + (y - ay) * dx / dy:
                    inside = not inside
        d = math.sqrt(dmin)
        return -d if inside else d
    paint(min(xs) - soft - 2, min(ys) - soft - 2,
          max(xs) + soft + 2, max(ys) + soft + 2, sdf, color, alpha, soft)


def arc(cx, cy, rx, ry, a0, a1, r, color, alpha=1.0):
    steps = max(8, int(abs(a1 - a0) * max(rx, ry) / 6))
    prev = None
    for i in range(steps + 1):
        a = a0 + (a1 - a0) * i / steps
        p = (cx + rx * math.cos(a), cy + ry * math.sin(a))
        if prev is not None:
            capsule(prev[0], prev[1], p[0], p[1], r, color, alpha)
        prev = p


def background():
    top = C("#f8e7c8")
    mid = C("#f3d3a4")
    bot = C("#e8b982")
    for y in range(H):
        t = y / H
        col = mix(top, mid, t * 1.6) if t < 0.62 else mix(mid, bot, (t - 0.62) / 0.38)
        row = buf[y]
        for x in range(W):
            i = x * 3
            row[i], row[i + 1], row[i + 2] = col
    # warm light wash from upper left
    soft_blob(210, 210, 520, 460, C("#fff3d0"), 0.55)
    soft_blob(830, 150, 330, 300, C("#ffe9bb"), 0.45)
    # arched window, upper left
    rrect(185, 300, 108, 185, 100, C("#9a5a34"))
    rrect(185, 300, 92, 170, 86, grad_y(120, 470, "#ffeec2", "#f7c98b"))
    soft_blob(160, 230, 90, 120, C("#fffbe8"), 0.8)
    capsule(185, 135, 185, 465, 7, C("#9a5a34"))
    capsule(100, 300, 270, 300, 7, C("#9a5a34"))
    rrect(185, 488, 128, 14, 7, C("#a8663a"))
    # tiny herb pot on the sill
    poly([(238, 474), (272, 474), (264, 444), (246, 444)], C("#c96f4a"))
    for dx, dy, rr in ((-14, -34, 17), (4, -46, 20), (20, -30, 15), (-2, -24, 16)):
        ellipse(255 + dx, 444 + dy, rr, rr * 0.8, C("#7d9b5e"))
    # pendant lamp, upper right
    capsule(845, 0, 845, 96, 5, C("#7a4a2c"))
    poly([(782, 168), (908, 168), (868, 92), (822, 92)], C("#c96f4a"))
    poly([(782, 168), (908, 168), (896, 184), (794, 184)], C("#a8552f"))
    ellipse(845, 186, 34, 20, C("#ffe6a3"))
    soft_blob(845, 205, 130, 95, C("#ffdf9e"), 0.5)
    # back shelf with two jars, right, quiet
    rrect(862, 470, 118, 10, 5, C("#b07a45"))
    rrect(812, 428, 30, 42, 10, C("#e9dcc0"), 0.92)
    rrect(812, 392, 32, 9, 4, C("#a8663a"))
    ellipse(812, 448, 24, 18, C("#ffffff"), 0.75)
    rrect(892, 436, 24, 34, 9, C("#cfd8c2"), 0.92)
    rrect(892, 406, 26, 8, 4, C("#8a9a72"))
    # counter: top surface and front
    poly([(0, 812), (W, 812), (W, H), (0, H)], grad_y(812, H, "#b57e4c", "#8a5a30"))
    poly([(0, 782), (W, 782), (W, 816), (0, 816)], grad_y(782, 816, "#d9a868", "#bd854c"))
    capsule(0, 784, W, 784, 3, C("#eec27f"), 0.8)
    for gx in range(60, W, 150):
        capsule(gx, 850, gx + 90, 850, 3, C("#9c6a3c"), 0.45)
        capsule(gx + 30, 930, gx + 120, 930, 3, C("#9c6a3c"), 0.35)
    # cabinet doors + knobs on the counter front, towel on a rail
    for cx in (150, 400, 650, 900):
        rrect(cx, 918, 104, 76, 14, C("#96622f"), 0.55)
        rrect(cx, 918, 92, 64, 10, C("#a06a36"), 0.55)
        ellipse(cx + 72, 918, 9, 9, C("#e8c98a"))
    capsule(736, 838, 856, 838, 6, C("#7a4a26"))
    poly([(748, 838), (844, 838), (836, 952), (756, 952)],
         grad_y(838, 952, "#fdf6e3", "#ecd9b4"))
    capsule(754, 912, 838, 912, 6, C("#c96f4a"))
    capsule(756, 932, 836, 932, 6, C("#7fa3a0"))


def flour_motes(rng):
    for _ in range(90):
        x = rng.uniform(120, 920)
        y = rng.uniform(90, 760)
        r = rng.uniform(1.6, 4.2)
        ellipse(x, y, r, r, C("#ffffff"), rng.uniform(0.25, 0.65))


def sack_and_spill():
    # tipped flour sack, left of the robot
    soft_blob(190, 806, 150, 26, C("#7a4a26"), 0.35)
    rrect(172, 738, 80, 68, 26, grad_y(672, 806, "#d9bd93", "#b89468"), rot=-0.18)
    poly([(214, 686), (286, 716), (262, 756), (206, 726)], C("#c8a878"))
    ellipse(258, 722, 30, 21, C("#a37f52"), rot=0.5)
    ellipse(260, 720, 22, 14, C("#ffffff"), rot=0.5)
    capsule(272, 738, 296, 786, 10, C("#ffffff"), 0.85)
    capsule(104, 700, 240, 692, 5, C("#a37f52"), 0.7)
    # wheat motif on the sack
    capsule(150, 772, 168, 716, 4, C("#9a743f"))
    for i in range(4):
        yy = 758 - i * 13
        ellipse(146, yy, 13, 7, C("#c39a55"), rot=-0.7)
        ellipse(176, yy - 4, 13, 7, C("#c39a55"), rot=0.7)
    # spilled pile and a hanging puff
    ellipse(300, 798, 78, 20, C("#ffffff"), 0.95)
    ellipse(262, 786, 48, 17, C("#ffffff"), 0.95)
    soft_blob(318, 742, 52, 34, C("#ffffff"), 0.55)
    soft_blob(286, 706, 36, 26, C("#ffffff"), 0.45)
    # small bowl + spoon, right
    soft_blob(858, 806, 96, 20, C("#7a4a26"), 0.3)
    poly([(786, 752), (930, 752), (898, 806), (818, 806)], C("#7fa3a0"))
    ellipse(858, 752, 72, 16, C("#5f8581"))
    ellipse(858, 750, 58, 11, C("#ffffff"), 0.9)
    capsule(884, 748, 946, 694, 7, C("#a8663a"))
    ellipse(952, 688, 17, 12, C("#c98d54"), rot=-0.7)


def robot():
    ink = C("#4a3423")
    teal_top, teal_bot = "#7fc4bb", "#4d9189"
    # contact shadow
    soft_blob(512, 812, 240, 34, C("#6e421f"), 0.45)
    # legs and feet (knees bent under the weight)
    capsule(452, 748, 438, 796, 26, C("#3f7a73"))
    capsule(572, 748, 590, 796, 26, C("#3f7a73"))
    ellipse(432, 806, 52, 18, C("#c96f4a"))
    ellipse(596, 806, 52, 18, C("#c96f4a"))
    ellipse(420, 798, 30, 9, C("#e08a5f"), 0.8)
    ellipse(584, 798, 30, 9, C("#e08a5f"), 0.8)
    # arms first (behind body at the shoulder, hands up to the board)
    for sx, ex, ey, hx, hy in ((386, 292, 486, 338, 268), (638, 736, 472, 692, 306)):
        capsule(sx, 606, ex, ey, 30, ink)
        capsule(ex, ey, hx, hy, 27, ink)
        capsule(sx, 606, ex, ey, 23, C("#5da39a"))
        capsule(ex, ey, hx, hy, 20, C("#6db3aa"))
        ellipse(ex, ey, 27, 27, C("#c96f4a"))
        ellipse(ex, ey, 12, 12, C("#8a4a2a"))
        # flour smears on the forearms
        soft_blob((ex + hx) / 2, (ey + hy) / 2, 30, 20, C("#ffffff"), 0.5)
    # body
    rrect(512, 656, 158, 148, 72, ink)
    rrect(512, 652, 150, 141, 68, grad_y(512, 796, teal_top, teal_bot))
    soft_blob(440, 580, 90, 70, C("#cdeee8"), 0.5)
    # neck ring
    rrect(512, 516, 62, 20, 10, C("#3f7a73"))
    # apron: bib, skirt, straps, pocket
    poly([(452, 548), (572, 548), (606, 786), (418, 786)],
         grad_y(548, 786, "#fffdf6", "#f0e4cc"))
    capsule(452, 548, 430, 586, 9, C("#e8d9ba"))
    capsule(572, 548, 594, 586, 9, C("#e8d9ba"))
    capsule(418, 656, 606, 656, 8, C("#e8d9ba"))
    ellipse(622, 664, 20, 13, C("#e8d9ba"), rot=0.5)
    ellipse(648, 680, 18, 11, C("#e8d9ba"), rot=-0.4)
    rrect(512, 724, 52, 40, 12, C("#f4ead2"))
    capsule(464, 700, 560, 700, 5, C("#dcc9a2"))
    # apron neck strap
    capsule(470, 552, 512, 524, 8, C("#e8d9ba"))
    capsule(554, 552, 512, 524, 8, C("#e8d9ba"))
    # flour dusting on apron + a white handprint
    rng = random.Random(7)
    for _ in range(26):
        x = rng.uniform(440, 590)
        y = rng.uniform(560, 780)
        r = rng.uniform(6, 26)
        soft_blob(x, y, r, r * 0.62, C("#ffffff"), rng.uniform(0.35, 0.8))
    ellipse(470, 668, 17, 21, C("#ffffff"), 0.95)
    for dx, dy in ((-20, -24), (-7, -30), (7, -30), (20, -22)):
        capsule(470 + dx * 0.5, 656, 470 + dx, 668 + dy, 6, C("#ffffff"), 0.95)
    # chest gauge on the apron bib, over the flour
    ellipse(512, 620, 25, 25, C("#fff3d0"))
    arc(512, 620, 25, 25, 0, 6.283, 4, C("#b07a45"))
    capsule(512, 620, 528, 605, 5, C("#c94f3d"))
    ellipse(512, 620, 6, 6, C("#4a3423"))
    # rivets down the teal sides
    for ry in (580, 650, 720):
        ellipse(382, ry, 7, 7, C("#3f7a73"))
        ellipse(642, ry, 7, 7, C("#3f7a73"))
    # ear dials
    for ex in (322, 702):
        ellipse(ex, 448, 34, 42, ink)
        ellipse(ex, 448, 28, 36, C("#c96f4a"))
        ellipse(ex, 448, 14, 18, C("#e8a06a"))
        ellipse(ex, 448, 6, 8, C("#8a4a2a"))
    # head shell
    rrect(512, 434, 192, 158, 92, ink)
    rrect(512, 430, 184, 151, 88, grad_y(282, 584, "#fdf3dd", "#ecd9b4"))
    soft_blob(420, 350, 110, 70, C("#ffffff"), 0.55)
    # antenna bent sideways under the board, glowing tip peeking out
    capsule(392, 348, 330, 316, 9, C("#3f7a73"))
    soft_blob(322, 312, 40, 40, C("#ffd97a"), 0.6)
    ellipse(322, 312, 17, 17, C("#ffb84d"))
    ellipse(315, 305, 6, 6, C("#fff3d0"))
    # face screen
    rrect(512, 444, 154, 120, 66, C("#2c3e46"))
    rrect(512, 440, 148, 115, 62, grad_y(330, 556, "#3d5a63", "#24343c"))
    soft_blob(430, 372, 90, 46, C("#9fd8d2"), 0.28)
    # blush
    soft_blob(398, 496, 34, 20, C("#ff9d8a"), 0.75)
    soft_blob(626, 496, 34, 20, C("#ff9d8a"), 0.75)
    # wide hopeful eye (viewer left)
    soft_blob(452, 428, 58, 66, C("#ffd97a"), 0.55)
    ellipse(452, 428, 37, 46, C("#fff6da"))
    ellipse(452, 434, 21, 28, C("#f2a541"))
    ellipse(452, 438, 12, 17, C("#33241a"))
    ellipse(441, 416, 10, 13, C("#ffffff"))
    ellipse(464, 452, 5, 6, C("#ffffff"), 0.9)
    # squinting proud eye (viewer right): happy crescent
    soft_blob(578, 430, 56, 44, C("#ffd97a"), 0.5)
    arc(578, 446, 38, 34, math.pi * 1.08, math.pi * 1.92, 11, C("#ffd97a"))
    arc(578, 446, 38, 34, math.pi * 1.08, math.pi * 1.92, 6, C("#fff0bc"))
    # raised brows
    arc(452, 392, 42, 26, math.pi * 1.15, math.pi * 1.8, 8, C("#ffe9b0"))
    arc(578, 394, 40, 24, math.pi * 1.2, math.pi * 1.85, 8, C("#ffe9b0"))
    # open grin with one tooth and tongue
    ellipse(512, 508, 40, 30, C("#5e2a22"))
    poly([(474, 492), (550, 492), (512, 486)], C("#3d5a63"))
    ellipse(512, 524, 26, 15, C("#ff8f7d"))
    rrect(500, 497, 8, 10, 3, C("#ffffff"))
    arc(512, 500, 44, 34, math.pi * 0.08, math.pi * 0.92, 6, C("#ffe9b0"))
    # flour on the face and head: cap, cheek smudge, nose dab
    soft_blob(420, 322, 105, 44, C("#ffffff"), 0.9)
    ellipse(388, 338, 46, 30, C("#ffffff"), 0.9, rot=-0.4)
    soft_blob(640, 356, 62, 40, C("#ffffff"), 0.75)
    soft_blob(632, 506, 34, 22, C("#ffffff"), 0.5)
    ellipse(516, 472, 13, 9, C("#ffffff"), 0.95)
    soft_blob(392, 452, 30, 46, C("#ffffff"), 0.55)
    # hands are drawn later, gripping the board's front edge


def board_and_loaf():
    tilt = 0.105  # board + loaf lean, right side sinking
    # soft shadow of board/loaf onto the robot
    soft_blob(512, 330, 330, 60, C("#8a5a30"), 0.28)
    # wooden board
    rrect(512, 272, 338, 27, 24, C("#7a4a26"), rot=tilt)
    rrect(512, 266, 338, 25, 22, grad_y(240, 292, "#d9a868", "#b57e4c"), rot=tilt)
    for off in (-120, 0, 120):
        capsule(512 + off - 70, 266 + off * math.tan(tilt),
                512 + off + 70, 266 + off * math.tan(tilt), 3,
                C("#9c6a3c"), 0.5)
    crust = grad_y(52, 330, "#e8a854", "#9c5a28")
    crust_dark = C("#7c421c")
    # loaf silhouette: tall proud left dome, sagging right droop.
    # dark rim first, slightly larger and lower
    ellipse(512, 168, 272, 116, crust_dark, rot=tilt)
    ellipse(772, 238, 98, 88, crust_dark, rot=0.35)
    ellipse(836, 310, 44, 56, crust_dark, rot=0.25)
    # golden body: union of overlapping ellipses sharing one gradient
    ellipse(442, 150, 192, 112, crust, rot=tilt)
    ellipse(596, 160, 192, 106, crust, rot=tilt)
    ellipse(694, 190, 138, 96, crust, rot=0.22)
    ellipse(772, 234, 92, 84, crust, rot=0.35)     # the sag over the edge
    ellipse(834, 304, 40, 52, crust, rot=0.25)     # melting drip
    ellipse(846, 366, 19, 25, crust)               # crumb about to fall
    # warm highlight on the dome
    soft_blob(420, 96, 170, 58, C("#ffd98f"), 0.65, rot=tilt)
    soft_blob(640, 128, 120, 44, C("#ffcf7d"), 0.45, rot=tilt)
    # scored slashes opening pale
    for cx, cy, ln in ((372, 104, 66), (500, 86, 78), (626, 102, 68)):
        arc(cx, cy + 24, ln, 27, math.pi * 1.14, math.pi * 1.86, 10,
            C("#f7e3ba"))
        arc(cx, cy + 24, ln, 27, math.pi * 1.14, math.pi * 1.86, 5,
            C("#fff6da"))
    # flour dusting on top of the loaf
    rng = random.Random(11)
    for _ in range(30):
        x = rng.uniform(280, 760)
        y = 150 - 90 * math.exp(-((x - 500) / 260.0) ** 2) + rng.uniform(-16, 30)
        r = rng.uniform(8, 30)
        soft_blob(x, y, r, r * 0.5, C("#ffffff"), rng.uniform(0.3, 0.75))
    # crumbs on the board and one mid-fall
    for cx, cy, r in ((268, 238, 9), (330, 248, 7), (742, 292, 8),
                      (806, 330, 7), (878, 430, 10), (856, 478, 6)):
        ellipse(cx, cy, r, r * 0.8, C("#c98d54"))
    # tremble arcs near the sinking end
    arc(884, 262, 40, 40, -0.7, 0.7, 5, C("#b07a45"), 0.75)
    arc(912, 262, 58, 58, -0.6, 0.6, 5, C("#b07a45"), 0.5)
    # hands gripping the front edge of the board, over loaf and board
    for hx, hy in ((338, 262), (692, 300)):
        ellipse(hx, hy, 35, 31, C("#4a3423"))
        ellipse(hx, hy, 29, 25, C("#7fc4bb"))
        for dx in (-19, 0, 19):
            capsule(hx + dx, hy + 8, hx + dx, hy - 26, 10, C("#5da39a"))
            ellipse(hx + dx, hy - 28, 10, 10, C("#8fd0c6"))
        soft_blob(hx, hy - 2, 27, 17, C("#ffffff"), 0.75)
    # (antenna tip was drawn with the robot, left of the head)


def vignette():
    cx, cy = W / 2, H * 0.46
    maxd = math.sqrt(cx * cx + cy * cy)
    for y in range(H):
        row = buf[y]
        dy = y - cy
        for x in range(W):
            dx = x - cx
            q = math.sqrt(dx * dx + dy * dy) / maxd
            if q > 0.62:
                f = 1.0 - 0.20 * ((q - 0.62) / 0.38) ** 2
                i = x * 3
                row[i] *= f
                row[i + 1] *= f
                row[i + 2] *= f


def write_png(path):
    raw = bytearray()
    for y in range(H):
        raw.append(0)
        row = buf[y]
        raw.extend(bytes(max(0, min(255, int(v + 0.5))) for v in row))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)
    return len(png)


def main():
    background()
    sack_and_spill()
    robot()
    board_and_loaf()
    flour_motes(random.Random(23))
    vignette()
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "entry.png")
    size = write_png(path)
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    assert struct.unpack(">II", head[16:24]) == (1024, 1024), "wrong size"
    assert size <= 1048576, "over 1 MiB"
    print("entry.png", size, "bytes")


if __name__ == "__main__":
    main()
