"""Draws the leaded-glass pictures of the public page, dawn.svg and crack.svg. Run it by hand after a change."""

import math
import random
from pathlib import Path

OUT = Path(__file__).parent / "static"
LEAD = "#1b1a26"
CX, CY, W, H = 800, 640, 1600, 640
rnd = random.Random(1616)


def at(r: float, a: float) -> str:
    return f"{CX + r * math.cos(a):.0f} {CY - r * math.sin(a):.0f}"


# Each ring: outer radius, number of panes, the glass colours it draws from.
RINGS = [
    (285, 9, ["#ffd257", "#ffc132", "#ffe08a"]),
    (420, 13, ["#ff9d2e", "#ffb13b", "#f9822b"]),
    (560, 17, ["#ef5a3c", "#f27a4a", "#e2434a"]),
    (710, 19, ["#cf2f63", "#e0567f", "#b3245f"]),
    (870, 23, ["#7d3aa5", "#9a55bd", "#5f2f94"]),
    (1080, 25, ["#2f52c4", "#4a78dd", "#253f9f", "#3f8fd0"]),
]
panes, inner, turn = [], 165.0, 0.0
for outer, n, colours in RINGS:
    last = ""
    for i in range(-1, n + 1):
        a, b = (i + turn) * math.pi / n, (i + 1 + turn) * math.pi / n
        last = rnd.choice([c for c in colours if c != last])
        big = f"A{outer} {outer} 0 0 0 {at(outer, b)}"
        small = f"A{inner:.0f} {inner:.0f} 0 0 1 {at(inner, a)}"
        panes.append(f'<path d="M{at(inner, a)}L{at(outer, a)}{big}L{at(inner, b)}{small}Z" fill="{last}"/>')
    inner, turn = outer, 0.5 - turn
hills = [
    ("M-20 660V470Q180 395 400 505T640 660Z", "#1f8a6d"),
    ("M-20 660V560Q150 500 330 580T470 660Z", "#0f6a5b"),
    ("M960 660Q1090 500 1250 470T1620 440V660Z", "#2a9a72"),
    ("M1130 660Q1270 565 1410 560T1620 540V660Z", "#12705c"),
]
GLOW = (
    '<radialGradient id="g" gradientUnits="userSpaceOnUse" cx="800" cy="640" r="900">'
    '<stop stop-color="#fff" stop-opacity=".62"/><stop offset=".5" stop-color="#fff" stop-opacity=".12"/>'
    '<stop offset="1" stop-color="#0b1040" stop-opacity=".3"/></radialGradient>'
)
WAVES = (
    '<filter id="w" x="0" y="0" width="100%" height="100%">'
    '<feTurbulence type="fractalNoise" baseFrequency=".006 .05" numOctaves="2" seed="4"/>'
    '<feColorMatrix values="0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 .9 0 0 0 -.32"/></filter>'
)
SVG = '<svg xmlns="http://www.w3.org/2000/svg"'
FULL = f'<rect width="{W}" height="{H}"'
ground = "".join(f'<path d="{d}" fill="{c}"/>' for d, c in hills)
(OUT / "dawn.svg").write_text(
    f'{SVG} viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMax slice"><defs>{GLOW}{WAVES}</defs>'
    f'{FULL} fill="#2f52c4"/>'
    f'<g stroke="{LEAD}" stroke-width="7" stroke-linejoin="round">{"".join(panes)}'
    f'<circle cx="{CX}" cy="{CY}" r="165" fill="#fff0b8"/>{ground}</g>'
    f'{FULL} filter="url(#w)" opacity=".55"/>{FULL} fill="url(#g)"/></svg>\n'
)
cracks = []
for i in range(9):
    a, r, points = i * math.tau / 9 + rnd.uniform(-0.2, 0.2), 0.0, ["150 150"]
    while r < 118:
        r += rnd.uniform(16, 32)
        a += rnd.uniform(-0.22, 0.22)
        points.append(f"{150 + r * math.cos(a):.0f} {150 + r * math.sin(a):.0f}")
    cracks.append("M" + "L".join(points))
line = "".join(cracks) + "M132 137L148 129L168 136L173 154L160 168L138 167ZM112 118L150 104L192 124"
(OUT / "crack.svg").write_text(
    f'{SVG} viewBox="0 0 300 300" fill="none" stroke-linejoin="round">'
    f'<path d="{line}" stroke="#fff" stroke-width="2.4" opacity=".8"/>'
    f'<path d="{line}" stroke="{LEAD}"/></svg>\n'
)
