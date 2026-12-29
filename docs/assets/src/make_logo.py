"""Draw logo.svg and banner.svg: the dipolar field lines that couple two nuclear spins.

The lines are streamlines of the field of two antiparallel point dipoles, in the plane of both.
Run from the repository root: python docs/assets/src/make_logo.py
"""
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath

from md2nmrdp import hwang_freed, spectral

OUT = Path(__file__).resolve().parent.parent
SPINS = ((-1.0, 0.0, 75, "#4C8DF0"), (1.0, 0.0, -105, "#E8661F"))        # x, y, direction / deg, colour
TEAL = "#2DD4BF"


def field(p):
    """Return the unit vector of the dipolar field of both spins at the point *p*."""
    b = np.zeros(2)
    for x, y, angle, _ in SPINS:
        r = p - (x, y)
        n = np.hypot(*r)
        m = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        b += 3 * r * (m @ r) / n**5 - m / n**3
    return b / np.hypot(*b)


def line(p, step=0.02, limit=9):
    """Follow the field from *p* until it ends on a spin or leaves the picture (midpoint rule)."""
    path = [np.array(p, float)]
    for _ in range(4000):
        q = path[-1]
        path.append(q + step * field(q + step / 2 * field(q)))
        if np.abs(path[-1]).max() > limit or (len(path) > 15 and min(np.hypot(*(path[-1] - s[:2])) for s in SPINS) < 0.2):
            break
    return np.array(path)


def lines(offsets):
    """Return the field lines that leave the north pole of each spin at *offsets* (deg) from its direction."""
    out = []
    for x, y, angle, _ in SPINS:
        for o in offsets:
            a = np.radians(angle + o)
            out.append(line((x + 0.24 * np.cos(a), y + 0.24 * np.sin(a))))
    return out


def d(points, close=False):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + ("Z" if close else "")


def coupling(cx, cy, scale, offsets, width, radius=0.27, animate=False):
    """Return the SVG of both spins and their field lines, centred at (cx, cy)."""
    def at(p):
        return np.asarray(p) * (scale, -scale) + (cx, cy)
    out = []
    for k, path in enumerate(lines(offsets)):
        q = d(at(path[::4]))
        out.append(f'<path d="{q}" fill="none" stroke="{TEAL}" stroke-width="{width}" stroke-opacity=".45" stroke-linecap="round"/>')
        if animate:
            out.append(f'<path d="{q}" fill="none" stroke="#CFFAF3" stroke-width="{width * 1.3:.2f}" stroke-linecap="round" '
                       f'stroke-dasharray="10 150" stroke-opacity=".9"><animate attributeName="stroke-dashoffset" from="160" '
                       f'to="0" dur="{3 + k % 4 * 0.5}s" repeatCount="indefinite"/></path>')
    for x, y, angle, colour in SPINS:
        (px, py), r, a = at((x, y)), radius * scale, np.radians(angle)
        u, n = np.array([np.cos(a), -np.sin(a)]), np.array([np.sin(a), np.cos(a)])
        c = np.array([px, py])
        tip, neck, tail, w = c + 2.5 * r * u, c + 1.7 * r * u, c - 2.0 * r * u, 0.17 * r
        arrow = [tail + w * n, neck + w * n, neck + 0.55 * r * n, tip, neck - 0.55 * r * n, neck - w * n, tail - w * n]
        out.append(f'<path d="{d(arrow, True)}" fill="#F8FAFC" stroke="#F8FAFC" stroke-width="{0.1 * r:.1f}" stroke-linejoin="round"/>')
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="{colour}"/>')
        out.append(f'<circle cx="{px - 0.32 * r:.1f}" cy="{py - 0.36 * r:.1f}" r="{0.3 * r:.1f}" fill="#fff" fill-opacity=".35"/>')
    return "\n".join(out)


def text(s, x, y, size, fill, weight="regular"):
    """Return *s* as an SVG path, so that the banner needs no installed font."""
    p = TextPath((0, 0), s, size=size, prop=FontProperties(family=["Lato", "DejaVu Sans"], weight=weight))
    code = {MPath.MOVETO: "M", MPath.LINETO: "L", MPath.CURVE3: "Q", MPath.CURVE4: "C", MPath.CLOSEPOLY: "Z"}
    q = "".join(code[c] + ("" if c == MPath.CLOSEPOLY else " ".join(f"{a:.1f}" for a in v * np.tile([1, -1], len(v) // 2)))
                for v, c in p.iter_segments())
    return f'<path transform="translate({x} {y})" d="{q}" fill="{fill}"/>'


BACKGROUND = ('<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0B1220"/>'
              '<stop offset="1" stop-color="#13284A"/></linearGradient><clipPath id="clip">{shape}</clipPath></defs>'
              '<g clip-path="url(#clip)"><rect width="100%" height="100%" fill="url(#bg)"/>')


def logo():
    shape = '<rect width="256" height="256" rx="56"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" role="img" aria-label="md2nmrdp logo">'
            + BACKGROUND.format(shape=shape) + coupling(128, 128, 60, (-62, -40, -20, 20, 40, 62), 4.5, radius=0.42) + "</g></svg>\n")


def banner():
    w, h = 1280, 340
    shape = f'<rect width="{w}" height="{h}" rx="20"/>'
    # Dispersion of the Hwang-Freed model, d = 0.3 nm, D' = 2e-11 m2/s, 1H-1H
    x = np.linspace(0, 1, 90)
    tau = (0.3e-9) ** 2 / 2e-11
    R1 = spectral.relaxation_rate(lambda om: hwang_freed.spectral_density(om * tau), "H", "H",
                                  np.geomspace(1e-4, 60, len(x)))
    curve = np.c_[x * w, h - 24 - 58 * R1 / R1[0]]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="md2nmrdp: from molecular dynamics to NMR relaxation dispersion">' + BACKGROUND.format(shape=shape)
            + f'<path d="{d(np.r_[curve, [[w, h], [0, h]]], True)}" fill="{TEAL}" fill-opacity=".07"/>'
            + f'<path d="{d(curve)}" fill="none" stroke="{TEAL}" stroke-opacity=".35" stroke-width="2"/>'
            + coupling(1010, 165, 92, (-80, -60, -40, -25, -12, 0, 12, 25, 40, 60, 80), 1.8, animate=True)
            + text("md2nmrdp", 64, 150, 88, "#F8FAFC", "bold")
            + text("From molecular dynamics to", 68, 200, 28, "#CBD5E1")
            + text("NMR relaxation dispersion", 68, 236, 28, "#CBD5E1") + "</g></svg>\n")


if __name__ == "__main__":
    (OUT / "logo.svg").write_text(logo())
    (OUT / "banner.svg").write_text(banner())
