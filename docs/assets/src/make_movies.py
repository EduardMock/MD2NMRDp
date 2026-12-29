"""Make the GIFs of the README from short pieces of MD trajectories and from the Hwang-Freed model.

ions.npz: one [HP222]+ and its closest [NTf2]-, 298 K, 100 frames, 0.05 ps apart.
Run (needs ffmpeg): python docs/assets/src/make_movies.py [cation] [ions] [dispersion]
"""
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from md2nmrdp import hwang_freed, spectral
from md2nmrdp.constants import GAMMA_RAD_S_T
from md2nmrdp.plotting import STYLE

SRC = Path(__file__).resolve().parent
NIGHT, GLOW = "#0B1220", "#5EEAD4"
ATOM = {"H": "#F1F5F9", "C": "#8492A6", "P": "#FF8A1F", "F": "#A3E635", "S": "#FACC15", "O": "#F87171", "N": "#818CF8"}


def write(name, fig, draw, frames, fps):
    """Draw every frame of *fig* and pipe it to ffmpeg, one palette for the whole GIF."""
    w, h = fig.canvas.get_width_height()
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-vf", "split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none", str(SRC.parent / name)],
        stdin=subprocess.PIPE)
    for k in range(frames):
        draw(k)
        fig.canvas.draw()
        p.stdin.write(fig.canvas.buffer_rgba())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed on {name}")
    plt.close(fig)


def shade(colour, z, depth):
    """Fade *colour* into the background for atoms at the back (*z* from -depth to depth)."""
    share = 0.55 + 0.45 * np.clip((z / depth + 1) / 2, 0, 1)
    return tuple(share * np.array(to_rgb(colour)) + (1 - share) * np.array(to_rgb(NIGHT)))


def stick(ax, a, b, colour, width, depth):
    """Draw a shaded stick between the points *a* and *b*, with a dark rim that separates it from those behind."""
    z = (a[2] + b[2]) / 2
    c = np.array(shade(colour, z, depth))
    for w, col, back in ((1.4, to_rgb(NIGHT), 0.12), (1.0, 0.55 * c, 0), (0.72, c, 0), (0.22, 0.45 + 0.55 * c, 0)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=width * w, solid_capstyle="round", zorder=10 + z / depth - back)


def glow(ax, a, b, colour, strength):
    """Draw a coupling as a glowing line; *strength* from 0 to 1."""
    for w, alpha in ((9, 0.07), (5, 0.13), (2.4, 0.3), (1.0, 0.95)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=w * (0.5 + 0.5 * strength), alpha=alpha * strength,
                solid_capstyle="round", zorder=30)


def scene(half_width, half_height, width_in):
    """Return a dark figure without axes and a function that clears it."""
    fig = plt.figure(figsize=(width_in, width_in * half_height / half_width), dpi=100, facecolor=NIGHT, layout="none")
    ax = fig.add_axes((0, 0, 1, 1))

    def clear():
        ax.clear()
        ax.set(xlim=(-half_width, half_width), ylim=(-half_height, half_height))
        ax.axis("off")
    return fig, ax, clear


def turned(x, k, frames, degrees):
    """Turn the points *x* about the vertical axis: a slow swing that closes with the loop."""
    a = np.radians(degrees) * np.sin(2 * np.pi * k / frames)
    return x @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])


def molecules(ax, p, elements, bonds, width):
    """Draw the *bonds* between the atoms at *p*, each half in the colour of its atom."""
    for a, b in bonds:
        m = (p[a] + p[b]) / 2
        stick(ax, p[a], m, ATOM[elements[a]], width, 5)
        stick(ax, m, p[b], ATOM[elements[b]], width, 5)


def cation():
    """The couplings of the PH proton to the other protons of its cation (forth and back)."""
    f = np.load(SRC / "ions.npz")
    n, el = int(f["n_cat"]), f["el"]
    x = f["x"][:, :n].astype(float)
    x -= x[:, [0]]                                         # phosphorus in the centre
    up = x[:, 1].mean(0) / np.linalg.norm(x[:, 1].mean(0))  # P-H bond upwards
    side = np.cross(up, [0.3, 0.2, 1.0])
    side /= np.linalg.norm(side)
    x = x @ np.array([side, up, np.cross(side, up)]).T
    H = [k for k in range(2, n) if el[k] == "H"]
    bonds = [b for b in f["bonds"] if max(b) < n]
    order = np.r_[0:len(x), len(x) - 2:0:-1]
    fig, ax, clear = scene(5.2, 3.9, 6.4)

    def draw(k):
        clear()
        p = turned(x[order[k]], k, len(order), 40) + (0, 0.7, 0)
        molecules(ax, p, el, bonds, 13)
        for h in H:
            glow(ax, p[1], p[h], GLOW, min(1, (2.6 / np.linalg.norm(p[1] - p[h])) ** 3))

    write("phosphonium_intra.gif", fig, draw, len(order), 10)


def ions():
    """The H-F couplings between a phosphonium cation and an anion as both move (forth and back)."""
    f = np.load(SRC / "ions.npz")
    x, el, n = f["x"].astype(float), f["el"], int(f["n_cat"])
    H = [k for k in range(n) if el[k] == "H"]
    F = [k for k in range(n, len(el)) if el[k] == "F"]
    r = np.linalg.norm(x[:, H, None] - x[:, None, F], axis=-1)
    # View: longest axis of the pair horizontal
    centre = x.mean((0, 1))
    axes3 = np.linalg.svd(x.mean(0) - centre, full_matrices=False)[2]
    x = (x - centre) @ (axes3 * [[1], [1], [np.linalg.det(axes3)]]).T
    order = np.r_[0:len(x), len(x) - 2:0:-1]
    fig, ax, clear = scene(7.2, 5.4, 6.4)

    def draw(k):
        clear()
        p, d = turned(x[order[k]], k, len(order), 25), r[order[k]]
        molecules(ax, p, el, f["bonds"], 10)
        for i, j in zip(*np.nonzero(d < 5)):
            glow(ax, p[H[i]], p[F[j]], GLOW, min(1, (2.6 / d[i, j]) ** 3))

    write("phosphonium_anion.gif", fig, draw, len(order), 10)


def dispersion():
    """The profile of a model liquid as its diffusion slows down: the dispersion moves into the field-cycling range."""
    d, density = 0.3e-9, 60e27                             # m, 1H per m^3
    nu = np.geomspace(1e-2, 1e5, 240)
    field_T = 2 * np.pi * nu * 1e6 / GAMMA_RAD_S_T["H"]
    G0 = 4 * np.pi * density / (3 * d**3)

    def R1(D):
        tau = d**2 / D
        return spectral.relaxation_rate(lambda w: G0 * tau * hwang_freed.spectral_density(w * tau), "H", "H", field_T)

    sweep = np.geomspace(4e-9, 4e-12, 45)
    sweep = np.r_[[sweep[0]] * 5, sweep, [sweep[-1]] * 8, sweep[::-1]]
    trail = [R1(D) for D in np.geomspace(4e-9, 4e-12, 7)]
    colour = LinearSegmentedColormap.from_list("slow to fast", ["#38BDF8", "#A78BFA", "#FBBF24", "#FB7185"])
    fig, ax = plt.subplots(figsize=(6.4, 4), dpi=100)
    ax.axvspan(0.01, 40, color="#13284A", lw=0)
    for y in trail:
        ax.plot(nu, y, color="#334155", lw=0.8)
    curves = [ax.plot([], [], lw=w, alpha=a)[0] for w, a in ((10, 0.07), (6, 0.13), (3.5, 0.3), (1.8, 1))]
    ax.set(xscale="log", yscale="log", xlim=(1e-2, 1e5), ylim=(0.02, 2 * trail[-1].max()), xlabel=r"$\nu$($^{1}$H) / MHz",
           ylabel=r"$R_{1,\mathrm{inter}}$ / s$^{-1}$")

    def draw(k):
        for curve in curves:
            curve.set_data(nu, R1(sweep[k]))
            curve.set_color(colour(np.log(sweep[k] / 4e-12) / np.log(1e3)))

    write("dispersion.gif", fig, draw, len(sweep), 10)


if __name__ == "__main__":
    plt.style.use(STYLE)
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
    plt.rcParams.update(dict.fromkeys(("text.color", "axes.labelcolor", "axes.edgecolor", "xtick.color", "ytick.color"),
                                      "#CBD5E1") | {"figure.facecolor": NIGHT, "axes.facecolor": NIGHT})
    for movie in sys.argv[1:] or ("cation", "ions", "dispersion"):
        globals()[movie]()
