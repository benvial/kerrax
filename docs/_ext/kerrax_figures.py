"""Theme-paired matplotlib figures for the notebooks of the docs.

When ``just notebooks`` executes the tutorials, every kernel runs
``docs/_ipython/profile_default/startup/00-kerrax-figures.py`` (the recipe
points ``IPYTHONDIR`` at ``docs/_ipython``), which calls `install`. From then
on a displayed figure is drawn in the kerrax style and its output holds, next
to the plain (light) ``image/png``, a ``text/html`` light and dark PNG pair,
swapped by Shibuya's ``light-only`` / ``dark-only`` classes. The notebooks are
committed with those outputs and the docs build renders the pair. The dark
render is the same figure recoloured by role: every colour is looked up in a
light-to-dark table and replaced, the PNG is drawn, and the figure is
restored. The notebooks themselves stay plain matplotlib.

The recolour table pairs each colour of ``docs/_mpl/kerrax.mplstyle`` with the
same key of ``docs/_mpl/kerrax-dark.mplstyle`` (the plot cycle pairs entry by
entry), plus the site's colour tokens (``kerrax.css``) and the plain colours
the styles do not name. A colour or colormap outside the table is written to
stderr, which lands in the committed output; the docs build turns it into a
warning (``nb_output_stderr = "warn"``) and ``-W`` into a failure: an
off-palette figure cannot reach the site silently.
"""

import base64
import html
import io
import logging
import struct
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib import colors as mcolors
from matplotlib import style as mstyle
from matplotlib.artist import Artist
from matplotlib.collections import Collection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

MPL_DIR = Path(__file__).resolve().parents[1] / "_mpl"
LIGHT_STYLE = MPL_DIR / "kerrax.mplstyle"
DARK_STYLE = MPL_DIR / "kerrax-dark.mplstyle"

DPI = 192  # twice the CSS pixel density, so the PNGs stay sharp on HiDPI screens
CSS_DPI = 96

# The site's colour tokens (docs/_static/kerrax.css, light -> dark) that the
# styles do not name.
TOKENS = {
    "#ffffff": "#151817",  # white, as a tutorial may hard-code it
    "#ebecea": "#151817",  # ground, paper
    "#f6f7f5": "#1c201e",  # panel
    "#b4b9b5": "#444b47",  # mesh
    "#cfe3d9": "#1f3a2c",  # accent-soft
}
# Achromatic colours a tutorial may hard-code: color="k" and color="gray".
PLAIN = {
    "#000000": "#e8ebe9",  # "k" -> ink-dark
    "#808080": "#949a96",  # "gray" -> muted-dark
}

# The one sequential ramp, from the ground to the accent, per theme: for
# spectrograms and other maps of a positive quantity.
RAMPS = {
    "kerrax_ramp": ("#ebecea", "#0a6e48"),
    "kerrax_ramp_dark": ("#151817", "#2fc46a"),
}
CMAP_SWAP = {"kerrax_ramp": "kerrax_ramp_dark"}
# Greyscale density maps are data: the same in both themes.
DATA_CMAPS = {"gray", "gray_r", "Greys", "Greys_r"}

COLOUR_PROPS = {
    Line2D: ("color", "markerfacecolor", "markeredgecolor", "markerfacecoloralt"),
    Text: ("color",),
    Patch: ("facecolor", "edgecolor"),
    Collection: ("facecolor", "edgecolor"),
}


def _style_colours(path):
    """The colours of a style file: {key: hex} with the cycle as ``cycle[i]``."""
    rc = mpl.rc_params_from_file(path, use_default_template=False)
    out = {}
    for key, value in rc.items():
        if key == "axes.prop_cycle":
            for i, colour in enumerate(value.by_key()["color"]):
                out[f"cycle[{i}]"] = mcolors.to_hex(colour)
        elif (
            isinstance(value, str) and value != "none" and mcolors.is_color_like(value)
        ):
            out[key] = mcolors.to_hex(value)
    return out


def _recolour_table():
    light, dark = _style_colours(LIGHT_STYLE), _style_colours(DARK_STYLE)
    if light.keys() != dark.keys():
        msg = (
            f"{LIGHT_STYLE.name} and {DARK_STYLE.name} name different colours: "
            f"{sorted(light.keys() ^ dark.keys())}"
        )
        raise ValueError(msg)
    table = {**TOKENS, **PLAIN}
    for key, colour in light.items():
        if table.setdefault(colour, dark[key]) != dark[key]:
            msg = (
                f"{colour} ({key}) has two dark counterparts: "
                f"{table[colour]} and {dark[key]}"
            )
            raise ValueError(msg)
    return table


RECOLOUR = _recolour_table()


def ramp(name):
    """The colormap of one `RAMPS` entry."""
    return LinearSegmentedColormap.from_list(name, RAMPS[name])


def _not_a_missing_font(record):
    # Matplotlib looks up every font.family entry and logs each family it lacks
    # (the styles list IBM Plex Mono and Inter Tight first and fall back to
    # DejaVu Sans). In a kernel that log line is stderr, which the docs build
    # treats as a warning.
    return not record.getMessage().startswith("findfont:")


def apply_style():
    """Register the colormaps, then apply the light style."""
    logging.getLogger("matplotlib.font_manager").addFilter(_not_a_missing_font)
    for name in RAMPS:
        if name not in mpl.colormaps:
            mpl.colormaps.register(ramp(name))
    mstyle.use(LIGHT_STYLE)


def _dark(colour, unknown, where):
    """The dark counterpart of one colour, alpha kept; None leaves it as is."""
    rgba = mcolors.to_rgba(colour)
    if rgba[3] == 0:
        return None
    dark = RECOLOUR.get(mcolors.to_hex(rgba))
    if dark is None:
        unknown.add(f"{mcolors.to_hex(rgba)} ({where})")
        return None
    return (*mcolors.to_rgb(dark), rgba[3])


def _recolour(artist, undo, unknown):
    # Read every colour before setting any: a marker colour left on "auto"
    # follows the line colour, so it must be read while still light.
    current = [
        (prop, getattr(artist, f"get_{prop}")())
        for kind, props in COLOUR_PROPS.items()
        if isinstance(artist, kind)
        for prop in props
        if not (
            prop == "facecolor"
            and isinstance(artist, Collection)
            and artist.get_array() is not None  # colormapped: swapped below
        )
    ]
    for prop, value in current:
        where = f"{type(artist).__name__} {prop}"
        if isinstance(artist, Collection):
            rows = [_dark(c, unknown, where) for c in value]
            if all(r is None for r in rows):
                continue
            new = [
                tuple(c) if r is None else r for r, c in zip(rows, value, strict=True)
            ]
        else:
            new = _dark(value, unknown, where)
            if new is None:
                continue
        setter = getattr(artist, f"set_{prop}")
        undo.append((setter, value))
        setter(new)
    get_cmap = getattr(artist, "get_cmap", None)
    if get_cmap is None or artist.get_array() is None:
        return
    if artist.get_array().ndim == 3:  # an RGB(A) image: its own colours, no map
        return
    name = get_cmap().name
    if name in CMAP_SWAP:
        undo.append((artist.set_cmap, get_cmap()))
        artist.set_cmap(CMAP_SWAP[name])
    elif name not in DATA_CMAPS:
        unknown.add(f"colormap {name!r} ({type(artist).__name__})")


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", transparent=True)
    return buf.getvalue()


def _dark_png(fig):
    undo, unknown = [], set()
    artists = fig.findobj(lambda a: isinstance(a, Artist) and a.get_visible())
    try:
        for artist in artists:
            _recolour(artist, undo, unknown)
        return _png(fig)
    finally:
        for setter, value in reversed(undo):
            setter(value)
        for item in sorted(unknown):
            sys.stderr.write(
                f"kerrax_figures: no dark counterpart for {item}; add it to the "
                "recolour table in docs/_ext/kerrax_figures.py\n"
            )


def _alt(fig):
    parts = []
    for ax in fig.axes:
        # Read whichever title slot is set.
        title = next(
            (t for loc in ("left", "center", "right") if (t := ax.get_title(loc))), ""
        )
        x, y = ax.get_xlabel(), ax.get_ylabel()
        if y and x:
            parts.append(f"{title + ': ' if title else ''}{y} against {x}")
        elif title or y:
            parts.append(title or y)
    return "Plot of " + "; ".join(parts) if parts else "Plot"


def _img(theme, png, alt):
    width = struct.unpack(">I", png[16:20])[0] * CSS_DPI // DPI  # PNG IHDR width
    data = base64.b64encode(png).decode("ascii")
    return (
        f'<img class="{theme}-only" src="data:image/png;base64,{data}" '
        f'width="{width}" alt="{html.escape(alt)}">'
    )


def _no_grid_on_images(fig):
    # The style's grid is for plots; drawn over an image it hides the data.
    for ax in fig.axes:
        if ax.images:
            ax.grid(False)


def figure_html(fig: Figure) -> str:
    """The light and dark renders of ``fig`` as two theme-switched ``<img>``."""
    _no_grid_on_images(fig)
    alt = _alt(fig)
    light = _png(fig)
    dark = _dark_png(fig)
    return _img("light", light, alt) + "\n" + _img("dark", dark, alt)


def install(shell):
    """Apply the kerrax style and display figures as light/dark pairs in ``shell``."""
    apply_style()
    # Load the backend now: the inline backend selects its figure formats when it
    # is first used, which drops the Figure formatters registered below, and
    # the first use is otherwise a notebook's own first figure (plt.show() in
    # that cell would then lose the pair).
    import matplotlib.pyplot as plt

    plt.close(plt.figure())

    html_formatter = shell.display_formatter.formatters["text/html"]

    def register(*_):
        html_formatter.for_type(Figure, figure_html)

    # Importing pyplot selects the inline backend's formats, which drops every
    # Figure formatter (IPython's select_figure_formats). Registering again
    # after each cell, before the inline backend's own post_execute hook
    # displays the cell's figures, keeps the pair.
    register()
    shell.events.register("pre_run_cell", register)
    shell.events.register("post_execute", register)
