r"""Render the social card of the docs, ``docs/_static/logo/kerrax-og.png``.

1200 x 630 px: the night ground, the dark lockup and the tagline set in Inter
Tight from ``docs/_static/fonts/``. The PNG is committed and the docs build
never runs this script. It needs a headless Chromium through Playwright, which
is not a dependency of the package:

    uv run --with playwright python tools/og_card.py

Set ``CHROME`` to the path of a Chromium binary when Playwright has none of its
own installed.
"""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"
STATIC = DOCS / "_static"
OUT = STATIC / "logo" / "kerrax-og.png"
TAGLINE = "Differentiable nonlinear optics in JAX"
NIGHT, ON_NIGHT = "#0c0f0e", "#e8ebe9"

FONT = (STATIC / "fonts" / "InterTight-latin-400-normal.woff2").as_uri()
LOCKUP = (STATIC / "logo" / "kerrax-lockup-dark.svg").as_uri()
PAGE = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@font-face {{ font-family: "Inter Tight"; font-weight: 400;
  src: url("{FONT}") format("woff2"); }}
html, body {{ margin: 0; width: 1200px; height: 630px; background: {NIGHT}; }}
main {{ box-sizing: border-box; width: 1200px; height: 630px;
  padding: 165px 0 0 90px; }}
img {{ display: block; width: 630px; height: auto; }}
p {{ margin: 62px 0 0; font: 400 38px/1.2 "Inter Tight", sans-serif;
  color: {ON_NIGHT}; }}
</style></head><body><main>
<img src="{LOCKUP}" alt="kerrax">
<p>{TAGLINE}</p>
</main></body></html>
"""


def main() -> None:
    """Render the card and write it to ``OUT``."""
    page_file = OUT.with_suffix(".html")
    page_file.write_text(PAGE, encoding="utf-8")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=os.environ.get("CHROME") or None,
                args=["--no-sandbox"],
            )
            page = browser.new_page(viewport={"width": 1200, "height": 630})
            page.goto(page_file.as_uri())
            page.evaluate("document.fonts.ready")
            page.wait_for_timeout(300)
            page.screenshot(path=str(OUT))
            browser.close()
    finally:
        page_file.unlink()


if __name__ == "__main__":
    main()
