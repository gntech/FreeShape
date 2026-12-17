"""Glyph outlines of text from the computer's fonts, without a geometry kernel: for backends whose kernel has no text
of its own. The font is found with fontconfig (fc-match) or matplotlib, read with fontTools. Each glyph comes as
closed contours of segments: ("line", a, b) and ("bezier", control points) in (x, y), the text's bottom-left on the
baseline at the origin, sized so that `size` is the font's em."""
from __future__ import annotations

import functools
import shutil
import subprocess

from .types import NotSupported


@functools.lru_cache(maxsize=32)
def font_file(font="Arial", bold=False, italic=False) -> str:
    """The path of the font file that stands in for `font` here."""
    style = ":".join(x for x in ("bold" if bold else "", "italic" if italic else "") if x)
    if shutil.which("fc-match"):
        try:
            out = subprocess.run(["fc-match", "-f", "%{file}", f"{font or 'Arial'}{':' + style if style else ''}"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        from matplotlib import font_manager as fm
        return fm.findfont(fm.FontProperties(family=font or "Arial", weight="bold" if bold else "normal",
                                             style="italic" if italic else "normal"), fallback_to_default=True)
    except ImportError:
        raise NotSupported("Text needs fontconfig or matplotlib to find a font") from None


@functools.lru_cache(maxsize=16)
def _font(path):
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        raise NotSupported("Text needs the fontTools package") from None
    return TTFont(path, lazy=True)


@functools.lru_cache(maxsize=64)
def text_contours(text, font="Arial", size=10.0, bold=False, italic=False):
    """The text's glyph contours: a tuple of contours, each a tuple of segments ("line", a, b) or
    ("bezier", (p0, p1[, p2], p3)), in order round the contour."""
    from fontTools.pens.basePen import BasePen
    f = _font(font_file(font, bold, italic))
    scale = float(size) / f["head"].unitsPerEm
    gs = f.getGlyphSet()
    cmap = f.getBestCmap() or {}
    hmtx = f["hmtx"]
    contours = []

    class Pen(BasePen):
        def __init__(self, dx):
            super().__init__(gs)
            self.dx, self.cur, self.start, self.segs = dx, None, None, []

        def _p(self, pt):
            return ((pt[0] + self.dx) * scale, pt[1] * scale)

        def _moveTo(self, pt):
            self.start = self.cur = self._p(pt)
            self.segs = []

        def _lineTo(self, pt):
            q = self._p(pt)
            if q != self.cur:
                self.segs.append(("line", self.cur, q))
            self.cur = q

        def _curveToOne(self, p1, p2, p3):
            q = self._p(p3)
            self.segs.append(("bezier", (self.cur, self._p(p1), self._p(p2), q)))
            self.cur = q

        def _qCurveToOne(self, p1, p2):
            q = self._p(p2)
            self.segs.append(("bezier", (self.cur, self._p(p1), q)))
            self.cur = q

        def _closePath(self):
            if self.cur != self.start:
                self.segs.append(("line", self.cur, self.start))
            if self.segs:
                contours.append(tuple(self.segs))
            self.segs = []

        _endPath = _closePath

    x = 0.0
    for ch in str(text):
        name = cmap.get(ord(ch))
        if name is None:
            name = ".notdef"
        if name in gs:
            gs[name].draw(Pen(x))
        x += hmtx[name][0] if name in hmtx.metrics else f["head"].unitsPerEm * 0.5
    return tuple(contours)
