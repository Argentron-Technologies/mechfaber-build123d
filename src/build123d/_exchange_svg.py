"""
SVG import for the faber backend of build123d: what build123d uses from ocpsvg, without OCP.

Upstream build123d imports SVG through ocpsvg (``import_svg_document``, ``ColorAndLabel``), which parses the
document with svgelements and builds OCCT wires and faces. This module reproduces ocpsvg 0.7.0's behaviour on
xml.etree and svgpathtools (both pure Python) and makes build123d Edges / Wires / Faces with the public
topology API, so the geometry comes from the active kernel:

- shapes: path, rect (rounded with rx / ry), circle, ellipse, line, polyline, polygon, inside svg / g / a /
  switch groups and ``use`` references (defs, symbol, clipPath, mask, marker, pattern, text are not drawn);
- transforms: nested ``transform`` attributes, ``use`` x / y, the root viewBox -> viewport mapping
  (width / height in user units with ppi=25.4, i.e. ``in``/``mm``/``cm``/``pt``/``pc`` as millimetres,
  preserveAspectRatio), then ``flip_y`` mirrors Y as ocpsvg does;
- every segment is exact under an affine transform: lines and Beziers by their control points, circles,
  ellipses and elliptical arcs by their transformed conjugate diameters (still CIRCLE / ELLIPSE edges);
- filled elements (``fill`` other than ``none``; SVG's default fill is black) become faces: their closed
  subpaths are nested by containment, even depth an outer boundary and odd depth a hole (ocpsvg ignores
  ``fill-rule``, so does this); an element that cannot be made into faces comes back as wires; unfilled
  elements become wires (open subpaths stay open);
- colours: ``fill`` / ``stroke`` from attributes, ``style`` and inheritance (``currentColor``, named, #rgb,
  #rrggbb(aa), rgb()/rgba() incl. percentages, ``fill-opacity`` / ``stroke-opacity``), quantised to 8 bits as
  svgelements does; the stroke colour defaults to black;
- ``visibility: hidden | collapse`` and ``display: none`` skip elements unless ``ignore_visibility``;
- labels: the element's own ``label_by`` attribute (not inherited; a ``use`` clone carries the referenced
  element's attributes).

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import xml.etree.ElementTree as ET
from typing import Any, Callable, Iterable, Iterator, NamedTuple, Optional, Sequence, TextIO, Union

import svgpathtools as spt

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
PPI = 25.4  # as ocpsvg asks svgelements: inches -> millimetres
_TOL = 1e-7

Affine = tuple[float, float, float, float, float, float]  # (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f
IDENT: Affine = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

__all__ = ["ViewBox", "ItemsFromDocument", "ColorAndLabel", "import_svg_document"]


class ViewBox(NamedTuple):
    width: float
    height: float
    x: float
    y: float


class ItemsFromDocument:
    """Iterable of the document's items, with the document's view box"""

    def __init__(self, elements: Iterator[Any], viewbox: ViewBox) -> None:
        self.elements = elements
        self.viewbox = viewbox

    def __iter__(self) -> Iterator[Any]:
        return self.elements


# ---------------------------------------------------------------------------------------------------- affine


def _mul(m: Affine, n: Affine) -> Affine:
    """m after n"""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D, a * E + c * F + e, b * E + d * F + f)


def _apply(m: Affine, x: float, y: float) -> tuple[float, float]:
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _lin(m: Affine, x: float, y: float) -> tuple[float, float]:
    return (m[0] * x + m[2] * y, m[1] * x + m[3] * y)


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _nums(s: str) -> list[float]:
    return [float(v) for v in re.findall(_NUM, s or "")]


def _parse_transform(s: Optional[str]) -> Affine:
    m = IDENT
    if not s:
        return m
    for name, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", s):
        v = _nums(args)
        name = name.lower()
        t = IDENT
        if name == "matrix" and len(v) >= 6:
            t = tuple(v[:6])  # type: ignore[assignment]
        elif name == "translate" and v:
            t = (1.0, 0.0, 0.0, 1.0, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale" and v:
            t = (v[0], 0.0, 0.0, v[1] if len(v) > 1 else v[0], 0.0, 0.0)
        elif name == "rotate" and v:
            a = math.radians(v[0])
            r = (math.cos(a), math.sin(a), -math.sin(a), math.cos(a), 0.0, 0.0)
            if len(v) >= 3:
                t = _mul((1.0, 0.0, 0.0, 1.0, v[1], v[2]), _mul(r, (1.0, 0.0, 0.0, 1.0, -v[1], -v[2])))
            else:
                t = r
        elif name == "skewx" and v:
            t = (1.0, 0.0, math.tan(math.radians(v[0])), 1.0, 0.0, 0.0)
        elif name == "skewy" and v:
            t = (1.0, math.tan(math.radians(v[0])), 0.0, 1.0, 0.0, 0.0)
        m = _mul(m, t)
    return m


# ---------------------------------------------------------------------------------------------------- lengths

_UNITS = {"": 1.0, "px": 1.0, "in": PPI, "mm": PPI / 25.4, "cm": PPI / 2.54, "pt": PPI / 72.0, "pc": PPI / 6.0,
          "q": PPI / 101.6}


def _length(s: Any, default: float = 0.0, relative_to: Optional[float] = None) -> float:
    if s is None:
        return default
    m = re.match(rf"\s*({_NUM})\s*([a-zA-Z%]*)\s*$", str(s))
    if not m:
        return default
    v, unit = float(m.group(1)), m.group(2).lower()
    if unit == "%":
        return v / 100.0 * relative_to if relative_to is not None else default
    if unit in ("em", "ex"):
        return v * 16.0 * (0.5 if unit == "ex" else 1.0)
    return v * _UNITS.get(unit, 1.0)


# ---------------------------------------------------------------------------------------------------- colours


def _color(value: Optional[str], current: Optional[str] = None) -> Optional[tuple[int, int, int, int]]:
    """An SVG paint as 8-bit (r, g, b, a), None for none / unknown paint servers"""
    if value is None:
        return None
    v = value.strip()
    low = v.lower()
    if low in ("none", "", "transparent"):
        return None
    if low == "currentcolor":
        return _color(current) if current and current.strip().lower() != "currentcolor" else (0, 0, 0, 255)
    if low.startswith("url("):
        # a paint server (gradient, pattern): svgelements keeps a non-None fill; ocpsvg colours it black
        rest = v[v.index(")") + 1:].strip()
        return _color(rest, current) if rest else (0, 0, 0, 255)
    if low.startswith("#"):
        h = low[1:]
        if len(h) in (3, 4):
            h = "".join(ch * 2 for ch in h)
        if len(h) in (6, 8) and all(ch in "0123456789abcdef" for ch in h):
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            a = int(h[6:8], 16) if len(h) == 8 else 255
            return (r, g, b, a)
        return (0, 0, 0, 255)
    m = re.match(r"(rgba?|hsla?)\s*\(([^)]*)\)", low)
    if m:
        parts = [p for p in re.split(r"[\s,/]+", m.group(2).strip()) if p]

        def chan(p: str, scale: float = 255.0) -> float:
            return float(p[:-1]) / 100.0 * scale if p.endswith("%") else float(p)

        try:
            if m.group(1).startswith("rgb"):
                r, g, b = (max(0, min(255, int(round(chan(p))))) for p in parts[:3])
            else:
                import colorsys

                hh = float(parts[0].rstrip("deg")) / 360.0
                ss, ll = chan(parts[1], 1.0), chan(parts[2], 1.0)
                rr, gg, bb = colorsys.hls_to_rgb(hh % 1.0, ll, ss)
                r, g, b = (int(round(c * 255)) for c in (rr, gg, bb))
            a = 255
            if len(parts) > 3:
                a = int(round(max(0.0, min(1.0, chan(parts[3], 1.0))) * 255))
            return (r, g, b, a)
        except (ValueError, IndexError):
            return (0, 0, 0, 255)
    try:
        import webcolors

        rgb = webcolors.name_to_rgb(low)
        return (rgb.red, rgb.green, rgb.blue, 255)
    except (ValueError, ImportError):
        return (0, 0, 0, 255)


def _with_opacity(c: Optional[tuple[int, int, int, int]], opacity: Optional[str]):
    if c is None or opacity is None:
        return c
    try:
        o = float(opacity[:-1]) / 100.0 if opacity.strip().endswith("%") else float(opacity)
    except ValueError:
        return c
    o = max(0.0, min(1.0, o))
    return (c[0], c[1], c[2], int(round(c[3] * o)))


# ---------------------------------------------------------------------------------------------------- elements

_INHERITED = {"fill", "stroke", "fill-opacity", "stroke-opacity", "visibility", "color", "fill-rule"}
_SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
_GROUPS = {"g", "a", "switch", "svg"}


def _local(tag: Any) -> str:
    return tag.split("}", 1)[1] if isinstance(tag, str) and "}" in tag else (tag if isinstance(tag, str) else "")


def _own_values(el: ET.Element) -> dict[str, str]:
    """An element's attributes with its style declarations (style wins), keys as written"""
    vals = dict(el.attrib)
    style = el.attrib.get("style")
    if style:
        for decl in style.split(";"):
            if ":" in decl:
                k, v = decl.split(":", 1)
                vals[k.strip()] = v.strip()
    return vals


class ShapeElement:
    """A drawable SVG element with what ocpsvg reads from it: values, transform, fill, stroke"""

    def __init__(self, tag: str, values: dict[str, str], transform: Affine) -> None:
        self.tag = tag
        self.values = values
        self.transform = transform
        cur = values.get("color")
        self.fill = _with_opacity(_color(values.get("fill", "black"), cur), values.get("fill-opacity"))
        self.stroke = _with_opacity(_color(values.get("stroke"), cur), values.get("stroke-opacity"))

    def __repr__(self) -> str:
        return f"<ShapeElement {self.tag} {self.values.get('id', '')}>"


class ParentElement:
    def __init__(self, tag: str, values: dict[str, str]) -> None:
        self.tag = tag
        self.values = values


def _hidden_display(vals: dict[str, str]) -> bool:
    return vals.get("display", "").strip().lower() == "none"


def _walk(el: ET.Element, inherited: dict[str, str], m: Affine, parents: tuple, ids: dict[str, ET.Element],
          parse_display_none: bool, depth: int = 0) -> Iterator[tuple[ShapeElement, tuple]]:
    if depth > 64:
        return
    tag = _local(el.tag)
    own = _own_values(el)
    if not parse_display_none and _hidden_display(own):
        return
    vals = {k: v for k, v in inherited.items() if k in _INHERITED}
    vals.update(own)
    here = _mul(m, _parse_transform(own.get("transform")))
    if tag in _SHAPES:
        yield ShapeElement(tag, vals, here), parents
    elif tag in _GROUPS:
        if tag == "svg" and depth > 0:  # a nested viewport: placed at its x / y (clipping ignored)
            here = _mul(here, (1.0, 0.0, 0.0, 1.0, _length(own.get("x")), _length(own.get("y"))))
        new_parents = (*parents, ParentElement(tag, vals))
        for child in el:
            yield from _walk(child, vals, here, new_parents, ids, parse_display_none, depth + 1)
    elif tag == "use":
        href = own.get("href") or own.get(XLINK_HREF) or ""
        ref = ids.get(href[1:]) if href.startswith("#") else None
        if ref is None:
            return
        here = _mul(here, (1.0, 0.0, 0.0, 1.0, _length(own.get("x")), _length(own.get("y"))))
        new_parents = (*parents, ParentElement(tag, vals))
        # the clone inherits from the use element; the use's own attributes (other than geometry) cascade in
        use_vals = {k: v for k, v in vals.items() if k not in ("x", "y", "width", "height", "href", XLINK_HREF,
                                                               "transform", "id")}
        rtag = _local(ref.tag)
        if rtag == "symbol":
            for child in ref:
                yield from _walk(child, use_vals, here, new_parents, ids, parse_display_none, depth + 1)
        else:
            yield from _walk(ref, use_vals, here, new_parents, ids, parse_display_none, depth + 1)


# ---------------------------------------------------------------------------------------------------- paths


class _Arc(NamedTuple):
    center: complex
    rx: float
    ry: float
    rot: float  # degrees
    theta: float  # degrees
    delta: float  # degrees


Segment = Any  # ("line", p0, p1) | ("bezier", [pts]) | ("arc", _Arc, p0, p1) | ("ellipse", c, rx, ry)


def _parse_d(d: str) -> list[tuple[list[Segment], bool]]:
    """An SVG path's subpaths: ([segments], closed by Z). Points are complex numbers in user units."""
    tokens = re.findall(rf"[MmZzLlHhVvCcSsQqTtAa]|{_NUM}", d or "")
    out: list[tuple[list[Segment], bool]] = []
    segs: list[Segment] = []
    cur = start = 0j
    last_ctrl: Optional[complex] = None
    last_cmd = ""
    i = 0
    cmd = ""

    def flush(closed: bool) -> None:
        nonlocal segs
        if segs:
            out.append((segs, closed))
        segs = []

    def num() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    def flag() -> int:
        # arc flags may be packed ("11" or "1 1") - take one digit at a time
        nonlocal i
        t = tokens[i]
        if t[0] in "01" and len(t) > 1 and not t.startswith(("0.", "1.")):
            tokens[i] = t[1:]
            return int(t[0])
        if t.startswith(("0.", "1.")) and len(t) > 1:
            tokens[i] = t[1:]
            return int(t[0])
        i += 1
        return int(float(t))

    while i < len(tokens):
        t = tokens[i]
        if re.match(r"[A-Za-z]", t):
            cmd = t
            i += 1
        elif not cmd:
            i += 1
            continue
        rel = cmd.islower()
        c = cmd.upper()
        base = cur if rel else 0j
        try:
            if c == "M":
                flush(False)
                p = complex(num(), num()) + base
                cur = start = p
                cmd = "l" if rel else "L"  # following pairs are line-tos
                last_ctrl = None
            elif c == "Z":
                if abs(cur - start) > _TOL:
                    segs.append(("line", cur, start))
                flush(True)
                cur = start
                last_ctrl = None
                cmd = ""
            elif c in "LHV":
                if c == "L":
                    p = complex(num(), num()) + base
                elif c == "H":
                    x = num()
                    p = complex(x + (cur.real if rel else 0.0), cur.imag)
                else:
                    y = num()
                    p = complex(cur.real, y + (cur.imag if rel else 0.0))
                if abs(p - cur) > _TOL:
                    segs.append(("line", cur, p))
                cur = p
                last_ctrl = None
            elif c in "CS":
                if c == "C":
                    c1 = complex(num(), num()) + base
                else:
                    c1 = 2 * cur - last_ctrl if last_ctrl is not None and last_cmd in "CS" else cur
                c2 = complex(num(), num()) + base
                p = complex(num(), num()) + base
                segs.append(("bezier", [cur, c1, c2, p]))
                last_ctrl = c2
                cur = p
            elif c in "QT":
                if c == "Q":
                    c1 = complex(num(), num()) + base
                else:
                    c1 = 2 * cur - last_ctrl if last_ctrl is not None and last_cmd in "QT" else cur
                p = complex(num(), num()) + base
                segs.append(("bezier", [cur, c1, p]))
                last_ctrl = c1
                cur = p
            elif c == "A":
                rx, ry, rot = abs(num()), abs(num()), num()
                large, sweep = flag(), flag()
                p = complex(num(), num()) + base
                if abs(p - cur) > _TOL:
                    if rx < _TOL or ry < _TOL:
                        segs.append(("line", cur, p))
                    else:
                        a = spt.Arc(cur, complex(rx, ry), rot, bool(large), bool(sweep), p)
                        segs.append(("arc", _Arc(a.center, a.radius.real, a.radius.imag, a.rotation, a.theta,
                                                 a.delta), cur, p))
                cur = p
                last_ctrl = None
        except (IndexError, ValueError):
            break
        last_cmd = c
    flush(False)
    return out


def _element_subpaths(el: ShapeElement) -> list[tuple[list[Segment], bool]]:
    v = el.values
    tag = el.tag
    if tag == "path":
        return _parse_d(v.get("d", ""))
    if tag == "rect":
        x, y = _length(v.get("x")), _length(v.get("y"))
        w, h = _length(v.get("width")), _length(v.get("height"))
        if w <= 0 or h <= 0:
            return []
        rx = _length(v.get("rx"), -1.0) if v.get("rx") not in (None, "auto") else -1.0
        ry = _length(v.get("ry"), -1.0) if v.get("ry") not in (None, "auto") else -1.0
        if rx < 0 and ry < 0:
            rx = ry = 0.0
        elif rx < 0:
            rx = ry
        elif ry < 0:
            ry = rx
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if rx <= 0 or ry <= 0:
            d = f"M{x},{y} H{x + w} V{y + h} H{x} Z"
        else:
            d = (f"M{x + rx},{y} H{x + w - rx} A{rx},{ry} 0 0 1 {x + w},{y + ry} V{y + h - ry} "
                 f"A{rx},{ry} 0 0 1 {x + w - rx},{y + h} H{x + rx} A{rx},{ry} 0 0 1 {x},{y + h - ry} "
                 f"V{y + ry} A{rx},{ry} 0 0 1 {x + rx},{y} Z")
        return _parse_d(d)
    if tag in ("circle", "ellipse"):
        cx, cy = _length(v.get("cx")), _length(v.get("cy"))
        if tag == "circle":
            rx = ry = _length(v.get("r"))
        else:
            rx, ry = _length(v.get("rx"), -1.0), _length(v.get("ry"), -1.0)
            rx, ry = (ry if rx < 0 else rx), (rx if ry < 0 else ry)
        if rx <= 0 or ry <= 0:
            return []
        return [([("ellipse", complex(cx, cy), rx, ry)], True)]
    if tag == "line":
        p0 = complex(_length(v.get("x1")), _length(v.get("y1")))
        p1 = complex(_length(v.get("x2")), _length(v.get("y2")))
        return [([("line", p0, p1)], False)] if abs(p1 - p0) > _TOL else []
    if tag in ("polyline", "polygon"):
        n = _nums(v.get("points", ""))
        pts = [complex(n[k], n[k + 1]) for k in range(0, len(n) - 1, 2)]
        if len(pts) < 2:
            return []
        d = "M" + " L".join(f"{p.real},{p.imag}" for p in pts) + (" Z" if tag == "polygon" else "")
        return _parse_d(d)
    return []


# ---------------------------------------------------------------------------------------------------- geometry


def _ellipse_edge(m: Affine, c: complex, rx: float, ry: float, rot: float, theta: Optional[float],
                  delta: Optional[float]):
    """The edge of an elliptical arc (or full ellipse when theta is None) after the affine m:
    point(t) = C + U cos t + V sin t with U, V the transformed semi-axes"""
    from build123d.geometry import Plane, Vector
    from build123d.topology import Edge

    phi = math.radians(rot)
    ux, uy = _lin(m, rx * math.cos(phi), rx * math.sin(phi))
    vx, vy = _lin(m, -ry * math.sin(phi), ry * math.cos(phi))
    cx, cy = _apply(m, c.real, c.imag)
    # principal axes of the conjugate diameters U, V
    uu, vv, uv = ux * ux + uy * uy, vx * vx + vy * vy, ux * vx + uy * vy
    t0 = 0.5 * math.atan2(2 * uv, uu - vv)
    ax, ay = ux * math.cos(t0) + vx * math.sin(t0), uy * math.cos(t0) + vy * math.sin(t0)
    bx, by = -ux * math.sin(t0) + vx * math.cos(t0), -uy * math.sin(t0) + vy * math.cos(t0)
    a, b = math.hypot(ax, ay), math.hypot(bx, by)
    if a < b:  # keep the major axis as x
        ax, ay, bx, by, a, b = bx, by, -ax, -ay, b, a
        t0 += math.pi / 2
    zsign = 1.0 if ax * by - ay * bx >= 0 else -1.0
    plane = Plane(origin=(cx, cy, 0), x_dir=(ax / a, ay / a, 0), z_dir=(0, 0, zsign))
    circle = abs(a - b) <= 1e-9 * max(a, 1.0)
    if theta is None:
        return Edge.make_circle(a, plane) if circle else Edge.make_ellipse(a, b, plane)
    s = math.degrees(math.radians(theta) - t0)
    e = s + delta
    lo, hi = (s, e) if delta > 0 else (e, s)
    edge = Edge.make_circle(a, plane, lo, hi) if circle else Edge.make_ellipse(a, b, plane, lo, hi)
    return edge if delta > 0 else edge.reversed()


def _segment_edge(m: Affine, seg: Segment):
    from build123d.topology import Edge

    kind = seg[0]
    if kind == "line":
        p0, p1 = _apply(m, seg[1].real, seg[1].imag), _apply(m, seg[2].real, seg[2].imag)
        if math.dist(p0, p1) <= _TOL:
            return None
        return Edge.make_line((*p0, 0.0), (*p1, 0.0))
    if kind == "bezier":
        pts = [(*_apply(m, p.real, p.imag), 0.0) for p in seg[1]]
        if all(math.dist(pts[0][:2], p[:2]) <= _TOL for p in pts[1:]):
            return None
        return Edge.make_bezier(*pts)
    if kind == "arc":
        a: _Arc = seg[1]
        return _ellipse_edge(m, a.center, a.rx, a.ry, a.rot, a.theta, a.delta)
    if kind == "ellipse":
        return _ellipse_edge(m, seg[1], seg[2], seg[3], 0.0, None, None)
    return None


def _segment_points(m: Affine, seg: Segment, n: int = 16) -> list[tuple[float, float]]:
    kind = seg[0]
    if kind == "line":
        pts = [seg[1], seg[2]]
    elif kind == "bezier":
        b = seg[1]
        curve = spt.CubicBezier(*b) if len(b) == 4 else spt.QuadraticBezier(*b)
        pts = [curve.point(k / n) for k in range(n + 1)]
    elif kind == "arc":
        a: _Arc = seg[1]
        phi = math.radians(a.rot)
        pts = []
        for k in range(n + 1):
            t = math.radians(a.theta + a.delta * k / n)
            x, y = a.rx * math.cos(t), a.ry * math.sin(t)
            pts.append(a.center + complex(x * math.cos(phi) - y * math.sin(phi), x * math.sin(phi) + y * math.cos(phi)))
    else:
        c, rx, ry = seg[1], seg[2], seg[3]
        pts = [c + complex(rx * math.cos(2 * math.pi * k / (4 * n)), ry * math.sin(2 * math.pi * k / (4 * n)))
               for k in range(4 * n)]
    return [_apply(m, p.real, p.imag) for p in pts]


class _Loop:
    def __init__(self, edges: list, poly: list[tuple[float, float]], closed: bool) -> None:
        self.edges = edges
        self.poly = poly
        self.closed = closed


def _loops(el: ShapeElement, m: Affine) -> list[_Loop]:
    out = []
    for segs, closed in _element_subpaths(el):
        edges, poly = [], []
        for seg in segs:
            try:
                e = _segment_edge(m, seg)
            except (ValueError, RuntimeError, ZeroDivisionError):  # a degenerate segment is left out
                e = None
            if e is not None:
                edges.append(e)
                poly.extend(_segment_points(m, seg))
        if edges:
            out.append(_Loop(edges, poly, closed))
    return out


def _wire(edges: list):
    from build123d.topology import Wire

    return Wire(edges)


def _closed_edges(lp: _Loop) -> list:
    """The loop's edges with a closing segment when its ends do not meet (ocpsvg's closed_wire)"""
    from build123d.topology import Edge

    start, end = lp.edges[0].position_at(0), lp.edges[-1].position_at(1)
    if (start - end).length > 1e-7:
        return [*lp.edges, Edge.make_line(end, start)]
    return list(lp.edges)


def _area2(poly: Sequence[tuple[float, float]]) -> float:
    return sum(poly[k - 1][0] * poly[k][1] - poly[k][0] * poly[k - 1][1] for k in range(len(poly)))


def _inside(p: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    x, y = p
    inside = False
    j = len(poly) - 1
    for k in range(len(poly)):
        xi, yi = poly[k]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = k
    return inside


def _is_inside(a: _Loop, b: _Loop) -> bool:
    """Loop a's region lies inside loop b's (most of a's points inside b's polygon)"""
    if abs(_area2(a.poly)) >= abs(_area2(b.poly)):
        return False
    hits = sum(_inside(p, b.poly) for p in a.poly)
    return hits * 2 > len(a.poly)


class _NotAFace(ValueError):
    pass


def _make_face(outer: _Loop, inners: list[_Loop]):
    from build123d.topology import Face, _bridge

    try:
        node = _bridge.make_face(_wire(_closed_edges(outer))._edge_nodes(),
                                 [_wire(_closed_edges(lp))._edge_nodes() for lp in inners], normal=(0.0, 0.0, 1.0))
    except _bridge.CLEAN_ERRORS + (ValueError,) as e:  # the kernel or the loop check refused: not a face
        raise _NotAFace(str(e)) from None
    return Face(node)


def _faces_from_loops(loops: list[_Loop]) -> list:
    """Faces from unorganised, possibly nested closed loops (ocpsvg's faces_from_wire_soup)"""
    for lp in loops:
        if abs(_area2(lp.poly)) <= 1e-12 * max(1.0, max(abs(c) for p in lp.poly for c in p)) ** 2:
            raise _NotAFace("a loop encloses no area")
    if len(loops) < 2:
        return [_make_face(loops[0], [])]
    included: dict[int, set[int]] = {}
    for i, a in enumerate(loops):
        for j, b in enumerate(loops):
            if i != j and _is_inside(a, b):
                included.setdefault(i, set()).add(j)
    groups: dict[int, tuple[list[int], list[int]]] = {}
    for i in range(len(loops)):
        anc = included.get(i, set())
        if len(anc) % 2:
            parent = max(anc, key=lambda k: len(included.get(k, set())))
            groups.setdefault(parent, ([], []))[1].append(i)
        else:
            groups.setdefault(i, ([], []))[0].append(i)
    faces = []
    for outers, inners in groups.values():
        if len(outers) == 1:
            faces.append(_make_face(loops[outers[0]], [loops[k] for k in inners]))
        else:  # pragma: no cover - not expected (ocpsvg yields simple faces then)
            faces.extend(_make_face(loops[k], []) for k in outers + inners)
    return faces


# ---------------------------------------------------------------------------------------------------- document


class ColorAndLabel:
    """Colour and label of an SVG element (ocpsvg's ColorAndLabel)"""

    def __init__(self, element: ShapeElement, parents: Sequence[ParentElement], label_by: str = "id") -> None:
        self.fill_color = self._color(element.fill)
        self.stroke_color = self._color(element.stroke) or (0, 0, 0, 1)
        self.label = self._label(element, label_by)
        self.parent_labels = tuple(self._label(parent, label_by) for parent in parents)

    def color_for(self, shape: Any):
        """Fill color if shape should be filled stroke color otherwise."""
        from build123d.topology import Edge, Wire

        filled = not isinstance(shape, (Wire, Edge))
        return self.fill_color if filled and self.fill_color else self.stroke_color

    @staticmethod
    def _color(color: Optional[tuple[int, int, int, int]]):
        if color is None:
            return None
        return tuple(float(v) / 255 for v in color)

    @staticmethod
    def _label(element: Any, label_by: str) -> str:
        try:
            return str(element.values[label_by])
        except (KeyError, AttributeError):
            return ""

    @classmethod
    def Label_by(cls, label_by: str = "id"):
        def f(element: ShapeElement, parents: Sequence[ParentElement]):
            return cls(element, parents, label_by=label_by)

        return f


def _read(svg_file: Union[str, pathlib.Path, TextIO]) -> ET.Element:
    if isinstance(svg_file, (str, bytes, os.PathLike)):
        path = pathlib.Path(os.fsdecode(svg_file)).expanduser().resolve()
        return ET.parse(str(path)).getroot()
    text = svg_file.read()
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    return ET.fromstring(text)


def _viewport(root: ET.Element) -> tuple[Affine, ViewBox, bool]:
    """The root's viewBox -> viewport transform, the document view box as ocpsvg reports it, and whether
    the dimensions are possibly problematic (only one of width / height given)"""
    vals = _own_values(root)
    vb = _nums(vals.get("viewBox", ""))
    box = vb if len(vb) == 4 and vb[2] > 0 and vb[3] > 0 else None
    w_attr, h_attr = vals.get("width"), vals.get("height")
    has_w = w_attr is not None and not str(w_attr).strip().endswith("%")
    has_h = h_attr is not None and not str(h_attr).strip().endswith("%")
    if has_w and has_h:
        width, height = _length(w_attr), _length(h_attr)
    elif has_w and box:
        width = _length(w_attr)
        height = box[3] * width / box[2]
    elif has_h and box:
        height = _length(h_attr)
        width = box[2] * height / box[3]
    elif box:
        width, height = box[2], box[3]
    else:
        width, height = (_length(w_attr) if has_w else 0.0), (_length(h_attr) if has_h else 0.0)
    problematic = bool(box) and ((has_w and not has_h and width != box[2]) or (has_h and not has_w and height != box[3]))
    if not box or width <= 0 or height <= 0:
        return IDENT, ViewBox(width, height, 0.0, 0.0), problematic
    bx, by, bw, bh = box
    sx, sy = width / bw, height / bh
    par = vals.get("preserveAspectRatio", "xMidYMid meet").split()
    align = par[0] if par else "xMidYMid"
    tx = ty = 0.0
    if align != "none":
        s = max(sx, sy) if len(par) > 1 and par[1] == "slice" else min(sx, sy)
        sx = sy = s
        ex, ey = width - bw * s, height - bh * s
        tx = {"xMin": 0.0, "xMid": ex / 2, "xMax": ex}.get(align[:4], ex / 2)
        ty = {"YMin": 0.0, "YMid": ey / 2, "YMax": ey}.get(align[4:], ey / 2)
    m = (sx, 0.0, 0.0, sy, tx - bx * sx, ty - by * sy)
    return m, ViewBox(width, height, bx * width / bw, by * height / bh), problematic


def _wires_from_document(svg_file, metadata_factory, ignore_visibility: bool):
    import warnings

    root = _read(svg_file)
    ids = {el.attrib["id"]: el for el in root.iter() if "id" in el.attrib}
    m0, viewbox, problematic = _viewport(root)
    if problematic:
        warnings.warn("position of SVG document with only one of `width` or `height` may be incorrect", stacklevel=4)

    def items():
        for element, parents in _walk(root, {}, IDENT, (), ids, parse_display_none=ignore_visibility):
            if not ignore_visibility and element.values.get("visibility", "").strip() in ("hidden", "collapse"):
                continue
            loops = _loops(element, _mul(m0, element.transform))
            if not loops:
                continue
            meta = metadata_factory(element, parents) if callable(metadata_factory) else None
            yield loops, element.fill is not None, meta

    return items(), viewbox


def _doc_place(loops: list[_Loop], dx: float, dy: float, flip_y: bool) -> list[_Loop]:
    """Translate by the view box origin, then mirror Y (ocpsvg's doc_transform), exactly on the edges"""
    from build123d.geometry import Location, Plane, Vector

    out = []
    for lp in loops:
        edges = [e.translate(Vector(dx, dy, 0)) if (dx or dy) else e for e in lp.edges]
        poly = [(x + dx, y + dy) for x, y in lp.poly]
        if flip_y:
            edges = [e.mirror(Plane.XZ) for e in edges]
            poly = [(x, -y) for x, y in poly]
            # the mirrored wire runs the other way (ocpsvg reverses the mirrored shape)
            edges = [e.reversed() for e in reversed(edges)]
            poly = poly[::-1]
        out.append(_Loop(edges, poly, lp.closed))
    return out


def import_svg_document(
    svg_file: Union[str, pathlib.Path, TextIO],
    *,
    flip_y: bool = True,
    ignore_visibility: bool = False,
    metadata: Optional[Callable[[ShapeElement, Sequence[ParentElement]], Any]] = None,
) -> ItemsFromDocument:
    """Import shapes from an SVG document as faces and/or wires (ocpsvg's import_svg_document).

    Each visible shape and path is converted to zero or more Face if it is filled, and to zero or more Wire
    if it is not. Clipping, strokes widths and pattern fills are ignored, as in ocpsvg.
    """
    import logging

    logger = logging.getLogger(__name__)
    items, viewbox = _wires_from_document(svg_file, metadata, ignore_visibility)

    def shapes_of(loops: list[_Loop], filled: bool) -> list:
        placed = _doc_place(loops, viewbox.x, viewbox.y, flip_y)
        if filled:
            try:
                return _faces_from_loops(placed)
            except _NotAFace:
                logger.warning("filled shape could not be converted to face")
        return [_wire(_closed_edges(lp) if lp.closed else lp.edges) for lp in placed]

    def gen():
        for loops, filled, meta in items:
            for shape in shapes_of(loops, filled):
                yield (shape, meta) if metadata else shape

    vb = ViewBox(viewbox.width, viewbox.height, viewbox.x, -viewbox.y - viewbox.height) if flip_y else viewbox
    return ItemsFromDocument(gen(), vb)
