"""
Text outlines for the faber backend of build123d

Lays text out and turns its glyphs into build123d shapes, as OCCT's
Font_TextFormatter and StdPrs_BRepFont do for upstream build123d:

- the font size is the em size; outlines are taken exactly from the font
  (fontTools), lines as LINE edges, TrueType quadratic and CFF cubic
  segments as BEZIER edges, one edge per segment
- glyphs advance by their advance widths with the font's 'kern' pairs (what
  FreeType's FT_Get_Kerning reads); a tab advances to the next multiple of
  eight spaces from the line start, a line feed starts a new line one line
  spacing (ascender - descender + line gap) lower
- each line is aligned horizontally on its advance extent [0, width]; the block
  vertically: TOP puts the first ascender at 0, TOPFIRSTLINE the first
  baseline, BOTTOM the last baseline, CENTER the middle of the lines' spacing
- a glyph is a Face (or a Compound of Faces) with outer outlines found by
  winding direction and holes inside them; a single-stroke font's glyph is a
  Wire (or Compound of Wires) of its open strokes
"""

from __future__ import annotations

from functools import lru_cache

from fontTools.pens.basePen import BasePen  # type: ignore
from fontTools.ttLib import TTFont, TTLibError  # type: ignore

from build123d.build_enums import TextAlign
from build123d.geometry import Vector

TAB_SIZE = 8


class _SegmentPen(BasePen):
    """Collects contours as lists of segments: ("line", p0, p1) or
    ("bezier", p0, c..., p1) in font units"""

    def __init__(self, glyph_set):
        super().__init__(glyph_set)
        self.contours: list[tuple[list[tuple], bool]] = []
        self._segments: list[tuple] = []
        self._start = None

    def _moveTo(self, pt):  # pylint: disable=invalid-name
        self._flush(False)
        self._start = pt

    def _lineTo(self, pt):  # pylint: disable=invalid-name
        current = self._getCurrentPoint()
        if current != pt:
            self._segments.append(("line", current, pt))

    def _curveToOne(self, pt1, pt2, pt3):  # pylint: disable=invalid-name
        self._segments.append(("bezier", self._getCurrentPoint(), pt1, pt2, pt3))

    def _qCurveToOne(self, pt1, pt2):  # pylint: disable=invalid-name
        self._segments.append(("bezier", self._getCurrentPoint(), pt1, pt2))

    def _closePath(self):  # pylint: disable=invalid-name
        self._flush(True)

    def _endPath(self):  # pylint: disable=invalid-name
        self._flush(False)

    def _flush(self, closed: bool):
        if self._segments:
            self.contours.append((self._segments, closed))
        self._segments = []


@lru_cache(maxsize=32)
def _open_font(path: str, face_id: int):
    """The fontTools font and the variable-font location of a face"""
    index, instance = face_id & 0xFFFF, face_id >> 16
    font = TTFont(path, fontNumber=index, lazy=True) if path.lower().endswith(
        (".ttc", ".otc")
    ) else _open_single(path, index)
    location = None
    if instance and "fvar" in font:
        instances = font["fvar"].instances
        if 0 < instance <= len(instances):
            location = dict(instances[instance - 1].coordinates)
    return font, location


def _open_single(path: str, index: int):
    try:
        return TTFont(path, lazy=True)
    except TTLibError:
        # a collection with a .ttf extension
        return TTFont(path, fontNumber=index, lazy=True)


class _FontMetrics:
    """What layout needs from a font face, in model units at a size"""

    def __init__(self, path: str, face_id: int, size: float):
        font, location = _open_font(path, face_id)
        self.font = font
        self.scale = size / font["head"].unitsPerEm
        try:
            self.glyph_set = font.getGlyphSet(location=location) if location else font.getGlyphSet()
        except TypeError:  # pragma: no cover - old fontTools
            self.glyph_set = font.getGlyphSet()
        self.cmap = font.getBestCmap() or {}
        hhea = font["hhea"] if "hhea" in font else None
        asc, desc, gap = (hhea.ascent, hhea.descent, hhea.lineGap) if hhea else (0, 0, 0)
        if asc == 0 and desc == 0 and "OS/2" in font:
            os2 = font["OS/2"]
            asc, desc, gap = os2.sTypoAscender, os2.sTypoDescender, os2.sTypoLineGap
            if asc == 0 and desc == 0:
                asc, desc, gap = os2.usWinAscent, -os2.usWinDescent, 0
        self.ascender = asc * self.scale
        self.line_spacing = (asc - desc + gap) * self.scale
        self.kern: dict[tuple[str, str], int] = {}
        if "kern" in font:
            for table in getattr(font["kern"], "kernTables", []):
                pairs = getattr(table, "kernTable", None)
                if pairs and getattr(table, "coverage", 1) & 1:
                    for pair, value in pairs.items():
                        self.kern.setdefault(pair, value)

    def glyph_name(self, char: str) -> str:
        name = self.cmap.get(ord(char))
        if name is None or name not in self.glyph_set:
            return ".notdef" if ".notdef" in self.glyph_set else next(iter(self.glyph_set.keys()))
        return name

    def advance(self, char: str, next_char: str | None) -> float:
        name = self.glyph_name(char)
        width = self.glyph_set[name].width
        if next_char is not None and self.kern:
            width += self.kern.get((name, self.glyph_name(next_char)), 0)
        return width * self.scale

    def contours(self, char: str):
        pen = _SegmentPen(self.glyph_set)
        self.glyph_set[self.glyph_name(char)].draw(pen)
        return pen.contours


def _layout(txt: str, metrics: _FontMetrics, halign: TextAlign, valign: TextAlign):
    """(char, x, y) of every drawn character's origin"""
    lines: list[list[tuple[str, float]]] = [[]]
    widths: list[float] = []
    pen_x = 0.0
    chars = list(txt)
    for i, char in enumerate(chars):
        next_char = chars[i + 1] if i + 1 < len(chars) else None
        if next_char in ("\n",):
            next_char = None
        if char == "\n":
            widths.append(pen_x)
            lines.append([])
            pen_x = 0.0
            continue
        if char in "\r\a\f\b\v":
            continue
        if char == "\t":
            in_line = len(lines[-1])
            spaces = TAB_SIZE - in_line % TAB_SIZE
            lines[-1].append((" ", pen_x))
            pen_x += metrics.advance(" ", next_char) * spaces
            continue
        lines[-1].append((char, pen_x))
        pen_x += metrics.advance(char, next_char)
    widths.append(pen_x)

    n_lines = len(lines)
    ascender, spacing = metrics.ascender, metrics.line_spacing
    if valign == TextAlign.BOTTOM:
        top = ascender + (n_lines - 1) * spacing
    elif valign == TextAlign.CENTER:
        top = 0.5 * spacing * n_lines
    elif valign == TextAlign.TOPFIRSTLINE:
        top = ascender
    else:  # TOP
        top = 0.0

    placed = []
    for index, (line, width) in enumerate(zip(lines, widths)):
        if halign == TextAlign.LEFT:
            left = 0.0
        elif halign == TextAlign.RIGHT:
            left = -width
        else:
            left = -0.5 * width
        baseline = top - ascender - index * spacing
        for char, x in line:
            if char != " ":
                placed.append((char, x + left, baseline))
    return placed


def _signed_area(points: list[tuple[float, float]]) -> float:
    return 0.5 * sum(
        x0 * y1 - x1 * y0
        for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1])
    )


def _inside(point, polygon) -> bool:
    x, y = point
    inside = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


def _sample(segments) -> list[tuple[float, float]]:
    """A polygon through a contour, curves sampled, for classification"""
    points = []
    for seg in segments:
        kind, pts = seg[0], seg[1:]
        if kind == "line":
            points.append(pts[0])
            continue
        n = len(pts) - 1
        for k in range(8):
            t = k / 8
            # de Casteljau
            work = [tuple(p) for p in pts]
            for level in range(n):
                work = [
                    ((1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1])
                    for a, b in zip(work, work[1:])
                ]
                del level
            points.append(work[0])
    return points


def _edges_of(segments, scale: float, dx: float, dy: float):
    # pylint: disable=import-outside-toplevel
    from build123d.topology import Edge

    def pt(p):
        return Vector(p[0] * scale + dx, p[1] * scale + dy, 0)

    edges = []
    for seg in segments:
        kind, pts = seg[0], [pt(p) for p in seg[1:]]
        if (pts[0] - pts[-1]).length < 1e-9 and kind == "line":
            continue
        if kind == "line":
            edges.append(Edge.make_line(pts[0], pts[1]))
        else:
            edges.append(Edge.make_bezier(*pts))
    return edges


def _close(segments):
    """A closed contour's closing line, as FreeType closes it"""
    first, last = segments[0][1], segments[-1][-1]
    if first != last:
        segments = segments + [("line", last, first)]
    return segments


def glyph_shape(metrics: _FontMetrics, char: str, x: float, y: float, single_stroke: bool):
    """The shape of one glyph with its origin at (x, y), None when empty"""
    # pylint: disable=import-outside-toplevel
    from build123d.topology import Compound, Face, Wire

    contours = metrics.contours(char)
    if not contours:
        return None
    scale = metrics.scale
    if single_stroke:
        wires = []
        for segments, _closed in contours:
            edges = _edges_of(segments, scale, x, y)
            if edges:
                wires.append(Wire(edges))
        if not wires:
            return None
        return wires[0] if len(wires) == 1 else Compound(wires)

    closed = [_close(segments) for segments, _ in contours]
    polygons = [_sample(segments) for segments in closed]
    areas = [_signed_area(p) for p in polygons]
    keep = [i for i, a in enumerate(areas) if abs(a) > 1e-12]
    if not keep:
        return None
    outer_sign = 1 if areas[max(keep, key=lambda i: abs(areas[i]))] > 0 else -1
    outers = [i for i in keep if areas[i] * outer_sign > 0]
    holes = [i for i in keep if areas[i] * outer_sign < 0]
    owned: dict[int, list[int]] = {i: [] for i in outers}
    for hole in holes:
        probe = polygons[hole][0]
        containing = [i for i in outers if _inside(probe, polygons[i])]
        if containing:
            owner = min(containing, key=lambda i: abs(areas[i]))
            owned[owner].append(hole)
    faces = []
    for outer in outers:
        outer_wire = Wire(_edges_of(closed[outer], scale, x, y))
        inner_wires = [Wire(_edges_of(closed[h], scale, x, y)) for h in owned[outer]]
        face = Face(outer_wire, inner_wires)
        if face.normal_at().Z < 0:
            face = -face
        faces.append(face)
    if not faces:
        return None
    return faces[0] if len(faces) == 1 else Compound(faces)


def resolve_font(font="Arial", font_path=None, font_style=None):
    """Compound.resolve_font: upstream 0.14.0's body over the Python registry"""
    # pylint: disable=import-outside-toplevel
    from os import fspath

    from build123d.build_enums import FontStyle
    from build123d.text import FONT_ASPECT, FontManager

    font_style = FontStyle.REGULAR if font_style is None else font_style
    requested_path = fspath(font_path) if font_path is not None else None
    manager = FontManager()

    if requested_path and manager.check_font(requested_path):
        face_names = manager.register_font(requested_path, True, False)
        selected_name = font if font in face_names else face_names[0]
    else:
        selected_name = font

    system_font = manager.find_font(selected_name, font_style)
    if system_font is None:
        raise ValueError(f"No font is available to draw text in ('{font}' requested)")
    aspect = FONT_ASPECT[font_style]
    return (
        system_font.FontName().ToCString(),
        system_font.FontPath(aspect).ToCString(),
        system_font,
    )


def make_text(
    cls,
    txt,
    font_size,
    font="Arial",
    font_path=None,
    font_style=None,
    text_align=(TextAlign.CENTER, TextAlign.CENTER),
    align=None,
    position_on_path=0.0,
    text_path=None,
    single_line_width=0.0,
):
    """Compound.make_text: upstream 0.14.0's body with the glyphs drawn here"""
    # pylint: disable=import-outside-toplevel, too-many-arguments, too-many-locals
    from build123d.build_enums import FontStyle
    from build123d.geometry import Axis, logger
    from build123d.text import FONT_ASPECT
    from build123d.topology import Compound, Face, Wire
    from build123d.topology.utils import tuplify

    font_style = FontStyle.REGULAR if font_style is None else font_style

    def position_glyph(glyph, path, position):
        bbox = glyph.bounding_box()
        face_bottom_center = Vector((bbox.min.X + bbox.max.X) / 2, 0, 0)
        relative_position_on_wire = position + face_bottom_center.X / path.length
        wire_tangent = path.tangent_at(relative_position_on_wire)
        wire_angle = Vector(1, 0, 0).get_signed_angle(wire_tangent)
        wire_position = path.position_at(relative_position_on_wire)
        return glyph.translate(wire_position - face_bottom_center).rotate(
            Axis(wire_position, (0, 0, 1)),
            -wire_angle,
        )

    resolved_font, resolved_font_path, system_font = cls.resolve_font(
        font, font_path, font_style
    )

    if text_align[0] not in [TextAlign.LEFT, TextAlign.CENTER, TextAlign.RIGHT]:
        raise ValueError(
            "Horizontal TextAlign must be LEFT, CENTER, or RIGHT. "
            f"Got {text_align[0]}"
        )
    if text_align[1] not in [
        TextAlign.BOTTOM,
        TextAlign.CENTER,
        TextAlign.TOP,
        TextAlign.TOPFIRSTLINE,
    ]:
        raise ValueError(
            "Vertical TextAlign must be BOTTOM, CENTER, TOP, or TOPFIRSTLINE. "
            f"Got {text_align[1]}"
        )

    logger.info(
        "Creating text with font %s located at %s", resolved_font, resolved_font_path
    )

    draw_path, face_id, _ = system_font.FontPathAny(FONT_ASPECT[font_style])
    single_stroke = system_font.IsSingleStrokeFont()
    glyphs = text_shapes(
        txt, str(draw_path), face_id, font_size, text_align[0], text_align[1], single_stroke
    )
    text_flat = Compound(glyphs)

    align_text = tuplify(align, 2)
    if glyphs:
        text_flat = text_flat.translate(
            Vector(*text_flat.bounding_box().to_align_offset(align_text))
        )

    if text_path and glyphs:
        glyph_list = text_flat.get_top_level_shapes()
        text_flat = Compound(
            [position_glyph(g, text_path, position_on_path) for g in glyph_list]
        )

    def _make_face(edges):
        face = Face(Wire.combine(edges)[0])
        if face.normal_at().Z < 0:  # flip up-side-down faces
            face = -face
        return face

    if single_stroke and single_line_width > 0 and glyphs:
        outline = [e.offset_2d(single_line_width / 2) for e in text_flat.edges()]
        outline = [_make_face(o.edges()) for o in outline]
        if len(outline) > 1:
            merged = outline[0].fuse(*outline[1:])
            text_flat = Compound(merged.get_top_level_shapes())
        else:
            text_flat = Compound(outline)
        if any(not f.is_valid for f in text_flat.get_top_level_shapes()):
            raise ValueError(
                "single_line_width "
                f"({single_line_width}) is too large for the text and "
                "produces invalid faces. Try a smaller width"
            )

    return text_flat


def text_shapes(
    txt: str,
    font_path: str,
    face_id: int,
    font_size: float,
    halign: TextAlign,
    valign: TextAlign,
    single_stroke: bool,
) -> list:
    """The glyph shapes of a text, laid out"""
    metrics = _FontMetrics(font_path, face_id, float(font_size))
    shapes = []
    for char, x, y in _layout(txt, metrics, halign, valign):
        shape = glyph_shape(metrics, char, x, y, single_stroke)
        if shape is not None:
            shapes.append(shape)
    return shapes
