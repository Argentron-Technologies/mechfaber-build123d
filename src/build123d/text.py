"""
build123d font and text objects

name: text.py
by:   jwagenet
date: July 28th 2025

desc:
    This python module contains font and text objects.

backend note:
    Upstream wraps OCCT's process-wide font manager (Font_FontMgr) and its
    Font_SystemFont records. This backend has no OCCT, so the same database is
    kept here in Python (``FontRegistry`` / ``SystemFont``) with the method
    names of the OCCT classes, which ``FontManager.manager``,
    ``FontManager.find_font`` and ``FontManager.check_font`` hand out as
    upstream does. Strings come back as ``AsciiString`` (a ``str`` with
    ``ToCString()``), and every method that took a ``TCollection_AsciiString``
    takes a plain ``str`` too. Glyph outlines are read with fontTools
    (``build123d._text_outline``).

"""

from __future__ import annotations

import glob
import logging
import os
import platform
from dataclasses import dataclass
from enum import IntEnum

from fontTools.ttLib import (  # type: ignore
    TTFont,
    TTLibError,
    TTLibFileIsCollectionError,
    ttCollection,
)

from build123d.build_enums import FontStyle

logger = logging.getLogger("build123d")


class FontAspect(IntEnum):
    """A style of a font family, numbered as OCCT's Font_FontAspect"""

    UNDEFINED = -1
    REGULAR = 0
    BOLD = 1
    ITALIC = 2
    BOLDITALIC = 3


# the OCCT names upstream imports from OCP.Font
Font_FA_Undefined = FontAspect.UNDEFINED
Font_FA_Regular = FontAspect.REGULAR
Font_FA_Bold = FontAspect.BOLD
Font_FA_Italic = FontAspect.ITALIC
Font_FA_BoldItalic = FontAspect.BOLDITALIC

FONT_ASPECT = {
    FontStyle.REGULAR: Font_FA_Regular,
    FontStyle.BOLD: Font_FA_Bold,
    FontStyle.ITALIC: Font_FA_Italic,
    FontStyle.BOLDITALIC: Font_FA_BoldItalic,
}

_ASPECT_NAMES = {
    FontAspect.REGULAR: "regular",
    FontAspect.BOLD: "bold",
    FontAspect.ITALIC: "italic",
    FontAspect.BOLDITALIC: "bold-italic",
}


def _text(value) -> str:
    """A str from a str or anything with OCCT's ToCString()"""
    if isinstance(value, str):
        return str(value)
    to_c = getattr(value, "ToCString", None)
    if to_c is not None:
        return to_c()
    return str(value)


class AsciiString(str):
    """A str that also answers OCCT's TCollection_AsciiString.ToCString()"""

    def ToCString(self) -> str:  # pylint: disable=invalid-name
        """The string itself"""
        return str(self)


class SystemFont:
    """A registered font family: a file and face index for each aspect.

    The counterpart of OCCT's Font_SystemFont, with its method names.
    """

    # pylint: disable=invalid-name

    def __init__(self, name):
        self._name = _text(name)
        self._paths: dict[FontAspect, tuple[str, int]] = {}
        self._single_stroke = False

    def __repr__(self) -> str:
        return f"SystemFont({self.ToString()})"

    def FontName(self) -> AsciiString:
        """The family name"""
        return AsciiString(self._name)

    def FontKey(self) -> AsciiString:
        """The name looked up by: the family name in lower case"""
        return AsciiString(self._name.lower())

    def SetFontPath(self, aspect, path, face_id: int = 0) -> None:
        """Set the file (and face within it) of one aspect"""
        self._paths[FontAspect(aspect)] = (_text(path), int(face_id))

    def HasFontAspect(self, aspect) -> bool:
        """Is this aspect available?"""
        return FontAspect(aspect) in self._paths

    def FontPath(self, aspect) -> AsciiString:
        """The file of an aspect, empty when the family doesn't have it"""
        return AsciiString(self._paths.get(FontAspect(aspect), ("", 0))[0])

    def FontFaceId(self, aspect) -> int:
        """The face of the file of an aspect: its index in a collection in the
        low 16 bits, the named instance of a variable font above them"""
        return self._paths.get(FontAspect(aspect), ("", 0))[1]

    def FontPathAny(self, aspect) -> tuple[AsciiString, int, FontAspect]:
        """The file, face and aspect drawn for a requested aspect: the aspect
        itself, else regular, else whatever the family has"""
        aspect = FontAspect(aspect)
        for candidate in (aspect, FontAspect.REGULAR, *self._paths):
            if candidate in self._paths:
                path, face = self._paths[candidate]
                return AsciiString(path), face, candidate
        return AsciiString(""), 0, FontAspect.UNDEFINED

    def SetSingleStrokeFont(self, single_stroke: bool) -> None:
        """Mark the font as drawn with strokes (open lines) rather than outlines"""
        self._single_stroke = bool(single_stroke)

    def IsSingleStrokeFont(self) -> bool:
        """Is the font drawn with strokes?"""
        return self._single_stroke

    def ToString(self) -> AsciiString:
        """A description: name, aspects and paths"""
        aspects = ",".join(_ASPECT_NAMES[a] for a in sorted(self._paths))
        paths = ";".join(p for p, _ in (self._paths[a] for a in sorted(self._paths)))
        return AsciiString(f"'{self._name}' [aspects: {aspects}] [paths: {paths}]")

    def IsEqual(self, other: SystemFont) -> bool:
        """Same family (by key)?"""
        return self.FontKey() == other.FontKey()


def _system_font_dirs() -> list[str]:
    """The folders the system's fonts are installed in"""
    if platform.system() == "Windows":  # pragma: no cover
        try:
            user = os.getlogin()
        except OSError:
            user = os.environ.get("USERNAME", "")
        return [
            "C:/Windows/Fonts",
            f"C:/Users/{user}/AppData/Local/Microsoft/Windows/Fonts",
        ]
    if platform.system() == "Darwin":  # pragma: no cover
        return [
            "/System/Library/Fonts",
            "/System/Library/Fonts/Supplemental",
            "/Library/Fonts",
            "/Library/Fonts/Supplemental",
            os.path.expanduser("~/Library/Fonts"),
        ]
    base_paths = [  # Linux / Unix
        "/system/fonts",
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.expanduser("~/.fonts"),
        os.path.expanduser("~/.local/share/fonts"),
    ]
    return [
        root
        for path in base_paths
        if os.path.exists(path)
        for root, _, _ in os.walk(path)
    ]


# Generic family names and the fonts they stand for, tried in order (OCCT's
# Font_NOF_* aliases); the first of the sans-serif list is the fallback when a
# requested font isn't found
_GENERIC_ALIASES = {
    "sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "FreeSans",
                   "Noto Sans", "Verdana", "Tahoma"],
    "serif": ["Times New Roman", "Times", "DejaVu Serif", "Liberation Serif", "FreeSerif",
              "Noto Serif", "Georgia"],
    "monospace": ["Courier New", "Courier", "DejaVu Sans Mono", "Liberation Mono",
                  "FreeMono", "Noto Mono", "Menlo", "Consolas"],
}
_GENERIC_ALIASES["sans"] = _GENERIC_ALIASES["sans-serif"]
_GENERIC_ALIASES["mono"] = _GENERIC_ALIASES["monospace"]


class FontRegistry:
    """The process-wide font database: families by name, aliases, and the
    system's fonts found on first use. The counterpart of OCCT's Font_FontMgr,
    with its method names."""

    # pylint: disable=invalid-name

    _instance: FontRegistry | None = None

    def __init__(self):
        self._fonts: dict[str, SystemFont] = {}
        self._aliases: dict[str, list[str]] = {}
        self._initialised = False

    @classmethod
    def GetInstance_s(cls) -> FontRegistry:
        """The process-wide registry"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    GetInstance = GetInstance_s

    def _ensure_init(self):
        """Find the system's fonts the first time the database is used"""
        if not self._initialised:
            self._initialised = True
            self.InitFontDataBase()

    def InitFontDataBase(self) -> None:
        """Clear the database and fill it with the system's fonts"""
        self._initialised = True
        self._fonts.clear()
        for path in _system_font_dirs():
            if os.path.isdir(path):
                for file_path in _font_files(path):
                    for face in _faces_of_file(file_path):
                        self.RegisterFont(face, False)

    def ClearFontDataBase(self) -> None:
        """Forget every registered font (aliases are kept)"""
        self._initialised = True
        self._fonts.clear()

    def RegisterFont(self, font: SystemFont, override: bool = False) -> bool:
        """Add a family, or the aspects a registered family of that name lacks
        (all given aspects with ``override``). False when an aspect it gives is
        already registered from another file and isn't overridden."""
        self._ensure_init()
        key = font.FontKey()
        old = self._fonts.get(key)
        if old is None:
            self._fonts[key] = font
            return True
        result = True
        for aspect in FontAspect:
            if aspect == FontAspect.UNDEFINED or not font.HasFontAspect(aspect):
                continue
            new = (font.FontPath(aspect), font.FontFaceId(aspect))
            if old.HasFontAspect(aspect) and (
                old.FontPath(aspect), old.FontFaceId(aspect)
            ) == new:
                continue
            if override or not old.HasFontAspect(aspect):
                old.SetFontPath(aspect, *new)
            else:
                result = False
        return result

    def GetAvailableFonts(self) -> list[SystemFont]:
        """Every registered family"""
        self._ensure_init()
        return list(self._fonts.values())

    def AddFontAlias(self, alias, font_name) -> bool:
        """Let ``alias`` find ``font_name`` (several fonts may share an alias:
        the first registered one is used)"""
        alias, font_name = _text(alias).lower(), _text(font_name)
        names = self._aliases.setdefault(alias, [])
        if font_name.lower() in (n.lower() for n in names):
            return False
        names.append(font_name)
        return True

    def RemoveFontAlias(self, alias, font_name="") -> bool:
        """Remove one font from an alias, or the whole alias with no font"""
        alias, font_name = _text(alias).lower(), _text(font_name)
        if alias not in self._aliases:
            return False
        if not font_name:
            del self._aliases[alias]
            return True
        names = self._aliases[alias]
        kept = [n for n in names if n.lower() != font_name.lower()]
        if len(kept) == len(names):
            return False
        if kept:
            self._aliases[alias] = kept
        else:
            del self._aliases[alias]
        return True

    def GetAllAliases(self, aliases: list | None = None) -> list[AsciiString]:
        """The alias names (appended to ``aliases`` when one is given)"""
        found = [AsciiString(a) for a in self._aliases]
        if aliases is not None:
            aliases.extend(found)
        return found

    def GetFontAliases(self, alias, fonts: list | None = None) -> list[AsciiString]:
        """The fonts an alias stands for"""
        found = [AsciiString(f) for f in self._aliases.get(_text(alias).lower(), [])]
        if fonts is not None:
            fonts.extend(found)
        return found

    def _lookup(self, name: str) -> SystemFont | None:
        """A family by name or alias, without fallback"""
        key = name.lower()
        if key in self._fonts:
            return self._fonts[key]
        candidates = self._aliases.get(key, []) or _GENERIC_ALIASES.get(key, [])
        for candidate in candidates:
            if candidate.lower() in self._fonts:
                return self._fonts[candidate.lower()]
        return None

    def FindFont(self, name, aspect=FontAspect.REGULAR, strict: bool = False):
        """The family of a name (or alias). Not found, a sans-serif font
        stands in for it (with a warning), as OCCT does, unless ``strict``."""
        self._ensure_init()
        name = _text(name)
        found = self._lookup(name)
        if found is not None or strict:
            return found
        fallback = self._lookup("sans-serif")
        if fallback is None and self._fonts:
            fallback = sorted(self._fonts.values(), key=lambda f: f.FontKey())[0]
        if fallback is not None:
            logger.warning(
                "unable to find font '%s' [%s]; %s is used instead",
                name,
                _ASPECT_NAMES.get(FontAspect(aspect), "regular"),
                fallback.ToString(),
            )
        return fallback

    def CheckFont(self, path) -> SystemFont | None:
        """The family a font file holds (its first face), None when the file
        isn't a readable font"""
        path = _text(path)
        if not os.path.isfile(path):
            return None
        faces = _faces_of_file(path)
        return faces[0] if faces else None


def _font_files(folder: str) -> list[str]:
    """The font files directly in a folder"""
    found = []
    for ext in ["ttf", "otf", "ttc"]:
        for result in glob.glob(os.path.join(os.path.normpath(folder), "*" + ext)):
            if os.path.isfile(result):
                found.append(result)
    return found


def _faces_of_file(path: str) -> list[SystemFont]:
    """Every face of a font file as a SystemFont, none for an unreadable file"""
    try:
        return _load_faces(path)
    except (TTLibError, OSError, ValueError, KeyError, AssertionError, IndexError):
        return []


# the faces read from a file, by (path, mtime, size): the system's fonts are
# registered again by every reset of the database
_FACE_CACHE: dict[tuple[str, int, int], list[tuple[str, FontAspect, str, int, bool]]] = {}


def _load_faces(path: str) -> list[SystemFont]:
    """Read every face of a font file (raises for a bad file)"""
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    records = _FACE_CACHE.get(key)
    if records is None:
        _, ext = os.path.splitext(path)
        if ext.strip(".").lower() == "ttc":
            fonts = ttCollection.TTCollection(path, lazy=True).fonts
        else:
            try:
                fonts = [TTFont(path, lazy=True)]
            except TTLibFileIsCollectionError:
                fonts = ttCollection.TTCollection(path, lazy=True).fonts
        records = []
        for face_index, font in enumerate(fonts):
            for face in FontManager._get_font_faces(None, font, path, face_index):
                aspect = next(a for a in FontAspect if face.HasFontAspect(a))
                records.append(
                    (
                        face._name,
                        aspect,
                        str(face.FontPath(aspect)),
                        face.FontFaceId(aspect),
                        face.IsSingleStrokeFont(),
                    )
                )
        _FACE_CACHE[key] = records
    faces = []
    for name, aspect, file_path, face_id, single in records:
        face = SystemFont(name)
        face.SetFontPath(aspect, file_path, face_id)
        face.SetSingleStrokeFont(single)
        faces.append(face)
    return faces


@dataclass(frozen=True)
class FontInfo:
    """Representation for registered font.

    Not immediately compatible with Font_SystemFont, which only contains a single
    style/aspect.
    """

    name: str
    styles: tuple[FontStyle, ...]

    def __repr__(self) -> str:
        style_names = tuple(s.name for s in self.styles)
        return f"Font(name={self.name!r}, styles={style_names})"


class FontManager:
    """Wrap the process-wide font registry (OCCT's Font_FontMgr upstream)"""

    bundled_path = "data/fonts"
    # Relief SingleLine, by the Relief SingleLine Project Authors (OFL 1.1),
    # rebuilt from its source without the conventions its TrueType export
    # needs: every stroke is one open or closed path of cubic curves with
    # true corners and exactly smooth joints, which the kernel offsets and
    # fuses cleanly. tools/clean_singleline_font.py makes it.
    bundled_fonts = [
        (
            "Relief SingleLine Clean",
            "reliefsinglelineclean/ReliefSingleLineClean-Regular.otf",
            True,
        )
    ]

    def __init__(self):
        """Initialize FontManager

        Bundled fonts are added to the global registry if they haven't already
        """
        self.manager = FontRegistry.GetInstance_s()

        # Check if the registry is already initialized. "singleline" alias is canary
        aliases = [str(a) for a in self.manager.GetAllAliases()]

        if "singleline" not in aliases:
            if platform.system() == "Windows":  # pragma: no cover
                self.register_system_fonts()

            working_path = os.path.dirname(os.path.abspath(__file__))
            for font in self.bundled_fonts:
                font_path = os.path.normpath(
                    os.path.join(working_path, self.bundled_path, font[1])
                )
                self.register_font(font_path, single_stroke=font[2])

            self.manager.AddFontAlias("singleline", "Relief SingleLine Clean")

    def available_fonts(self) -> list[FontInfo]:
        """Get list of available fonts by name and available styles (also called aspects)"""

        font_aspects = {
            "REGULAR": Font_FA_Regular,
            "BOLD": Font_FA_Bold,
            "BOLDITALIC": Font_FA_BoldItalic,
            "ITALIC": Font_FA_Italic,
        }

        font_list = []
        for f in self.manager.GetAvailableFonts():
            avail_aspects = tuple(
                FontStyle[n] for n, a in font_aspects.items() if f.HasFontAspect(a)
            )
            font_list.append(FontInfo(f.FontName().ToCString(), avail_aspects))

        font_list.sort(key=lambda x: x.name)

        return font_list

    def check_font(self, path: str) -> SystemFont | None:
        """Check if font exists at path and return system font"""
        return self.manager.CheckFont(path)

    def find_font(self, name: str, style: FontStyle) -> SystemFont:
        """Find font in FontManager library by name and style"""
        return self.manager.FindFont(name, FONT_ASPECT[style])

    def register_font(
        self, path: str, override: bool = False, single_stroke: bool = False
    ) -> list[str]:
        """Register all font faces in a font file and return font face names."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"No such font file: '{path}'")
        _, ext = os.path.splitext(path)
        try:
            if ext.strip(".").lower() == "ttc":  # pragma: no cover
                fonts = ttCollection.TTCollection(path)
            else:
                try:
                    fonts = [TTFont(path)]
                except TTLibFileIsCollectionError:
                    # Some files carry a .ttf extension but actually contain a
                    # TrueType Collection; fall back to loading them as one.
                    fonts = ttCollection.TTCollection(path)

            # FontTools may defer parsing tables until they are accessed, so
            # extract every face before registering any of them. A font's
            # position in its file is what selects it when the text is drawn.
            system_fonts = [
                face
                for face_index, font in enumerate(fonts)
                for face in self._get_font_faces(font, path, face_index)
            ]
        except (TTLibError, AssertionError, KeyError, ValueError) as err:
            logger.warning("Failed to load font file '%s': %s", path, err)
            return []

        font_faces = []
        for font in system_fonts:
            font_faces.append(font.FontName().ToCString())
            font.SetSingleStrokeFont(single_stroke)
            self.manager.RegisterFont(font, override)

        return font_faces

    def register_folder(
        self, path: str, override: bool = False, single_stroke: bool = False
    ) -> list[str]:
        """Register all fonts in a folder"""
        font_faces: list[str] = []
        for result in _font_files(path):
            font_faces += self.register_font(result, override, single_stroke)
        return list(set(font_faces))

    def register_system_fonts(self):
        """(Re)register the system's fonts, as found in the platform's font
        folders"""
        for path in _system_font_dirs():
            if os.path.exists(path):
                for file_path in _font_files(path):
                    for face in _faces_of_file(file_path):
                        self.manager.RegisterFont(face, False)

    def _get_font_faces(
        self, ft_font: TTFont, path: str, face_index: int = 0
    ) -> list[SystemFont]:  # pragma: no cover
        """Extract font info from font files and return list of font object.

        Args:
            ft_font (TTFont): one font of the file
            path (str): the font file
            face_index (int, optional): position of the font within a font
                collection. Defaults to 0.
        """

        family, sub, preferred, preferred_sub = "", "", "", ""
        for record in ft_font["name"].names:
            try:
                value = record.toUnicode()
            except UnicodeDecodeError:
                continue

            if record.nameID == 1 and family == "":
                family = value
            elif record.nameID == 2 and sub == "":
                sub = value
            elif record.nameID == 16 and preferred == "":
                preferred = value
            elif record.nameID == 17 and preferred_sub == "":
                preferred_sub = value

        # A font of a large family names itself twice: once to fit four styles
        # ("Avenir Black", "Regular") and once in full ("Avenir", "Black"). The
        # full family goes with the full style, or every weight is "Avenir"
        if preferred != "":
            family = preferred
            sub = preferred_sub if preferred_sub != "" else sub

        # The font as it stands, then each named instance of a variable font.
        # Instances are numbered from 1, in the order the font lists them; an
        # instance is named by the first readable record of its name, as the
        # family and subfamily are.
        styles = [(0, sub)]
        if "fvar" in ft_font:
            for instance, definition in enumerate(ft_font["fvar"].instances, start=1):
                for record in ft_font["name"].names:
                    if record.nameID != definition.subfamilyNameID:
                        continue
                    try:
                        styles.append((instance, record.toUnicode()))
                    except UnicodeDecodeError:
                        continue
                    break

        # Replicate OCCT font aspect substitution rules, but make them correct
        # - OCCT treats "Oblique" as "Italic", which seems fine
        # - OCCT treats "Book" as "Regular", which is wrong
        aspects = ["Regular", "Bold", "Italic", "Oblique"]
        fonts: list[SystemFont] = []
        for instance, subfamily in styles:
            labels = subfamily.split()
            matches = {aspect for aspect in aspects if aspect in labels}

            if "Bold" in matches:
                labels = [
                    label
                    for label in labels
                    if label not in ("Bold", "Italic", "Oblique")
                ]
                if "Italic" in matches or "Oblique" in matches:
                    aspect = Font_FA_BoldItalic
                else:
                    aspect = Font_FA_Bold
            elif "Italic" in matches or "Oblique" in matches:
                labels = [
                    label for label in labels if label not in ("Italic", "Oblique")
                ]
                aspect = Font_FA_Italic
            else:
                labels = [] if "Regular" in matches else labels
                aspect = Font_FA_Regular

            subfamily = " ".join(labels)
            font_name = " ".join([family, subfamily]) if subfamily != "" else family
            font_name = font_name.strip()

            system_font = SystemFont(font_name)
            # the font in the low 16 bits and the instance above, as FreeType
            system_font.SetFontPath(aspect, path, face_index | (instance << 16))
            system_font.SetSingleStrokeFont(
                system_font.FontKey().ToCString().startswith("olf ")
            )

            fonts.append(system_font)

        return fonts


def available_fonts() -> list[FontInfo]:
    """Get available fonts without initializing the font manager on import."""
    return FontManager().available_fonts()
