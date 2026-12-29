"""build123d import definitions

build123d's API on mechfaber_cad_kernel, with whichever kernel adapter is active. OCP is refused with the build123d replacement named
(build123d._ocp_refusal).
"""

from build123d import _ocp_refusal

_ocp_refusal.install()


def _warn_if_upstream_installed() -> None:
    """mechfaber-build123d replaces upstream build123d: both install the build123d package"""
    try:
        from importlib import metadata

        metadata.distribution("build123d")
    except Exception:  # pylint: disable=broad-except
        return
    import warnings

    warnings.warn(
        "the upstream 'build123d' distribution is installed next to mechfaber-build123d; they share the "
        "build123d package and conflict: uninstall one",
        stacklevel=2,
    )


_warn_if_upstream_installed()

from build123d.build_common import *
from build123d.build_constants import *
from build123d.build_enums import *
from build123d.sheet_utils import *
from build123d.build_line import *
from build123d.build_part import *
from build123d.build_sheet import *
from build123d.build_sketch import *
from build123d.exporters import *
from build123d.geometry import *
from build123d.importers import *
from build123d.import_dxf import import_dxf
from build123d.joints import *
from build123d.mesher import *
from build123d.objects_curve import *
from build123d.objects_part import *
from build123d.objects_sketch import *
from build123d.operations_generic import *
from build123d.operations_part import *
from build123d.operations_sheet import *
from build123d.operations_sketch import *
from build123d.pack import *
from build123d.topology import *
from build123d.drafting import *
from build123d.persistence import modify_copyreg
from build123d.exporters3d import *
from build123d.text import available_fonts, FontManager
from build123d.brep_from_stl import detect_primitives
from build123d.build_constants import (
    MC,
    MM,
    CM,
    M,
    IN,
    FT,
    THOU,
    UNITS_PER_METER,
    G,
    KG,
    G_PER_LB,
    LB,
    UNITS_PER_KILOGRAM,
)
from .version import version as __version__

modify_copyreg()

# faber backend extensions (not upstream): kernel selection and the active kernel's native format
from build123d._kernel_ext import (
    export_native,
    import_native,
    native_format,
    use_backend,
)


def __getattr__(name):
    if name == "__backend__":
        from build123d._kernel_ext import backend

        return backend()
    raise AttributeError(f"module 'build123d' has no attribute {name!r}")


__all__ = [
    # Length Constants
    "MC",
    "MM",
    "CM",
    "M",
    "IN",
    "FT",
    "THOU",
    # Unit Conversions
    "UNITS_PER_METER",
    # Mass Constants
    "G",
    "KG",
    "G_PER_LB",
    "LB",
    # Unit Conversions
    "UNITS_PER_KILOGRAM",
    # Enums
    "Align",
    "ApproxOption",
    "AngularDirection",
    "BendPosition",
    "CenterOf",
    "ContinuityLevel",
    "Convexity",
    "Extrinsic",
    "FontStyle",
    "FrameMethod",
    "GeomType",
    "HeadType",
    "Hit",
    "HemType",
    "SheetSurface",
    "Intrinsic",
    "Keep",
    "Kind",
    "Sagitta",
    "LengthFrom",
    "LengthMode",
    "MeshType",
    "Mode",
    "NumberDisplay",
    "PageSize",
    "Tangency",
    "PositionMode",
    "PrecisionMode",
    "ReliefType",
    "Select",
    "Side",
    "SortBy",
    "TextAlign",
    "Transition",
    "Unit",
    "Until",
    # Builders,
    "HexLocations",
    "PolarLocations",
    "Locations",
    "GridLocations",
    "BuildLine",
    "BuildPart",
    "BuildSheet",
    "SheetMetalParameters",
    "FaceMap",
    "UnfoldedFace",
    "UnfoldOutput",
    "BuildSketch",
    # 1D Curve Objects
    "BaseCurveObject",
    "BaseEdgeObject",
    "BaseLineObject",
    "Airfoil",
    "Bezier",
    "BlendCurve",
    "BSpline",
    "CenterArc",
    "ConstrainedArcs",
    "ConstrainedLines",
    "DoubleTangentArc",
    "EllipticalCenterArc",
    "EllipticalStartArc",
    "ParabolicCenterArc",
    "HyperbolicCenterArc",
    "FilletPolyline",
    "Helix",
    "IntersectingLine",
    "Line",
    "PolarLine",
    "Polyline",
    "RadiusArc",
    "SagittaArc",
    "Spline",
    "TangentArc",
    "JernArc",
    "ThreePointArc",
    # 2D Sketch Objects
    "ArrowHead",
    "Arrow",
    "BaseSketchObject",
    "Circle",
    "Draft",
    "Drafting",
    "DimensionLine",
    "Ellipse",
    "ExtensionLine",
    "Polygon",
    "Rectangle",
    "RectangleRounded",
    "RegularPolygon",
    "SlotArc",
    "SlotCenterPoint",
    "SlotCurve",
    "SlotCenterToCenter",
    "SlotOverall",
    "Superellipse",
    "Text",
    "TechnicalDrawing",
    "Trapezoid",
    "Triangle",
    # 3D Part Objects
    "BasePartObject",
    "Box",
    "Cone",
    "ConvexPolyhedron",
    "CounterBoreHole",
    "CounterSinkHole",
    "Cylinder",
    "Hole",
    "Sphere",
    "Torus",
    "Wedge",
    # Direct API Classes
    "BoundBox",
    "OrientedBoundBox",
    "Rotation",
    "Rot",
    "Pos",
    "RotationLike",
    "ShapeList",
    "topo_distance_to",
    "Axis",
    "Color",
    "Curve",
    "Vector",
    "VectorLike",
    "Vertex",
    "DrawingViewOutput",
    "Edge",
    "Wire",
    "Face",
    "UVFrame",
    "Matrix",
    "Solid",
    "Shell",
    "Part",
    "Plane",
    "Compound",
    "Location",
    "GeomEncoder",
    "Joint",
    "JointDict",
    "RigidJoint",
    "RevoluteJoint",
    "Sketch",
    "LinearJoint",
    "CylindricalJoint",
    "BallJoint",
    "DraftAngleError",
    "FontManager",
    # Exporter classes
    "Export2D",
    "ExportDXF",
    "ExportSVG",
    "LineType",
    "DotLength",
    "Mesher",
    # Importer functions
    "detect_primitives",
    "import_brep",
    "import_dxf",
    "import_step",
    "jog",
    "import_stl",
    "import_svg",
    "import_svg_as_buildline_code",
    # Other functions
    "delta",
    "edges_to_wires",
    "new_edges",
    "pack",
    "polar",
    "available_fonts",
    # Context aware selectors
    "solids",
    "faces",
    "wires",
    "edges",
    "vertices",
    "solid",
    "face",
    "wire",
    "edge",
    "vertex",
    # Operations
    "add",
    "insert",
    "bend",
    "bend_relief",
    "bounding_box",
    "chamfer",
    "corner_relief",
    "draft",
    "extrude",
    "fillet",
    "flange",
    "full_round",
    "hem",
    "loft",
    "make_brake_formed",
    "make_face",
    "make_hull",
    "mirror",
    "miter",
    "offset",
    "project",
    # "project_points",
    "project_to_plane",
    "project_to_shape",
    "project_workplane",
    "revolve",
    "scale",
    "section",
    "split",
    "sweep",
    "sheet_shells",
    "thicken",
    "unfold",
    "trace",
    # Topology Exploration
    "topo_explore_connected_edges",
    "topo_explore_common_vertex",
    # 3D Exporters
    "export_step",
    "export_gltf",
    "export_stl",
    "export_brep",
    "export_obj",
    "export_to_pcbway",
    # faber backend extensions
    "export_native",
    "import_native",
    "native_format",
    "use_backend",
]
