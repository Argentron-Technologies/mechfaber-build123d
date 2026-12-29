"""
build123d pickle support

name: persistence.py
by:   Jojain & bernhard-42
date: September 8th, 2023

desc:
    This python module enables build123d objects to be pickled.

license:

    Copyright 2023 Jojain & bernhard-42

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

"""

# faber backend: serialize_shape writes a node as data only - a tagged container holding a JSON description of
# the node tree (points, exact curve pieces, placements, face indices) and each kernel body once, as the active
# kernel's tagged native bytes (deterministic: the same node gives the same bytes). deserialize_shape parses
# that container; it never unpickles, so bytes from an untrusted source cannot run code. (pickle.loads of a
# whole pickled object stays what the standard library says it is: for trusted data only.) Locations keep
# upstream's byte format (translation then rotation quaternion, float32).

import copyreg
import json
import struct
from typing import Any

from mechfaber_cad_kernel.errors import KernelError

from build123d._gp import TopLoc_Location, gp_Quaternion, gp_Trsf, gp_Vec
from build123d._knodes import (
    CompoundNode,
    EdgeNode,
    FaceNode,
    Node,
    ShellNode,
    SolidNode,
    VertexNode,
    WireNode,
)

_MAGIC = b"B3DSHAPE"
_VERSION = 1


def _num(x: Any) -> Any:
    """JSON default: numpy scalars and other number types as plain floats"""
    try:
        return float(x)
    except (TypeError, ValueError):
        raise TypeError(f"serialize_shape: {type(x).__name__} is not data") from None


class _Writer:
    def __init__(self) -> None:
        self.bodies: list[Any] = []
        self.index: dict[int, int] = {}

    def body(self, body: Any) -> int:
        i = self.index.get(id(body))
        if i is None:
            i = self.index[id(body)] = len(self.bodies)
            self.bodies.append(body)
        return i

    def node(self, n: Node) -> dict:
        k = n.kind
        if k == "vertex":
            d: dict[str, Any] = {"k": k, "p": list(n.p)}
        elif k == "edge":
            d = {"k": k, "pieces": [[kind, list(data)] for kind, data in n.pieces], "fwd": bool(n.fwd)}
            if n.src is not None:
                d["src"] = [self.body(n.src[0]), int(n.src[1])]
        elif k == "wire":
            d = {"k": k, "edges": [self.node(e) for e in n.edges]}
        elif k == "face":
            d = {"k": k, "body": self.body(n.body), "index": int(n.index)}
        elif k in ("shell", "solid"):
            d = {"k": k, "body": self.body(n.body)}
        elif k == "compound":
            d = {"k": k, "children": [self.node(c) for c in n.children]}
        else:
            raise TypeError(f"serialize_shape: a {type(n).__name__} is not a shape node")
        loc = getattr(n, "loc", None)
        if loc is not None:
            d["loc"] = [list(r) for r in loc.m]
        return d


def _body_record(body: Any) -> tuple[dict, bytes]:
    from build123d.topology import _kbody

    rec = {
        "sheet": isinstance(body, _kbody.Sheet),
        "names": body._names, "name": body._pname, "material": body._material, "color": body._color,
        "anchors": body._anchors, "joints": body._joints, "meta": body._meta, "rho": body._rho,
    }
    return rec, bytes(body._shape.native_encode())


def serialize_shape(shape: Node) -> bytes:
    """
    Serialize a shape's node (``shape.wrapped``) as data: a tagged container of the node tree and its
    kernel bodies in the active kernel's native format. Read it back with ``deserialize_shape``.
    """
    w = _Writer()
    root = w.node(shape)
    records, blobs = [], []
    for b in w.bodies:
        rec, data = _body_record(b)
        records.append(rec)
        blobs.append(data)
    head = json.dumps({"root": root, "bodies": records}, sort_keys=True, separators=(",", ":"),
                      default=_num).encode("utf-8")
    out = bytearray(_MAGIC)
    out += struct.pack("<BI", _VERSION, len(head))
    out += head
    for data in blobs:
        out += struct.pack("<Q", len(data))
        out += data
    return bytes(out)


def deserialize_shape(buffer: bytes) -> Node:
    """
    This does the opposite as serialize, it constructs a node from bytes. Only data is read (no pickle):
    bytes that are not a serialized shape raise ValueError.
    """
    from build123d.topology import _kbody

    buf = bytes(buffer)
    n0 = len(_MAGIC)
    if buf[:n0] != _MAGIC or len(buf) < n0 + 5:
        raise ValueError("deserialize_shape: not a serialized build123d shape")
    version, hlen = struct.unpack_from("<BI", buf, n0)
    if version != _VERSION:
        raise ValueError(f"deserialize_shape: unknown format version {version}")
    pos = n0 + 5
    if pos + hlen > len(buf):
        raise ValueError("deserialize_shape: truncated data")
    try:
        head = json.loads(buf[pos:pos + hlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"deserialize_shape: corrupt header ({e})") from None
    pos += hlen
    k = _kbody.kernel()
    bodies = []
    for rec in head.get("bodies", []):
        if pos + 8 > len(buf):
            raise ValueError("deserialize_shape: truncated data")
        (n,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        if pos + n > len(buf):
            raise ValueError("deserialize_shape: truncated data")
        try:
            sh = k.native_decode(buf[pos:pos + n])
        except KernelError as e:  # a foreign or corrupt body
            raise ValueError(f"deserialize_shape: {e}") from None
        pos += n
        cls = _kbody.Sheet if rec.get("sheet") else _kbody.Part
        bodies.append(cls(sh, rec.get("names"), rec.get("name"), rec.get("material"), rec.get("color"),
                          rec.get("anchors"), rec.get("joints"), rec.get("meta"), rec.get("rho")))

    def body(i: Any) -> Any:
        if not isinstance(i, int) or not 0 <= i < len(bodies):
            raise ValueError("deserialize_shape: a node names a body that is not in the data")
        return bodies[i]

    def node(d: Any) -> Node:
        if not isinstance(d, dict):
            raise ValueError("deserialize_shape: corrupt node")
        kind = d.get("k")
        if kind == "vertex":
            out: Node = VertexNode(d["p"])
        elif kind == "edge":
            src = d.get("src")
            out = EdgeNode([(str(p[0]), [float(v) for v in p[1]]) for p in d["pieces"]],
                           (body(src[0]), int(src[1])) if src is not None else None, bool(d.get("fwd", True)))
        elif kind == "wire":
            out = WireNode([node(e) for e in d["edges"]])
        elif kind == "face":
            out = FaceNode(body(d["body"]), int(d["index"]))
        elif kind == "shell":
            out = ShellNode(body(d["body"]))
        elif kind == "solid":
            out = SolidNode(body(d["body"]))
        elif kind == "compound":
            out = CompoundNode([node(c) for c in d["children"]])
        else:
            raise ValueError(f"deserialize_shape: unknown node kind {kind!r}")
        if "loc" in d:
            out.loc = gp_Trsf._of(d["loc"])
        return out

    try:
        return node(head.get("root"))
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"deserialize_shape: corrupt node ({e})") from None


def serialize_location(location: TopLoc_Location) -> bytearray:
    """
    Serialize a OCP location, this method can be used to provide
    a custom serialization algo for pickle
    """
    transform = location.Transformation()
    translation = transform.TranslationPart()
    rotation = transform.GetRotation()
    # convert floats in bytes
    translation_bytes = bytearray()
    for i in range(1, 4):
        translation_bytes.extend(struct.pack("f", translation.Coord(i)))
    rotation_bytes = bytearray()
    rotation_bytes.extend(struct.pack("f", rotation.X()))
    rotation_bytes.extend(struct.pack("f", rotation.Y()))
    rotation_bytes.extend(struct.pack("f", rotation.Z()))
    rotation_bytes.extend(struct.pack("f", rotation.W()))

    buffer = bytearray()
    buffer.extend(translation_bytes)
    buffer.extend(rotation_bytes)
    return buffer


def deserialize_location(buffer: bytes) -> TopLoc_Location:
    """
    This does the opposite as serialize, it construct a TopLoc_Location from bytes.
    """
    # Makes 4 bytes chunks (floats are 4 bytes long)
    chunks = iter(struct.iter_unpack("f", buffer))
    translation = gp_Vec(
        next(chunks)[0],
        next(chunks)[0],
        next(chunks)[0],
    )

    # Read the rotation bytes
    rotation = gp_Quaternion(
        next(chunks)[0],
        next(chunks)[0],
        next(chunks)[0],
        next(chunks)[0],
    )

    # Create the TopLoc_Location object
    transform = gp_Trsf()
    transform.SetTransformation(rotation, translation)

    return TopLoc_Location(transform)


def reduce_location(location: TopLoc_Location) -> tuple:
    """Special function used by pickle to serialize or deserialize Location values"""
    return (deserialize_location, (serialize_location(location),))


def modify_copyreg():
    """
    Modify the copyreg so that pickle knows how to pickle a location; nodes pickle themselves
    """
    copyreg.pickle(TopLoc_Location, reduce_location)
