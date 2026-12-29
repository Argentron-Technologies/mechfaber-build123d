"""mechfaber_cad_kernel._native: the ICadKernel Python module (numpy columns, ops, errors).
"""
from __future__ import annotations

import math
import pickle
import threading

import numpy as np
import pytest

from mechfaber_cad_kernel import _native as N
from mechfaber_cad_kernel.errors import KernelError

K = N.select("solidcore")


def T(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def test_select_and_available():
    assert "solidcore" in N.available()
    assert K.id == "solidcore" and K.version.startswith("mfcad-solidcore")
    assert "fillet" in K.capabilities
    with pytest.raises(KernelError) as e:
        N.select("nokernel")
    assert e.value.code == "InvalidInput"


def test_columns_are_numpy():
    b = K.box((10, 20, 30))
    f = b.face_columns()
    assert f["count"] == 6
    assert isinstance(f["area"], np.ndarray) and f["area"].dtype == np.float64
    assert f["centroid"].shape == (6, 3) and f["uv_bounds"].shape == (6, 4)
    assert f["surface_kind"].dtype == np.uint8 and (f["surface_kind"] == 1).all()
    assert math.isclose(f["area"].sum(), 2200.0, rel_tol=1e-12)
    assert np.allclose(f["normal"].sum(axis=0), 0.0)
    e = b.edge_columns()
    assert e["count"] == 12 and e["start"].shape == (12, 3)
    assert math.isclose(e["length"].sum(), 240.0, rel_tol=1e-12)
    assert b.vertex_columns().shape == (8, 3)
    a = b.adjacency()
    fe = a["face_edges"]
    assert fe["offsets"].dtype == np.uint32 and len(fe["offsets"]) == 7 and len(fe["items"]) == 24
    assert fe["orient"].dtype == np.int8 and fe["orient"].sum() == 0
    assert b.counts() == {"solids": 1, "shells": 1, "faces": 6, "wires": 6, "edges": 12, "vertices": 8}


def test_ops_and_placement():
    b = K.box((10, 10, 10))
    c = K.cylinder(2.0, 20.0, T(5, 5, -5))
    cut = b.cut(c)
    assert math.isclose(cut.volume, 1000 - 40 * math.pi, rel_tol=1e-9)
    e = b.edge_columns()
    vertical = int(np.argmax(np.abs(e["end"][:, 2] - e["start"][:, 2])))
    r = K.fillet(b, [vertical], 2.0)
    assert math.isclose(r.shape.volume, 1000 - 40 * (1 - math.pi / 4), rel_tol=1e-9)
    lin = r.lineage
    assert lin["tracked"] and sum(1 for k, _ in lin["fresh"] if k == "face") == 1
    m = b.moved(T(100))
    assert m.is_partner(b) and not m.is_same(b) and m != b and m.moved(T(-100)) == b
    assert math.isclose(m.face_columns()["centroid"][:, 0].mean(), 105.0)
    assert m.bbox()[0][0] == pytest.approx(100.0)
    cls = b.classify([[5, 5, 5], [50, 5, 5], [0, 5, 5]])
    assert cls.tolist() == [1, 0, 2]
    p = [[0, 0, 0], [10, 0, 0], [10, 5, 0], [0, 5, 0]]
    rect = [K.line(p[i], p[(i + 1) % 4]) for i in range(4)]
    assert math.isclose(K.extrude([rect], (0, 0, 3)).shape.volume, 150.0, rel_tol=1e-9)


def test_eval_and_mesh():
    c = K.cylinder(5.0, 10.0)
    e = c.edge_columns()
    i = int(np.flatnonzero((e["curve_kind"] == 2) & (e["is_seam"] == 0))[0])
    t0, t1 = e["param_range"][i]
    pts, d1 = c.sub("edge", i).curve().eval(np.linspace(t0, t1, 17))
    assert pts.shape == (17, 3) and np.allclose(np.hypot(pts[:, 0], pts[:, 1]), 5.0)
    f = c.face_columns()
    j = int(np.flatnonzero(f["surface_kind"] == 2)[0])
    u0, u1, v0, v1 = f["uv_bounds"][j]
    q, n = c.sub("face", j).surface().eval([[0.5 * (u0 + u1), 0.5 * (v0 + v1)]])
    assert np.allclose(n[0], f["normal"][j])
    m = c.tessellate(0.01)
    assert m["triangles"].shape[1] == 3 and m["triangles"].dtype == np.uint32
    assert len(m["tri_face"]) == len(m["triangles"]) and m["tri_face"].max() < 3


def test_analysis_mesh():
    s = K.box((20, 20, 10)).cut(K.cylinder(5.0, 12.0, T(10, 10, -1)))
    m = s.mesh_analysis(0.02)
    p, t = m["positions"], m["triangles"]
    assert m["shortfalls"] == [] and len(m["tri_face"]) == len(t)
    # faces share their edges' vertices: each directed edge once, and its reverse
    d = {(int(a), int(b)) for a, b in np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])}
    assert len(d) == 3 * len(t) and all((b, a) in d for a, b in d)
    q = p[t]
    angles = []
    for i in range(3):
        a, b = q[:, (i + 1) % 3] - q[:, i], q[:, (i + 2) % 3] - q[:, i]
        angles.append(np.degrees(np.arccos(np.einsum("ij,ij->i", a, b) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))))
    assert np.min(angles) >= 24.999
    assert np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2])).sum() / 6 == pytest.approx(s.volume, rel=5e-3)
    assert len(s.mesh_analysis(0.02, size=1.0)["triangles"]) > len(t)
    for bad in ({"chord": 0.0}, {"chord": 0.02, "min_angle": 40.0}, {"chord": 0.02, "size": -1.0}):
        with pytest.raises(Exception, match="mesh"):
            s.mesh_analysis(**bad)


def test_native_bytes_and_pickle():
    b = K.box((10, 10, 10))
    data = b.native_encode()
    assert data.startswith(b"CADKNB1\n") and data == b.native_encode()
    back = K.native_decode(data)
    assert math.isclose(back.volume, 1000.0)
    again = pickle.loads(pickle.dumps(b.moved(T(1))))
    assert math.isclose(again.bbox()[0][0], 1.0)
    # the tagged format is the SPI's NativeBytes
    from mechfaber_cad_kernel.types import NativeBytes
    nb = NativeBytes.from_bytes(data)
    assert nb.kernel_id == "solidcore"
    with pytest.raises(KernelError) as e:
        K.native_decode(NativeBytes("occt", "7.8", nb.payload).to_bytes())
    assert e.value.code == "ImportFailed" and e.value.kernel_code == "ForeignKernel"


def test_errors_are_kernel_errors():
    b = K.box((10, 10, 10))
    with pytest.raises(KernelError) as e:
        b.fillet([999], 1.0)
    assert e.value.code == "InvalidInput" and e.value.kernel_id == "solidcore"
    far = K.box((1, 1, 1), T(100))
    with pytest.raises(KernelError) as e:
        b.common(far)
    assert e.value.code == "Empty"
    with pytest.raises(KernelError) as e:
        K.box((0, 1, 1))
    assert e.value.code == "InvalidInput"


def test_threads():
    b = K.box((10, 10, 10))
    out = []

    def work(i):
        t = K.cylinder(1.0, 30.0, T(2 + i, 5, -5))
        out.append(b.cut(t).volume)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(out) == 4 and all(math.isclose(v, 1000 - 10 * math.pi, rel_tol=1e-9) for v in out)


def test_edge_pieces_face_surfaces_and_indices():
    b = K.box([10, 20, 30], T(1, 2, 3))
    pieces = b.edge_pieces()
    ec = b.edge_columns()
    assert len(pieces) == ec["count"]
    for i, row in enumerate(pieces):
        assert len(row) == 1 and row[0][0] == "line"
        assert np.allclose(row[0][1][:3], ec["start"][i]) and np.allclose(row[0][1][3:], ec["end"][i])
    fs = b.face_surfaces()
    assert list(fs["kind"]) == [1] * 6 and fs["domain"].shape == (6, 4)
    cut = K.boolean("cut", b, [K.cylinder(2, 50, T(5, 10, -5))]).shape
    back = K.native_decode(cut.native_encode())
    # indices survive native bytes (the record's order)
    assert np.allclose(cut.face_columns()["centroid"], back.face_columns()["centroid"])
    assert np.allclose(cut.edge_columns()["mid"], back.edge_columns()["mid"])
    assert K.native_decode(cut.native_encode(), heal=True).volume == pytest.approx(cut.volume)


# ---------------------------------------------------------------- flat development (step 3a)

CYL = (2, [0, 0, 0, 1, 0, 0, 0, 1, 0, 5.0], True)


def test_flat_frame_maps_writes_and_develops():
    f = N.FlatFrame.at(K, CYL, (5, 0, 3), (0, 1, 0), 1e-4)
    assert f.kind == "affine" and f.matrix[0] == pytest.approx(0.2)
    uv = f.to_uv([(2.5 * math.pi, 2.0)])
    assert uv.shape == (1, 2) and np.allclose(uv, [[math.pi / 2, 5.0]])
    assert np.allclose(f.to_flat(uv), [[2.5 * math.pi, 2.0]])
    edges, source = f.write([[("line", [1, 0, 0, 1, 4, 0])], [("line", [0, 1, 0, 2.5 * math.pi, 1, 0])]])
    assert source == [0, 1] and edges[0][0][0] == "line" and edges[1][0][0] == "arc"
    flat = f.develop(edges, [0, 2])
    assert [e[0][0] for e in flat] == ["line", "line"]
    uv = N.FlatFrame.surface_uv(K, CYL, [(0, -5, 1)], near=(0.0, 0.0))
    assert np.allclose(uv, [[-math.pi / 2, 1.0]])
    bands = N.FlatFrame.offset_bands(K, [[("line", [0, 0, 0, 10, 0, 0])]], 1.0)
    assert len(bands) == 3 and K.planar_face(bands[2]).face_columns()["area"].sum() == pytest.approx(20.0)


def test_flat_frame_custom_map_and_refusals():
    f = N.FlatFrame.custom(K, CYL, lambda x, y: (0.2 * x, y), 1e-4)
    assert f.kind == "custom" and np.allclose(f.to_uv([(5, 1)]), [[1.0, 1.0]])
    with pytest.raises(KernelError) as e:
        f.to_flat([(1.0, 1.0)])
    assert e.value.code == "InvalidInput"
    bad = N.FlatFrame.custom(K, CYL, lambda x, y: 1 / 0, 1e-4)
    with pytest.raises(KernelError) as e:
        bad.to_uv([(1, 1)])
    assert e.value.code == "InvalidInput" and "ZeroDivisionError" in e.value.message
    with pytest.raises(KernelError) as e:
        N.FlatFrame.at(K, CYL, (5, 0, 0), (0, 1, 0), 0.0)
    assert e.value.code == "InvalidInput"


def test_a_handle_s_number_is_never_given_again():
    # id() hands a dead object's address on; a record kept by it would pass to an unrelated body
    seen = set()
    for _ in range(200):
        s = K.box((1, 1, 1)).moved(np.eye(4))
        assert s.serial not in seen
        seen.add(s.serial)
        del s
