"""IR v2 tests: structural canonicalization that keeps float ordering, shape inference, validation and JSON round trip."""
import numpy as np
import pytest

from rek.v2 import ir as IR


def g_xr():
    g = IR.Graph()
    return g, g.input("x"), g.input("r")


def test_commutative_operands_sorted_and_hash_consed():
    g, x, r = g_xr()
    a = g.binary("add", x, r)
    b = g.binary("add", r, x)
    assert a == b
    assert IR.to_text(g, a) == "add(r,x)"
    assert g.binary("mul", x, r) == g.binary("mul", r, x)


def test_noncommutative_and_associativity_not_rewritten():
    g, x, r = g_xr()
    assert g.binary("sub", x, r) != g.binary("sub", r, x)
    w = g.input("w")
    left = g.binary("add", g.binary("add", x, r), w)
    right = g.binary("add", x, g.binary("add", r, w))
    assert left != right
    assert IR.to_text(g, left) != IR.to_text(g, right)


def test_exact_identities_only():
    g, x, _ = g_xr()
    one = g.const(1.0)
    assert g.binary("mul", x, one) == x
    assert g.binary("div", x, one) == x
    assert g.unary("neg", g.unary("neg", x)) == x
    assert g.binary("add", x, g.const(0.0)) != x
    sq = g.unary("sqrt", g.unary("square", x))
    assert sq != g.unary("abs", x)


def test_constant_folding_in_float64():
    g = IR.Graph()
    c = g.binary("div", g.const(1.0), g.unary("sqrt", g.const(2.0)))
    assert g.nodes[c].op == "const"
    assert g.nodes[c].value == 1.0 / np.sqrt(np.float64(2.0))


def test_shape_inference_kinds():
    g, x, r = g_xr()
    w = g.input("w")
    m = g.reduce("mean", x)
    assert g.nodes[m].kind == "col"
    assert g.nodes[g.binary("add", w, m)].kind == "mat"
    assert g.nodes[g.reduce("sum", w)].kind == "scalar"
    assert g.nodes[g.binary("mul", w, g.const(2.0))].kind == "vec"
    with pytest.raises(IR.IRError):
        g.reduce("max", g.const(3.0))
    shapes = IR.infer_shapes(g, {"out": g.binary("add", w, m)}, 3, 5)
    assert shapes[m] == (3, 1) and shapes[w] == (5,) and shapes[x] == (3, 5)


def test_validate_rejects_bad_graphs():
    g, x, r = g_xr()
    with pytest.raises(IR.IRError):
        IR.validate(g, {"out": g.reduce("mean", x)}, ("x",))
    with pytest.raises(IR.IRError):
        IR.validate(g, {"out": g.binary("add", x, r)}, ("x",))
    with pytest.raises(IR.IRError):
        IR.validate(g, {"y": x}, ("x",))
    t = x
    for _ in range(13):
        t = g.unary("tanh", t)
    with pytest.raises(IR.IRError):
        IR.validate(g, {"out": t}, ("x",))


def test_json_round_trip_and_strictness():
    g, x, r = g_xr()
    h = g.binary("add", x, r)
    out = g.binary("mul", h, g.unary("rsqrt", g.binary("add", g.reduce("mean", g.unary("square", h)), g.const(1e-5))))
    doc = IR.to_json(g, {"out": out, "residual": h}, ("x", "r"))
    g2, roots2, inputs2 = IR.from_json(doc)
    assert IR.to_json(g2, roots2, inputs2) == doc
    assert IR.expression_text(g2, roots2) == "out=mul(add(r,x),rsqrt(add(1e-05,mean(square(add(r,x)))))); residual=add(r,x)"
    bad = dict(doc, extra=1)
    with pytest.raises(IR.IRError):
        IR.from_json(bad)
    nodes = [dict(n) for n in doc["nodes"]]
    for n in nodes:
        if n["op"] == "const":
            n["value"] = True
    with pytest.raises(IR.IRError):
        IR.from_json(dict(doc, nodes=nodes))


def test_evaluate_matches_manual_float64():
    g, x, r = g_xr()
    out = g.binary("div", g.unary("exp", x), g.reduce("sum", g.unary("exp", x)))
    xv = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    y = IR.evaluate(g, {"out": out}, {"x": xv})["out"]
    e = np.exp(xv)
    assert np.allclose(y, e / e.sum(axis=1, keepdims=True), rtol=0, atol=1e-15)
