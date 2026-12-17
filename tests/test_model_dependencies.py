"""Original graph and boundary cases from hand-constructed equation systems."""

import pytest

from tsema import (
    Branch,
    Calendar,
    Constant,
    Equation,
    ModelSpec,
    Offset,
    Parameter,
    PathConstraint,
    PeriodIndex,
    Reference,
    ResourceLimitError,
    Variable,
    analyze_model,
    parse_expression,
)

pytestmark = pytest.mark.requirement("PM-015", "PM-017")


def test_chain_and_cycle_have_deterministic_dependency_first_blocks():
    variables = tuple(Variable(n, "endo") for n in ("a", "b", "c", "d")) + (
        Variable("x", "exo"),
    )
    equations = (
        Equation("c", Reference("b")),
        Equation("b", parse_expression("a+0.2*c")),
        Equation("a", Reference("x")),
        Equation("d", Reference("c")),
    )
    model = ModelSpec(variables, equations)
    analysis = analyze_model(model)
    assert [b.variables for b in analysis.blocks] == [("a",), ("b", "c"), ("d",)]
    assert [b.cyclic for b in analysis.blocks] == [False, True, False]
    assert analysis.contemporaneous["b"] == frozenset({"a", "c"})
    reordered = ModelSpec(tuple(reversed(variables)), tuple(reversed(equations)))
    assert analyze_model(reordered).blocks == analysis.blocks
    with pytest.raises(TypeError):
        analysis.contemporaneous["a"] = frozenset()


def test_all_conditions_branches_and_constraints_contribute_offsets():
    variables = (
        Variable("a", "endo"),
        Variable("x", "exo"),
        Variable("switch", "exo"),
    )
    equation = Equation(
        "a",
        branches=(
            Branch(
                parse_expression("lag(switch,1)>0"), parse_expression("lead(x,2)+a")
            ),
            Branch(Constant(False), parse_expression("lag(a,3)")),
        ),
        fallback="observed",
    )
    model = ModelSpec(
        variables,
        (equation,),
        parameters=(Parameter("scale", 3),),
        path_constraints=(PathConstraint("future_limit", Offset(Reference("x"), 4)),),
    )
    analysis = analyze_model(model)
    assert analysis.temporal["a"]["a"] == frozenset({0, -3})
    assert analysis.temporal["a"]["x"] == frozenset({2})
    assert analysis.blocks[0].cyclic
    assert analysis.max_lag == 3 and analysis.max_lead == 4
    assert "scale" not in analysis.required_offsets
    horizon = PeriodIndex(Calendar.fixed(4), (2017, 1), 2)
    boundaries = analysis.required_boundaries(horizon)
    assert [p.label for p in boundaries["a"]] == [(2016, 2), (2016, 3)]
    assert [p.label for p in boundaries["switch"]] == [(2016, 4)]
    assert [p.label for p in boundaries["x"]] == [
        (2017, 3),
        (2017, 4),
        (2018, 1),
        (2018, 2),
    ]
    assert (
        analysis.required_boundaries(PeriodIndex(horizon.calendar, (2017, 1), 0)) == {}
    )
    with pytest.raises(ResourceLimitError):
        analysis.required_boundaries(horizon, max_pairs=1)


def test_long_graph_uses_no_recursive_scc_traversal():
    count = 1400
    variables = tuple(Variable(f"v{i}", "endo") for i in range(count))
    equations = tuple(
        Equation(f"v{i}", Constant(1) if i == 0 else Reference(f"v{i - 1}"))
        for i in range(count)
    )
    analysis = analyze_model(ModelSpec(variables, equations))
    assert len(analysis.blocks) == count
    assert analysis.blocks[0].variables == ("v0",)
    assert analysis.blocks[-1].variables == (f"v{count - 1}",)
    assert not any(b.cyclic for b in analysis.blocks)
