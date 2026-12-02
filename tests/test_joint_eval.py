from facial_recog.evaluation.joint import pareto_frontier_flags


def test_pareto_frontier_minimizes_identity_accuracy_and_maximizes_ecr() -> None:
    rows = [
        {"identity_top1": 0.8, "ecr": 0.9},
        {"identity_top1": 0.5, "ecr": 0.8},
        {"identity_top1": 0.6, "ecr": 0.7},
        {"identity_top1": 0.3, "ecr": 0.6},
    ]
    assert pareto_frontier_flags(rows) == [True, True, False, True]
