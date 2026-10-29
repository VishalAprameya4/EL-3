"""Shared summary calculation for evaluator and the replay demo."""


def score_routes(router, target_share, route_strong, weak, strong, n_test, seed="NA"):
    """Summarize a fixed route vector using the evaluator's call-count metric."""
    routed = tuple(bool(value) for value in route_strong)
    weak_values = tuple(int(value) for value in weak)
    strong_values = tuple(int(value) for value in strong)
    if not (len(routed) == len(weak_values) == len(strong_values) == int(n_test)):
        raise ValueError("Route and correctness vectors must all match n_test")
    correct = tuple(s if route else w for route, w, s in zip(routed, weak_values, strong_values))
    return {
        "router": router,
        "target_share": float(target_share),
        "seed": seed,
        "realized_strong_share": sum(routed) / int(n_test),
        "accuracy": sum(correct) / int(n_test),
        "n_test": int(n_test),
    }
