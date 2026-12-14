"""Per-episode limits shared by ranked and free-form navigation."""


class DecisionGuard:
    """Count consecutive stationary decisions by physical goal, never by option letter."""

    def __init__(self, settings):
        self.budget = settings["max_decisions"]
        self.max_stationary = settings.get("max_stationary_repeats", 3)
        self.max_invalid = settings.get("max_consecutive_invalid", 3)
        for n in (self.budget, self.max_stationary, self.max_invalid):
            if type(n) is not int or n < 1:
                raise ValueError("navigation decision limits must be positive integers")
        self.key = None
        self.count = 0

    def observe(self, log, goal=None):
        """Return a failure reason without synthesizing a STOP or changing the reply."""
        result = log["result"]
        if result == "invalid_node_reply":
            key = ("invalid", None)
            limit, reason = self.max_invalid, "repeated_invalid_reply"
        elif result == "replan":
            key = ("replan", None)
            limit, reason = self.max_stationary, "repeated_replan"
        elif goal is not None and log.get("executed", {}).get("moved_m", 0.) == 0.:
            key = ("goal", goal)
            limit, reason = self.max_stationary, "repeated_stationary_goal"
        else:
            self.key, self.count = None, 0
            return None
        self.count = self.count + 1 if self.key == key else 1
        self.key = key
        log["consecutive_without_progress"] = self.count
        return reason if self.count >= limit else None
