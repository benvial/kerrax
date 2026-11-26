"""Exceptions and warnings of kerrax."""


class PropagationError(RuntimeError):
    """A propagation could not be completed.

    Raised when the adaptive step budget is exhausted, the step size reaches its
    floor, the error estimate is not finite, or a traced propagation length
    decreases. The message names the cause and the remedy.
    """


class RamanWindowWarning(UserWarning):
    """The time window is too short for the Raman response to be resolved."""
