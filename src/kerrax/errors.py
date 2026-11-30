"""Exceptions and warnings of kerrax."""


class PropagationError(RuntimeError):
    """A propagation could not be completed.

    Raised when the adaptive step budget is exhausted, the step size reaches its
    floor, the error estimate is not finite, or a traced propagation length
    decreases. The message names the cause and the remedy.
    """


class RamanWindowWarning(UserWarning):
    """The time window is too short for the Raman response to be resolved."""


class SteadyStateError(RuntimeError):
    """A steady-state solve did not converge.

    Raised when the Newton iteration exhausts its budget, produces a non-finite
    iterate, or its line search stalls. The message names the cause and the
    remedy.
    """
