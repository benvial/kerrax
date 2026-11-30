"""Exact physical constants (SI 2019), as literals: no runtime dependency on scipy."""

import math

# Speed of light in vacuum, m/s (exact, SI definition).
C = 299792458.0

# Reduced Planck constant, J s: $h/2\pi$ with the exact SI 2019 value of $h$.
HBAR = 6.62607015e-34 / (2 * math.pi)
