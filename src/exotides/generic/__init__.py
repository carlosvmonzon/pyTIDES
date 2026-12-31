"""
exotides.generic: Taylor series of any ODE system written as Python code.

``make_mincseries`` (mincseries.py) traces a right-hand side once and returns
the series generator that ``TidesSolver`` needs:

- tracing.py: records the elementary operations of the right-hand side, and
  has the ``sin``, ``cos``, ``exp``... to write it with;
- mincseries.py: replays them at every Taylor order;
- _fast_tape.py: the same in compiled code, when Numba is installed.
"""

from .mincseries import make_mincseries, mincseries_from_tape, trace

__all__ = ["make_mincseries", "mincseries_from_tape", "trace"]
