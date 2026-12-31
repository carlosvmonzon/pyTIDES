"""
exotides.integrators.close_approach: orbits that come very close.

``CloseApproachIntegrator`` (integrator.py) is the entry point: Taylor
integration of a hierarchy in Jacobi coordinates that regularises a binary
of the hierarchy while it is very eccentric, with KS (Newtonian gravity) or
a Sundman time transformation (1PN, oblate bodies, user forces).
``KSSwitchingIntegrator`` (switching.py) is for chaotic Newtonian systems
without a given hierarchy: it regularises any pair with KS, chosen
automatically at every step. The building blocks can also be used on their
own:

- sundman.py: ``TimeTransformedSystem``, any ODE system in the fictitious
  time of dt = g(y) ds (one pair, or 1/U for every pair of an N-body
  system), with output at physical times;
- ks.py: ``KSRegularizedSystem``, Kustaanheimo-Stiefel regularisation of
  one fixed pair of an N-body system (through collisions).
"""

from .integrator import CloseApproachIntegrator
from .ks import KSRegularizedSystem
from .sundman import TimeTransformedSystem
from .switching import KSSwitchingIntegrator

__all__ = ["CloseApproachIntegrator", "KSRegularizedSystem", "KSSwitchingIntegrator", "TimeTransformedSystem"]
