"""
exotides.integrators: alternatives to TidesSolver, all of them Taylor
integrations.

- close_approach: binaries that become very eccentric (Jacobi coordinates,
  KS regularisation, Sundman time transformations), through one entry
  point, ``CloseApproachIntegrator``;
- doubledouble: the compiled double-double arithmetic (~32 digits) behind
  ``TidesSolver(precision="dd")``, and ``solve_dd``.
"""
