"""
tests/hierarchy/test_orbital_elements.py

Regression test for exotides.orbital.cartesian_to_keplerian's handling of the
degenerate coplanar case (i = 0), where the ascending node is undefined.

Before this fix, cartesian_to_keplerian silently returned aop = 0.0 whenever
n == 0 (i = 0 or pi), even for e > 0 -- discarding the orbit's actual in-plane
periapsis orientation instead of folding it into aop under the lan = 0
convention. This broke any attempt to recover the argument of periapsis (or
its time evolution, e.g. to study apsidal precession) for a coplanar system,
even though building a system *from* a given (i=0, lan=0, aop=theta) via
keplerian_to_cartesian has always used aop correctly (it reduces to a single
2D rotation by aop when i=lan=0, so there is no construction-side ambiguity --
only the inverse, Cartesian-to-elements direction is degenerate).

This test builds Cartesian states at several planar, eccentric (aop, ta)
combinations directly via keplerian_to_cartesian, converts them back with
cartesian_to_keplerian, and asserts the recovered elements match the
originals -- exercising both the i=0/h_z>0 (prograde) and i=pi/h_z<0
(retrograde) branches of the fix.
"""

import numpy as np

from exotides.orbital import cartesian_to_keplerian, keplerian_to_cartesian


def _round_trip(a, e, i, lan, aop, ta, mu):
    pos, vel = keplerian_to_cartesian(a, e, i, lan, aop, ta, mu)
    if i == np.pi:
        # sin(np.pi) is not exactly 0, which would leave a node and miss the
        # degenerate branch: turn the i = 0 orbit about x instead.
        pos, vel = (np.array(x) * [1.0, -1.0, 1.0] for x in keplerian_to_cartesian(a, e, 0.0, lan, aop, ta, mu))
        assert np.cross(pos, vel)[2] < 0.0 and not np.any(np.cross(pos, vel)[:2])
    return cartesian_to_keplerian(pos, vel, mu)


def _angle_error(a, b):
    return abs(np.remainder(a - b + np.pi, 2 * np.pi) - np.pi)


def test_coplanar_aop_recovered():
    mu, a, e = 1.0, 1.3, 0.4
    for i in (0.0, np.pi):          # prograde and retrograde
        for aop in (0.0, 0.7, 2.1, -1.5, 3.0):
            for ta in (0.0, 1.0, -2.2):
                elements = _round_trip(a, e, i=i, lan=0.0, aop=aop, ta=ta, mu=mu)
                case = f"i={i}, aop={aop}, ta={ta}"
                assert abs(elements["a"] - a) < 1e-10 and abs(elements["e"] - e) < 1e-10, case
                assert abs(elements["i"] - i) < 1e-10, case
                # lan is conventionally 0 in the degenerate case; aop must absorb
                # the full periapsis angle, not silently collapse to 0.
                assert abs(elements["lan"]) < 1e-10, case
                assert _angle_error(elements["aop"], aop) < 1e-9 and _angle_error(elements["ta"], ta) < 1e-9, case
    # e = 0 is the other, genuinely unrecoverable degeneracy (there is no
    # periapsis direction): aop stays the documented default 0.0.
    assert _round_trip(a=1.0, e=0.0, i=0.0, lan=0.0, aop=0.0, ta=0.9, mu=mu)["aop"] == 0.0
