"""Gilbreath's Conjecture 4-track research and verification harness.

Tracks:
  1. ``gilbreath_harness.adversarial`` -- Z3/SAT adversarial oracle & Lyapunov certifier.
  2. ``gilbreath_harness.continuous`` -- Outward-rounded interval & Cramér random models.
  3. ``gilbreath_harness.lean`` / ``rust_verifier`` -- Formal Lean 4 barrier & streaming verifier.
  4. ``gilbreath_harness.hl1_bridge`` -- Prime obstruction scanner & HL1 k-tuple bridge.
"""

__all__ = ["hl1_bridge"]
__version__ = "0.1.0"
