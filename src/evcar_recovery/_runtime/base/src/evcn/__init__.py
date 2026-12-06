"""Agent-based simulator for electric-vehicle charging-network resilience.

Couples a population of EV-owning agents (per-agent trip chains, hierarchical
fuzzy-logic charging decisions, finite-capacity station queues) to a steady-
state pandapower AC grid model on a tiled Sioux-Falls / RBTS-6 substrate. The
package backs the resilience and operational-response studies described in the
project README and CITATION.cff.
"""

__all__ = ["__version__"]
__version__ = "1.1.0.dev44+gridfix34publicationcandidate"
