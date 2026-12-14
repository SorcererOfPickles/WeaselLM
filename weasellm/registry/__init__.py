"""Node primitive registry."""

from weasellm.registry.capabilities import (
    ANY_OTHER,
    CAPABILITIES,
    Capability,
    CapabilityStatus,
)
from weasellm.registry.nodes import (
    NODE_REGISTRY,
    CoverageEntry,
    NodeSpec,
    StatValue,
    coverage_report,
    resolve_node_ports,
)

__all__ = [
    "ANY_OTHER",
    "CAPABILITIES",
    "NODE_REGISTRY",
    "Capability",
    "CapabilityStatus",
    "CoverageEntry",
    "NodeSpec",
    "StatValue",
    "coverage_report",
    "resolve_node_ports",
]
