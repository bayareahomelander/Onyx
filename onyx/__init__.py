"""
Onyx - High-Performance Inference Engine for Apple Silicon

A hybrid Python/Rust inference engine designed to solve the latency vs. reliability
trade-off in agentic AI by enabling local LLMs to generate structured outputs
(constrained by a regex or a JSON Schema) at speeds exceeding human reading capabilities.
"""

__version__ = "0.1.0"

__all__ = ["RUST_AVAILABLE", "__version__"]

# The grammar engine is the Rust extension. Without it, constrained generation
# is unavailable and its API is not exported.
try:
    from onyx._rust import GrammarConstraint, validate_json_output, validate_json_schema
except ImportError:
    RUST_AVAILABLE = False
else:
    RUST_AVAILABLE = True
    __all__ += ["GrammarConstraint", "validate_json_output", "validate_json_schema"]
