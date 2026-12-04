"""Standalone Pure-RGB Thin Client SDK for AVCS."""
from .client import RemoteVLAClient, encode_rgb_jpeg_base64
from .contracts import (
    ActionKind,
    CapabilityDeniedError,
    ClientAuthorizationDecision,
    ClientCapabilityPolicy,
    RemoteVLAPrediction,
    SDKError,
    ServerConnectionError,
    canonicalize_action,
    frame_is_degenerate,
)

__version__ = "0.3.0"

__all__ = [
    "ActionKind",
    "CapabilityDeniedError",
    "ClientAuthorizationDecision",
    "ClientCapabilityPolicy",
    "RemoteVLAClient",
    "RemoteVLAPrediction",
    "SDKError",
    "ServerConnectionError",
    "__version__",
    "canonicalize_action",
    "encode_rgb_jpeg_base64",
    "frame_is_degenerate",
]
