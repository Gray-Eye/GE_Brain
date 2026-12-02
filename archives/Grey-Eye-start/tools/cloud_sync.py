"""Opencode cloud sync hook — feeds session transcripts to knowledge_artificial.

This is a placeholder for the Hybrid sync strategy (GRAI-validated PD-2):
- Primary: session-end push
- Fallback: periodic polling every 6h
- All transcripts go to knowledge_artificial with domain tags

Implementation deferred until opencode cloud sync API is finalized.
"""

import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PARENT)


def sync_from_cloud():
    """Pull new transcripts from opencode cloud -> knowledge_artificial channel."""
    raise NotImplementedError("Cloud sync not yet implemented")


def push_to_cloud():
    """Push session data to opencode cloud (placeholder)."""
    raise NotImplementedError("Cloud push not yet implemented")
