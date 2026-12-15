"""Diagnostics for complete batches of tool calls in a feedback turn."""

from collections import Counter

from common import data_digest


def same_batch(calls, expected, finish):
    """Allow a different order, but preserve repeated calls and their arguments."""
    if finish != "stop" or not isinstance(calls, list) or not isinstance(expected, list):
        return False
    return Counter(map(data_digest, calls)) == Counter(map(data_digest, expected))
