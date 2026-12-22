"""Permanent conversation-delivery validation and identity failures."""


class InvalidDelivery(ValueError):
    """A malformed message that must be retained as a delivery failure."""


class ConflictingDelivery(InvalidDelivery):
    """The same logical identity was delivered with different content."""
