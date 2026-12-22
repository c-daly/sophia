"""Permanent conversation-delivery validation and identity failures."""


class InvalidDelivery(ValueError):
    """A permanent input error retained as an auditable delivery failure."""


class ConflictingDelivery(InvalidDelivery):
    """The same logical identity was delivered with different content."""
