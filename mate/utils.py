"""Shared MATE Python helpers."""


def _row_major_strides(shape):
    stride = 1
    strides = []
    for extent in reversed(shape):
        strides.append(stride)
        stride *= extent
    return tuple(reversed(strides))


def cosize(shape, strides=None):
    """Return the storage span for a shape/stride layout, measured in elements."""

    shape = tuple(shape)
    if strides is None:
        strides = _row_major_strides(shape)
    else:
        strides = tuple(strides)
        assert len(shape) == len(strides), "shape and strides must have the same rank"

    size = 1
    for extent, stride in zip(shape, strides):
        size += (extent - 1) * stride
    return size


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


__all__ = ["ceil_div"]
