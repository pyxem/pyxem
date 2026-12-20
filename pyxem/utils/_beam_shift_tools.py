import copy
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.optimize as opt
from matplotlib.colors import hsv_to_rgb
from hyperspy.signals import Signal2D


@dataclass(frozen=True)
class _CropGeometry:
    """Crop of a fully aligned frame, in NumPy ``(y, x)`` order."""

    start_yx: tuple[int, int]
    shape_yx: tuple[int, int]

    @property
    def stop_yx(self) -> tuple[int, int]:
        return (
            self.start_yx[0] + self.shape_yx[0],
            self.start_yx[1] + self.shape_yx[1],
        )

    @property
    def start_xy(self) -> tuple[int, int]:
        return self.start_yx[::-1]

    @property
    def shape_xy(self) -> tuple[int, int]:
        return self.shape_yx[::-1]


def _get_centered_crop_margin(shifts: np.ndarray, size: int) -> int:
    """Return the symmetric margin required for order 0 or 1 shifting.

    With constant filling, an output pixel is independent of padding when its
    input coordinate is between 0 and ``size - 1``. The output coordinate is
    ``index - shift``, so the positive and negative shift extrema determine
    the valid limits at the low and high edges, respectively.
    """
    min_shift = float(np.min(shifts))
    max_shift = float(np.max(shifts))
    low = max(0, int(np.ceil(max_shift)))
    high = min(size, int(np.floor(size + min_shift)))
    return max(0, low, size - high)


def _get_centered_crop_geometry(
    shifts_xy: np.ndarray,
    signal_shape_xy: Sequence[int],
    crop: str,
    order: int,
) -> _CropGeometry:
    """Calculate a centered crop valid for every supplied beam shift.

    Parameters
    ----------
    shifts_xy : numpy.ndarray
        Array with a final dimension of size 2 containing ``(x, y)`` shifts.
    signal_shape_xy : tuple of int
        Input signal shape in HyperSpy ``(x, y)`` order.
    crop : {"square", "rectangular"}
        Whether to use the limiting axis for both dimensions or crop each
        dimension independently.
    order : {0, 1}
        Interpolation order passed to :func:`scipy.ndimage.shift`.

    Notes
    -----
    A square crop can require margins differing by one pixel when the input
    axis dimensions have different parity. The crop remains within the valid
    centered rectangle and axis calibration can be sliced without approximation.
    Rectangular outputs with an x dimension smaller than two pixels and square
    outputs with a side smaller than two pixels are rejected because HyperSpy's
    blockwise map can squeeze a trailing singleton signal dimension.
    """
    if crop not in ("square", "rectangular"):
        raise ValueError('crop must be either "square" or "rectangular"')
    if order not in (0, 1):
        raise NotImplementedError(
            "Cropping is currently supported only for interpolation orders 0 and 1."
        )
    if len(signal_shape_xy) != 2:
        raise ValueError("signal_shape_xy must contain two dimensions")

    signal_shape_xy = tuple(int(size) for size in signal_shape_xy)
    if any(size <= 0 for size in signal_shape_xy):
        raise ValueError("Signal dimensions must be positive")

    try:
        shifts_xy = np.asarray(shifts_xy, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Shifts must be a numeric array") from error
    if shifts_xy.ndim == 0 or shifts_xy.shape[-1] != 2:
        raise ValueError("The final shifts dimension must have size 2")
    if shifts_xy.size == 0:
        raise ValueError("At least one beam shift is required")
    if not np.isfinite(shifts_xy).all():
        raise ValueError("Beam shifts must contain only finite values")

    margins_xy = tuple(
        _get_centered_crop_margin(shifts_xy[..., axis].ravel(), size)
        for axis, size in enumerate(signal_shape_xy)
    )
    rectangular_shape_xy = tuple(
        size - 2 * margin for size, margin in zip(signal_shape_xy, margins_xy)
    )
    if any(size <= 0 for size in rectangular_shape_xy):
        raise ValueError(
            "The beam shifts are too large to leave a non-empty centered crop"
        )

    if crop == "rectangular":
        if rectangular_shape_xy[0] < 2:
            raise ValueError(
                "Rectangular cropping requires at least two pixels along "
                "the output x axis"
            )
        start_xy = margins_xy
        shape_xy = rectangular_shape_xy
    else:
        side = min(rectangular_shape_xy)
        if side < 2:
            raise ValueError(
                "Square cropping requires an output side length of at least "
                "two pixels"
            )
        # Floor division puts the unavoidable extra pixel on the high edge
        # when the input and output dimensions have different parity.
        start_xy = tuple((size - side) // 2 for size in signal_shape_xy)
        shape_xy = (side, side)

    return _CropGeometry(start_yx=start_xy[::-1], shape_yx=shape_xy[::-1])


def _make_bivariate_histogram(
    x_position, y_position, histogram_range=None, masked=None, bins=200, spatial_std=3
):
    s0_flat = x_position.flatten()
    s1_flat = y_position.flatten()

    if masked is not None:
        temp_s0_flat = []
        temp_s1_flat = []
        for data0, data1, masked_value in zip(s0_flat, s1_flat, masked.flatten()):
            if not masked_value:
                temp_s0_flat.append(data0)
                temp_s1_flat.append(data1)
        s0_flat = np.array(temp_s0_flat)
        s1_flat = np.array(temp_s1_flat)

    if histogram_range is None:
        if s0_flat.std() > s1_flat.std():
            s0_range = (
                s0_flat.mean() - s0_flat.std() * spatial_std,
                s0_flat.mean() + s0_flat.std() * spatial_std,
            )
            s1_range = (
                s1_flat.mean() - s0_flat.std() * spatial_std,
                s1_flat.mean() + s0_flat.std() * spatial_std,
            )
        else:
            s0_range = (
                s0_flat.mean() - s1_flat.std() * spatial_std,
                s0_flat.mean() + s1_flat.std() * spatial_std,
            )
            s1_range = (
                s1_flat.mean() - s1_flat.std() * spatial_std,
                s1_flat.mean() + s1_flat.std() * spatial_std,
            )
    else:
        s0_range = histogram_range
        s1_range = histogram_range

    hist2d, xedges, yedges = np.histogram2d(
        s0_flat,
        s1_flat,
        bins=bins,
        range=[[s0_range[0], s0_range[1]], [s1_range[0], s1_range[1]]],
    )

    s_hist = Signal2D(hist2d).swap_axes(0, 1)
    s_hist.axes_manager[0].offset = xedges[0]
    s_hist.axes_manager[0].scale = xedges[1] - xedges[0]
    s_hist.axes_manager[1].offset = yedges[0]
    s_hist.axes_manager[1].scale = yedges[1] - yedges[0]
    return s_hist


def _get_corner_mask(s, corner_size=0.05):
    corner_slice_list = _get_corner_slices(s, corner_size=corner_size)
    mask = np.ones_like(s.data, dtype=bool)
    for corner_slice in corner_slice_list:
        mask[corner_slice] = False

    s_mask = s._deepcopy_with_new_data(mask).T
    return s_mask


def _get_corner_slices(s, corner_size=0.05):
    """Get signal slices for the corner positions for a Signal2D.

    Returns
    -------
    corner_array : slice tuple
        Tuple with the corner slices.

    """
    if s.axes_manager.signal_dimension != 0:
        raise ValueError("s need to have 0 signal dimensions")
    if s.axes_manager.navigation_dimension != 2:
        raise ValueError("s need to have 2 navigation dimensions")
    am = s.axes_manager.navigation_axes
    a0_range = (am[0].high_index - am[0].low_index) * corner_size
    a1_range = (am[1].high_index - am[1].low_index) * corner_size
    a0_range, a1_range = int(a0_range), int(a1_range)

    corner00_slice = np.s_[: a0_range + 1, : a1_range + 1]
    corner01_slice = np.s_[: a0_range + 1, am[1].high_index - a1_range :]
    corner10_slice = np.s_[am[0].high_index - a0_range :, : a1_range + 1]
    corner11_slice = np.s_[am[0].high_index - a0_range :, am[1].high_index - a1_range :]

    return (corner00_slice, corner01_slice, corner10_slice, corner11_slice)


def _f_min(X, p):
    plane_xyz = p[0:3]
    distance = (plane_xyz * X).sum(axis=1) + p[3]
    return distance / np.linalg.norm(plane_xyz)


def _residuals(params, X):
    return _f_min(X, params)


def _magnitude_deviations(params, X):
    plane_x_xy = params[0:2]
    plane_y_xy = params[3:5]
    distance_x = (plane_x_xy * X[:, :2]).sum(axis=1) + params[2]
    distance_y = (plane_y_xy * X[:, :2]).sum(axis=1) + params[5]
    distance = np.sqrt(((distance_x - X[:, 2]) ** 2 + (distance_y - X[:, 3]) ** 2))

    return distance - np.mean(distance)


def _plane_parameters_to_image(p, xaxis, yaxis):
    """Get a plane 2D array from plane parameters.

    Assumes a regularly spaced grid.

    Parameters
    ----------
    p : list
        4 values, like [0.1, 0.1, 0.1, 0.1]
    xaxis, yaxis : ~numpy.typing.ArrayLike
        List of x- and y-positions. For example via the axes_manager.
        s.axes_manager.signal_axes[0].axis

    Returns
    -------
    plane_image : 2D NumPy array

    Example
    -------
    >>> plane = _plane_parameters_to_image([1.2, 0.2, 3.2, 0.5], range(50), range(60))

    """
    x, y = np.meshgrid(xaxis, yaxis)
    z = (-p[0] * x - p[1] * y - p[3]) / p[2]
    return z


def _get_linear_plane_from_signal2d(signal, mask=None, initial_values=None):
    if len(signal.axes_manager.navigation_axes) != 0:
        raise ValueError("signal need to have 0 navigation dimensions")
    if len(signal.axes_manager.signal_axes) != 2:
        raise ValueError("signal need to have 2 signal dimensions")
    if initial_values is None:
        initial_values = [0.1, 0.1, 0.1, 0.1]

    sam = signal.axes_manager.signal_axes
    xaxis, yaxis = sam[0].axis, sam[1].axis
    x, y = np.meshgrid(xaxis, yaxis)
    xx, yy = x.flatten(), y.flatten()
    values = signal.data.flatten()
    points = np.stack((xx, yy, values)).T
    if mask is not None:
        if mask.__array__().shape != signal.__array__().shape:
            raise ValueError("signal and mask need to have the same shape")
        points = points[np.invert(mask).flatten()]

    p = opt.leastsq(_residuals, initial_values, args=points)[0]

    plane = _plane_parameters_to_image(p, xaxis, yaxis)
    return plane


def _get_linear_plane_by_minimizing_magnitude_variance(
    signal, mask=None, initial_values=None
):
    if len(signal.axes_manager.navigation_axes) != 2:
        raise ValueError("signal needs to have 2 navigation dimensions")
    if len(signal.axes_manager.signal_axes) != 1:
        raise ValueError("signal needs to have 1 signal dimension")
    if initial_values is None:
        initial_values = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]

    signal = signal.T
    sam = signal.axes_manager.signal_axes
    xaxis, yaxis = sam[0].axis, sam[1].axis
    x, y = np.meshgrid(xaxis, yaxis)
    xx, yy = x.flatten(), y.flatten()
    values_x = signal.data[0].flatten()
    values_y = signal.data[1].flatten()
    points = np.stack((xx, yy, values_x, values_y)).T
    if mask is not None:
        if mask.__array__().shape != signal.T.__array__().shape[:2]:
            raise ValueError("signal and mask need to have the same navigation shape")
        points = points[np.invert(mask).flatten()]

    p = opt.leastsq(_magnitude_deviations, initial_values, args=points)[0]

    x, y = np.meshgrid(xaxis, yaxis)
    z_x = p[0] * x + p[1] * y + p[2]
    z_y = p[3] * x + p[4] * y + p[5]

    return np.stack((z_x, z_y), axis=-1)


def _get_limits_from_array(data, sigma=4, ignore_zeros=False, ignore_edges=False):
    if ignore_edges:
        x_lim = int(data.shape[0] * 0.05)
        y_lim = int(data.shape[1] * 0.05)
        data_array = copy.deepcopy(data[x_lim:-x_lim, y_lim:-y_lim])
    else:
        data_array = copy.deepcopy(data)
    if ignore_zeros:
        data_array = np.ma.masked_values(data_array, 0.0)
    mean = data_array.mean()
    data_variance = data_array.std() * sigma
    clim = (mean - data_variance, mean + data_variance)
    if data_array.min() > clim[0]:
        clim = list(clim)
        clim[0] = data_array.min()
        clim = tuple(clim)
    if data_array.max() < clim[1]:
        clim = list(clim)
        clim[1] = data_array.max()
        clim = tuple(clim)
    return clim


def _get_rgb_phase_array(phase, rotation=None, max_phase=2 * np.pi, phase_lim=None):
    phase = _find_phase(phase, rotation=rotation, max_phase=max_phase)
    phase = phase / (2 * np.pi)
    S = np.ones_like(phase)
    HSV = np.dstack((phase, S, S))
    RGB = hsv_to_rgb(HSV)
    return RGB


def _find_phase(phase, rotation=None, max_phase=2 * np.pi):
    if rotation is not None:
        phase = phase + math.radians(rotation)
    phase = phase % max_phase
    return phase


def _get_rgb_phase_magnitude_array(
    phase,
    magnitude,
    rotation=None,
    magnitude_limits=None,
    max_phase=2 * np.pi,
    only_phase=False,
):
    phase = _find_phase(phase, rotation=rotation, max_phase=max_phase)
    phase = phase / (2 * np.pi)

    if not only_phase:
        if magnitude_limits is not None:
            np.clip(magnitude, magnitude_limits[0], magnitude_limits[1], out=magnitude)
        magnitude_max = magnitude.max()
        if magnitude_max == 0:
            magnitude_max = 1
        magnitude = magnitude / magnitude_max
    else:
        magnitude = np.ones_like(phase)
    S = np.ones_like(phase)
    HSV = np.dstack((phase, S, magnitude))
    RGB = hsv_to_rgb(HSV)
    return RGB
