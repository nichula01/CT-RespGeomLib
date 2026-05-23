import numpy as np
from scipy.interpolate import splprep, splev
from scipy.signal import savgol_filter


def arclength_parameter(points):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return np.array([0.0])

    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]

    if total <= 1e-12:
        return np.linspace(0.0, 1.0, len(pts))

    return cum / total


def resample_polyline(points, radii=None, n_samples=32):
    """
    Uniformly resample a 3D polyline by normalized arclength.
    """
    pts = np.asarray(points, dtype=float)

    if len(pts) < 2:
        if radii is None:
            return pts
        return pts, np.asarray(radii, dtype=float)

    s = arclength_parameter(pts)
    s_new = np.linspace(0.0, 1.0, int(n_samples))

    out = np.zeros((len(s_new), 3), dtype=float)
    for k in range(3):
        out[:, k] = np.interp(s_new, s, pts[:, k])

    if radii is None:
        return out

    r = np.asarray(radii, dtype=float)
    r_new = np.interp(s_new, s, r)
    return out, r_new


def smooth_centerline(points, n_samples=48, smoothing=0.001, preserve_endpoints=True):
    """
    Smooth a centerline using a cubic B-spline when possible.
    Falls back to arclength resampling for short or ill-conditioned paths.

    Parameters
    ----------
    points : array-like, shape (N, 3)
    n_samples : int
        Number of output samples.
    smoothing : float
        Relative smoothing factor. Larger values produce smoother curves.
    preserve_endpoints : bool
        Force first/last output point to match original endpoints exactly.
    """
    pts = np.asarray(points, dtype=float)

    if len(pts) < 4:
        out = resample_polyline(pts, n_samples=n_samples)
        if preserve_endpoints and len(out) >= 2:
            out[0] = pts[0]
            out[-1] = pts[-1]
        return out

    # Remove duplicate/near-duplicate consecutive points.
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-8:
            keep.append(i)
    pts = pts[keep]

    if len(pts) < 4:
        out = resample_polyline(pts, n_samples=n_samples)
        if preserve_endpoints and len(out) >= 2:
            out[0] = pts[0]
            out[-1] = pts[-1]
        return out

    s = arclength_parameter(pts)

    try:
        # splprep smoothing value is absolute-ish; scale by path length.
        path_len = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
        smooth_abs = float(smoothing) * max(path_len, 1.0)

        tck, _ = splprep(
            [pts[:, 0], pts[:, 1], pts[:, 2]],
            u=s,
            s=smooth_abs,
            k=min(3, len(pts) - 1),
        )

        s_new = np.linspace(0.0, 1.0, int(n_samples))
        xs, ys, zs = splev(s_new, tck)
        out = np.column_stack([xs, ys, zs]).astype(float)

    except Exception:
        out = resample_polyline(pts, n_samples=n_samples)

    if preserve_endpoints and len(out) >= 2:
        out[0] = pts[0]
        out[-1] = pts[-1]

    return out


def smooth_radius_profile(radii, n_samples=48, window=7, polyorder=2, preserve_endpoints=True):
    """
    Smooth and uniformly resample a radius profile.
    """
    r = np.asarray(radii, dtype=float)

    if len(r) < 2:
        return np.full(int(n_samples), float(r[0]) if len(r) else 1.0)

    s = np.linspace(0.0, 1.0, len(r))
    s_new = np.linspace(0.0, 1.0, int(n_samples))
    r_new = np.interp(s_new, s, r)

    # Ensure valid Savitzky-Golay window.
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, len(r_new) if len(r_new) % 2 == 1 else len(r_new) - 1)

    if w >= 5 and w > polyorder:
        try:
            r_smooth = savgol_filter(r_new, window_length=w, polyorder=polyorder)
        except Exception:
            r_smooth = r_new
    else:
        r_smooth = r_new

    r_smooth = np.maximum(r_smooth, 1e-3)

    if preserve_endpoints:
        r_smooth[0] = r[0]
        r_smooth[-1] = r[-1]

    return r_smooth


def smooth_centerline_and_radius(
    points,
    radii,
    n_samples=48,
    centerline_smoothing=0.001,
    radius_window=7,
    preserve_endpoints=True,
):
    """
    Smooth centerline and radius together while preserving ports.
    """
    pts = np.asarray(points, dtype=float)
    r = np.asarray(radii, dtype=float)

    if len(pts) != len(r):
        # Fallback: resample radius using whatever length exists.
        pts_new = smooth_centerline(
            pts,
            n_samples=n_samples,
            smoothing=centerline_smoothing,
            preserve_endpoints=preserve_endpoints,
        )
        r_new = smooth_radius_profile(
            r,
            n_samples=n_samples,
            window=radius_window,
            preserve_endpoints=preserve_endpoints,
        )
        return pts_new, r_new

    pts_new = smooth_centerline(
        pts,
        n_samples=n_samples,
        smoothing=centerline_smoothing,
        preserve_endpoints=preserve_endpoints,
    )

    r_new = smooth_radius_profile(
        r,
        n_samples=n_samples,
        window=radius_window,
        preserve_endpoints=preserve_endpoints,
    )

    return pts_new, r_new
