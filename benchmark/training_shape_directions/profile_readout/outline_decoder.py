"""Return an outline-guided pair of category shapes from a small fitted linear map."""
import numpy as np
from decoder import correspond


def predict_pair(bank, category, reference_ids, reference_clouds, outlines):
    """Supply the fitted category's normalized reference clouds and both ten-view outlines.

    Each outline contains ten widths followed by ten heights, measured as fractions
    of the original video frame dimensions. Reference clouds use the fitted 2,048
    points, normalized in the original dataset frame, in the fitted object order.
    """
    index = list(bank['categories']).index(category)
    if list(reference_ids) != bank['reference_ids'][index].tolist():
        raise ValueError('The five reference IDs must match the fitted object order.')
    clouds = np.asarray(reference_clouds)
    outlines = np.asarray(outlines, dtype=float)
    if clouds.shape != (5, 2048, 3) or not np.isfinite(clouds).all():
        raise ValueError('Expected five finite 2,048-point reference clouds.')
    if outlines.shape != (2, 20) or not np.isfinite(outlines).all() or np.any((outlines<0)|(outlines>1)):
        raise ValueError('Expected two outlines with 20 measured fractions each.')
    ordered = correspond(clouds, int(bank['reference_index'][index])).astype(float)
    half_difference = (outlines[0] - outlines[1]) / 2
    contrast = half_difference @ bank['weights'][index]
    average = ordered.mean(axis=0)
    movement = np.einsum('i,ijk->jk', contrast, ordered-average)
    return np.stack([average+movement, average-movement])
