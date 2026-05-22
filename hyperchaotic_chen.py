import numpy as np

def hyperchaotic_chen(inputs, a, b, c, d):
    """
    computes the derivatives for the 4d hyperchaotic chen system
    """

    x, y, z, w = inputs

    dx_dt = a * (y - x) + w
    dy_dt = d * x - x * z + c * y
    dz_dt = x * y - b * z
    dw_dt = y * z + w

    return np.array([dx_dt, dy_dt, dz_dt, dw_dt])