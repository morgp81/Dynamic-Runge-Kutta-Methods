import numpy as np

def rossler(inputs, a, b, c):
    """
    computes the derivatives for the rossler system
    """

    x, y, z = inputs

    dx_dt = -y - z
    dy_dt = x + a * y
    dz_dt = b + z * (x - c)

    return np.array([dx_dt, dy_dt, dz_dt])