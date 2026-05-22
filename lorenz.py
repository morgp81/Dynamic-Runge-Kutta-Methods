import numpy as np

def lorenz(xyz, sigma, rho, beta):
    """
    computes the derivatives for the lorenz system

    inputs:
        xyz   - list or array containing x, y, and z values
        sigma - lorenz sigma parameter
        rho   - lorenz rho parameter
        beta  - lorenz beta parameter

    returns:
        array containing dx/dt, dy/dt, and dz/dt
    """

    if len(xyz) != 3:
        raise ValueError("Input must be a list or array of length 3")

    x, y, z = xyz

    dx_dt = sigma * (y - x)
    dy_dt = x * (rho - z) - y
    dz_dt = x * y - beta * z

    return np.array([dx_dt, dy_dt, dz_dt])