import numpy as np

from lorenz import lorenz

def euler_dynamic(inputs, diffeq, h, *params):
    """
    solves one step of eulers method for a system of differential equations

    inputs:
        inputs  - current values of the system
        diffeq  - function that returns the derivatives
        h       - step size
        *params - extra parameters for the differential equation

    returns:
        outputs - next step values
    """

    inputs = np.array(inputs, dtype=float)

    derivative = np.array(diffeq(inputs, *params))

    outputs = inputs + derivative * h

    return outputs


def euler(x0, y0, z0, sigma, rho, beta, h):
    """
    solves one step of eulers method for the lorenz system

    inputs:
        x0, y0, z0 - current values
        sigma      - lorenz sigma parameter
        rho        - lorenz rho parameter
        beta       - lorenz beta parameter
        h          - step size

    returns:
        array containing next x, y, and z values
    """

    k1_x, k1_y, k1_z = lorenz([x0, y0, z0], sigma, rho, beta)

    x = x0 + k1_x * h
    y = y0 + k1_y * h
    z = z0 + k1_z * h

    return np.array([x, y, z])

#k1 = f(current point)
#predictor = current point + h*k1
#k2 = f(predictor)
#new point = current point + h*(k1+k2)/2

def explicit_rk2_dynamic(inputs, diffeq, h, *params):

    inputs = np.array(inputs, dtype=float)
    k1 = np.array(diffeq(inputs, *params))
    eulerOutputs = inputs + k1 * h
    k2 = np.array(diffeq(eulerOutputs, *params))
    outputs = inputs + (k1 + k2) * h / 2

    return outputs

# 1. use current xyz guess
# 2. build midpoint
# 3. compute slope at midpoint
# 4. use slope to compute better xyz
# 5. repeat

def implicit_rk2_dynamic(inputs, diffeq, h, *params, maxIter=10, tol=1e-6):
    #future point = current point + h*f(midpoint)
    #midpoint = (current point + future point)/2
    inputs = np.array(inputs, dtype=float)
    k1 = np.array(diffeq(inputs, *params))
    initialVals = inputs + k1 * h #guess for future point
    for i in range(maxIter):
        midpoints = np.zeros(len(inputs))
        for j in range(len(inputs)):
            midpoints[j] = (inputs[j] + initialVals[j]) / 2
        k2 = np.array(diffeq(midpoints, *params))
        newVals = np.zeros(len(inputs))
        for j in range(len(inputs)):
            newVals[j] = inputs[j] + k2[j] * h
        #if the new point is close enough to the old point, we can stop iterating
        for j in range(len(inputs)):
            if np.linalg.norm(newVals[j] - initialVals[j]) < tol:
                initialVals = newVals
                break
            else:
                initialVals = newVals

    return initialVals


def explicit_rk4(x0, y0, z0, sigma, rho, beta, h):
    k1_x, k1_y, k1_z = lorenz(x0, y0, z0, sigma, rho, beta)
    euler_x1 = x0 + k1_x * h / 2
    euler_y1 = y0 + k1_y * h / 2
    euler_z1 = z0 + k1_z * h / 2
    k2_x, k2_y, k2_z = lorenz(euler_x1, euler_y1, euler_z1, sigma, rho, beta)
    euler_x2 = x0 + k2_x * h / 2
    euler_y2 = y0 + k2_y * h / 2
    euler_z2 = z0 + k2_z * h / 2
    k3_x, k3_y, k3_z = lorenz(euler_x2, euler_y2, euler_z2, sigma, rho, beta)
    euler_x3 = x0 + k3_x * h
    euler_y3 = y0 + k3_y * h
    euler_z3 = z0 + k3_z * h
    k4_x, k4_y, k4_z = lorenz(euler_x3, euler_y3, euler_z3, sigma, rho, beta)
    x = x0 + (k1_x + 2*k2_x + 2*k3_x + k4_x) * h / 6
    y = y0 + (k1_y + 2*k2_y + 2*k3_y + k4_y) * h / 6
    z = z0 + (k1_z + 2*k2_z + 2*k3_z + k4_z) * h / 6

    return x, y, z