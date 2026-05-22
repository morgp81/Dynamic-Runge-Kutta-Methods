import numpy as np

from lorenz import lorenz
from rk_methods import euler, euler_dynamic, explicit_rk2_dynamic, implicit_rk2_dynamic
from rossler import rossler

sigma = 10
rho = 28
beta = 8/3

x = 1
y = 2
z = 3

print(lorenz([x, y, z], sigma, rho, beta))

print(euler(x, y, z, sigma, rho, beta, 0.01))

print(euler_dynamic([x, y, z], lorenz, 0.01, sigma, rho, beta))

print(explicit_rk2_dynamic([x, y, z], lorenz, 0.01, sigma, rho, beta))

print(implicit_rk2_dynamic([x, y, z], lorenz, 0.01, sigma, rho, beta))

print(implicit_rk2_dynamic([x, y, z], lorenz, 0.01, sigma, rho, beta, maxIter=50, tol=1e-8))

print(implicit_rk2_dynamic([x, y, z], rossler, 0.01, 0.2, 0.2, 5.7, maxIter=50, tol=1e-8))