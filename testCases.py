import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from lorenz import lorenz
from rk_methods import euler, euler, explicit_rk2, explicit_rk4, implicit_rk2
from rossler import rossler
from hyperchaotic_chen import hyperchaotic_chen

sigma = 10
rho = 28
beta = 8/3

x = 1
y = 2
z = 3

print("lorenz: ", lorenz([x, y, z], sigma, rho, beta))

print("euler (lorenz): ", euler([x, y, z], lorenz, 0.01, sigma, rho, beta))

print("explicit_rk2 (lorenz): ",  explicit_rk2([x, y, z], lorenz, 0.01, sigma, rho, beta))

print("implicit_rk2 (lorenz): ", implicit_rk2([x, y, z], lorenz, 0.01, sigma, rho, beta))

print("explicit_rk4 (lorenz): ", explicit_rk4([x, y, z], lorenz, 0.01, sigma, rho, beta))

print("implicit_rk2 (Rossler): ", implicit_rk2([x, y, z], rossler, 0.01, 0.1, 0.1, 14, maxIter=50, tol=1e-8))

print("explicit_rk4 (Rossler): ", explicit_rk4([x, y, z], rossler, 0.01, 0.2, 0.2, 5.7))

print("implicit_rk2 (Hyperchaotic Chen): ", implicit_rk2([1, 1, 1, 1], hyperchaotic_chen, 0.001, 35, 3, 12, 7, maxIter=50, tol=1e-8))

# ====================
# lorenz system
# ====================

t_final = 100
h = 0.01
number_of_steps = int(t_final / h)

inputs = np.array([x, y, z], dtype=float)

lorenz_values = []

for i in range(number_of_steps):

    inputs = implicit_rk2(
        inputs,
        lorenz,
        h,
        sigma,
        rho,
        beta,
        maxIter=50,
        tol=1e-8
    )

    lorenz_values.append(inputs.copy())

lorenz_values = np.array(lorenz_values)

fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    lorenz_values[:, 0],
    lorenz_values[:, 1],
    lorenz_values[:, 2],
    label="lorenz attractor"
)

ax.set_title("lorenz attractor using implicit rk2")
ax.set_xlabel("x axis")
ax.set_ylabel("y axis")
ax.set_zlabel("z axis")

ax.legend()

plt.savefig("lorenz_attractor_implicit_rk2.png")


# ====================
# rossler system
# ====================

inputs = np.array([x, y, z], dtype=float)

rossler_values = []

for i in range(number_of_steps):

    inputs = implicit_rk2(
        inputs,
        rossler,
        h,
        0.2,
        0.2,
        5.7,
        maxIter=50,
        tol=1e-8
    )

    rossler_values.append(inputs.copy())

rossler_values = np.array(rossler_values)

fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    rossler_values[:, 0],
    rossler_values[:, 1],
    rossler_values[:, 2],
    label="rossler attractor"
)

ax.set_title("rossler attractor using implicit rk2")
ax.set_xlabel("x axis")
ax.set_ylabel("y axis")
ax.set_zlabel("z axis")

ax.legend()

plt.savefig("rossler_attractor_implicit_rk2.png")

# ====================
# hyperchaotic chen system
# ====================

a = 35
b = 3
c = 12
d = 7

h = 0.001
steps = 50000

inputs = np.array([1, 1, 1, 1], dtype=float)

chen_values = []

for i in range(steps):

    inputs = implicit_rk2(
        inputs,
        hyperchaotic_chen,
        h,
        a,
        b,
        c,
        d,
        maxIter=50,
        tol=1e-8
    )

    chen_values.append(inputs.copy())

chen_values = np.array(chen_values)

t = np.arange(steps) * h

plt.figure(figsize=(12, 6))

plt.plot(t, chen_values[:, 0], label="x")
plt.plot(t, chen_values[:, 1], label="y")
plt.plot(t, chen_values[:, 2], label="z")
plt.plot(t, chen_values[:, 3], label="w")

plt.title("hyperchaotic chen system using implicit rk2")
plt.xlabel("time")
plt.ylabel("value")

plt.legend()

plt.savefig("hyperchaotic_chen_implicit_rk2.png")

plt.show()