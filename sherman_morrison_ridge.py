import numpy as np
import matplotlib.pyplot as plt

DATA = [
    [np.array([1, x, x**2]), x**2] for x in range(20)
]

d = 3

def main():
    sigma_n = 0.1
    M = 1 / sigma_n**2 * np.eye(d)
    b = np.zeros(d)

    for [x, y] in DATA:
        v = M@x
        s = 1 + x@v
        M = M - np.outer(v, v) / s
        b = b + y*x


    mu = M@b
    sigma = sigma_n**2*M


    grid = np.linspace(-5, 25, 200)
    Phi = np.column_stack([np.ones_like(grid), grid, grid**2])
    mean = Phi@mu
    var_f = np.sum((Phi@sigma)*Phi, axis=1)
    std_y = np.sqrt(var_f + sigma_n**2)

    plt.scatter([x[1] for x, _ in DATA], [y for _, y in DATA], color="black", label="data")
    plt.plot(grid, mean, label="posterior mean")
    plt.fill_between(grid, mean-2*std_y, alpha=0.3, label=r"$\pm 2 \sigma_y$")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.show()



if __name__ == "__main__":
    main()
