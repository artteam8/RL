# не относится к frozen lake
import numpy as np
import random

n = 4

v = np.zeros([n])
R = np.array([1, 2, 3, 4])

def softmax(x):
    values = [np.e**x[i] for i in range(len(x))]
    s = sum(values)
    return [values[i]/s for i in range(len(x))]

P = np.array([softmax([random.randrange(-5, 5) for _ in range(len(R))]) for _ in range(n)])

gamma = 0.9
eps = 1e-6

for i in range(100):
    _v = R + gamma * P @ v
    delta = np.max(np.abs(v - _v))
    v = _v
    if delta < eps:
        print(i)
        break

print("\nИтоговые ценности состояний v_pi:")
for s in range(n):
    print(f"  v({s}) = {v[s]:.6f}")

I = np.eye(n)
v_exact = np.linalg.solve(I - gamma * P, R)
print("\nТочное решение (для проверки):")
for s in range(n):
    print(f"  v({s}) = {v_exact[s]:.6f}")

print(f"\nРазница между итерационным и точным: {np.max(np.abs(v - v_exact)):.2e}")
