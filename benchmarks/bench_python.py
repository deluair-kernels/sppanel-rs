from time import perf_counter_ns

import numpy as np
from scipy.sparse import csr_matrix

v = np.fromfile("panel.bin", dtype="<f8")
n, t = map(int, v[:2])
col = v[2 : 2 + 4 * n].astype(int)
y, x = v[2 + 4 * n :].reshape(2, n, t)
w = csr_matrix((np.full(4 * n, 0.25), col, np.arange(0, 4 * n + 1, 4)), shape=(n, n))
eig = np.linalg.eigvals(w.toarray())
start = perf_counter_ns()
u = y - y.mean(1, keepdims=True)
p = x - x.mean(1, keepdims=True)
z = w @ u
yy, xy, yz = (u.ravel() @ q.ravel() for q in (u, p, z))
xx, xz = (p.ravel() @ q.ravel() for q in (p, z))
zz = z.ravel() @ z.ravel()
a, b, c = yy - xy**2 / xx, yz - xy * xz / xx, zz - xz**2 / xx
lo, hi = -0.9, 0.9
for _ in range(48):
    r = (lo + hi) / 2
    if n * (b - r * c) > (a - r * (2 * b - r * c)) * (eig / (1 - r * eig)).sum().real:
        lo = r
    else:
        hi = r
r = (lo + hi) / 2
out = ((xy - r * xz) / xx, r, (a - r * (2 * b - r * c)) / (n * (t - 1)))
print("RESULT", (perf_counter_ns() - start) * 1e-9, *map(float, out))
