import numpy as np
A = np.array([[272,138,341,131,151],[366,199,130,320,18],[226,245,91,245,226],[18,320,130,199,366],[151,131,341,138,272]])
B = np.array([[434,1311,312,278,966],[204,812,934,280,1071],[626,620,809,620,626],[1071,280,934,812,204],[966,278,312,1311,434]])
def det(M, p=29):
    M = M.copy() % p; n = len(M); d = 1
    for i in range(n):
        piv = next((r for r in range(i, n) if M[r, i] % p), None)
        if piv is None: return 0
        if piv != i: M[[i, piv]] = M[[piv, i]]; d = -d
        d = d * int(M[i, i]) % p; inv = pow(int(M[i, i]), -1, p); M[i] = M[i] * inv % p
        for r in range(n):
            if r != i: M[r] = (M[r] - M[r, i] * M[i]) % p
    return d % p
def order(M, p=29, lim=30_000_000):
    I = np.eye(len(M), dtype=np.int64); X = M % p; k = 1
    while not (X == I).all():
        X = X @ M % p; k += 1
        if k > lim: return None
    return k
for name, M in (("A (sum 1033)", A), ("B (sum 3301)", B)):
    print(name, "rows sums", M.sum(1), "cols", M.sum(0), "diag", np.trace(M), np.trace(M[::-1]))
    print((M % 29))
    d = det(M); print(" det mod 29 =", d)
    if d: print(" order of M mod 29 =", order(M))
    # rank
    for q in (28, 30, 31, 59, 109):
        print("  det mod", q, "=", "-" if q in (28, 30) else det(M, q))
