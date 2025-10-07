import math
import numpy as np

def f1(x, y): return x**2 + x*y - 10
def f2(x, y): return y + 3*x*y**2 - 57
def g1B(x, y): return 10 / (x + y)
def g2A(x, y): return 57 / (1 + 3*x*y)

def garis(tebal=False):
    print("="*78 if tebal else "-"*78)

def header(judul):
    garis(True)
    print(f"{judul:^78}")
    garis(True)

def print_table(rows, headers, widths=None):
    if not widths:
        widths = [10, 14, 14, 14, 14, 14]
    print("+" + "+".join(["-"*w for w in widths]) + "+")
    print("|" + "|".join(h.center(w) for h, w in zip(headers, widths)) + "|")
    print("+" + "+".join(["-"*w for w in widths]) + "+")
    for r in rows:
        line = "|"
        for x, w in zip(r, widths):
            if isinstance(x, (float, int)):
                if abs(x) > 1e5 or abs(x) < 1e-5:
                    line += f"{x:>{w}.3e}|"
                else:
                    line += f"{x:>{w}.6f}|"
            else:
                line += f"{x:^{w}}|"
        print(line)
    print("+" + "+".join(["-"*w for w in widths]) + "+")

# METODE 1: Iterasi Titik Tetap - Jacobi
def jacobi(x0, y0, eps=1e-6, maxit=20):
    x, y = x0, y0
    rows = []
    for i in range(1, maxit+1):
        x1 = g1B(x, y)
        y1 = g2A(x, y)
        dx, dy = abs(x1 - x), abs(y1 - y)
        err = max(dx, dy)
        rows.append((i, x1, y1, f1(x1, y1), f2(x1, y1), err))
        if err < eps:
            break
        x, y = x1, y1
    return rows, x1, y1

# METODE 2: Iterasi Titik Tetap - Seidel 
def seidel(x0, y0, eps=1e-6, maxit=20):
    x, y = x0, y0
    rows = []
    for i in range(1, maxit+1):
        x1 = 0.9 * g1B(x, y) + 0.1 * x
        y1 = 0.9 * g2A(x1, y) + 0.1 * y
        dx, dy = abs(x1 - x), abs(y1 - y)
        err = max(dx, dy)
        rows.append((i, x1, y1, f1(x1, y1), f2(x1, y1), err))
        if err < eps:
            break
        x, y = x1, y1
    return rows, x1, y1

# METODE 3: Newton-Raphson
def newton(x0, y0, eps=1e-6, maxit=20):
    x, y = x0, y0
    rows = []
    for i in range(1, maxit+1):
        F = np.array([f1(x, y), f2(x, y)])
        J = np.array([[2*x + y, x],
                      [3*y**2, 1 + 6*x*y]])
        delta = np.linalg.solve(J, -F)
        x1, y1 = x + delta[0], y + delta[1]
        err = max(abs(delta[0]), abs(delta[1]))
        rows.append((i, x1, y1, f1(x1, y1), f2(x1, y1), err))
        if err < eps:
            break
        x, y = x1, y1
    return rows, x1, y1

# METODE 4: Secant 
def secant(x0, y0, eps=1e-6, maxit=20):
    x, y = x0, y0
    rows = []
    for i in range(1, maxit+1):
        F = np.array([f1(x, y), f2(x, y)])
        h = 1e-5
        J = np.array([
            [(f1(x + h, y) - f1(x - h, y)) / (2*h), (f1(x, y + h) - f1(x, y - h)) / (2*h)],
            [(f2(x + h, y) - f2(x - h, y)) / (2*h), (f2(x, y + h) - f2(x, y - h)) / (2*h)]
        ])
        delta = np.linalg.solve(J, -F)
        x1, y1 = x + delta[0], y + delta[1]
        err = max(abs(delta[0]), abs(delta[1]))
        rows.append((i, x1, y1, f1(x1, y1), f2(x1, y1), err))
        if err < eps:
            break
        x, y = x1, y1
    return rows, x1, y1

# MAIN PROGRAM
if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6
    hasil = []

    print("\n==============================================================")
    print(" DEMONSTRASI 4 METODE PENYELESAIAN SISTEM NON-LINEAR")
    print("==============================================================")
    print("Persamaan:")
    print("  f1(x, y) = x^2 + xy - 10 = 0")
    print("  f2(x, y) = y + 3xy^2 - 57 = 0\n")
    print("Fungsi Iterasi (NIMx = 2):")
    print("  g1B(x, y) = 10 / (x + y)")
    print("  g2A(x, y) = 57 / (1 + 3xy)\n")

    for nama, metode in [
        ("Jacobi (g1B+g2A)", jacobi),
        ("Seidel (g1B+g2A)", seidel),
        ("Newton-Raphson", newton),
        ("Secant", secant)
    ]:
        rows, xsol, ysol = metode(x0, y0, eps)
        konvergen = len(rows) < 20
        status = "Konvergen" if konvergen else "Divergen"
        hasil.append((nama, status, len(rows), xsol, ysol))

        header(f"METODE: {nama}")
        print("5 Iterasi Terakhir:")
        print_table(rows[-5:], ["Iterasi", "x", "y", "f1(x,y)", "f2(x,y)", "Error"])
        print()
        if konvergen:
            print(f" KONVERGEN pada iterasi ke-{len(rows)}")
            print(f"Solusi: x = {xsol:.6f}, y = {ysol:.6f}")
        else:
            print(f" Tidak konvergen setelah {len(rows)} iterasi")
        print("\n")

    header("RINGKASAN HASIL")
    print_table(
        hasil,
        ["Metode", "Status", "Iterasi", "x", "y", " "],
        widths=[22, 14, 10, 14, 14, 4]
    )
