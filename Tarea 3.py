

import numpy as np

A = np.array([
    [ 10, -2, -1, -1],
    [ -2, 12, -3, -1],
    [ -1, -3, 11, -2],
    [ -1, -1, -2,  9]
], dtype=float)

b = np.array([85, 110, 95, 70], dtype=float)
zonas = ["T1 (Producción)   ", "T2 (Almacenamiento)", "T3 (Empaque)       ", "T4 (Administrativa)"]
TOLERANCIA = 1e-6
MAX_ITER   = 50
n = len(b)

x_exacta = np.linalg.solve(A, b)

SEP  = "=" * 72
SEP2 = "-" * 72

def encabezado(titulo):
    print(f"\n{SEP}\n  {titulo}\n{SEP}")

def tabla_iter_header():
    print(f"\n  {'k':>4}  {'T1 (°C)':>12}  {'T2 (°C)':>12}  {'T3 (°C)':>12}  {'T4 (°C)':>12}  {'‖e‖∞':>12}")
    print(f"  {SEP2}")

def tabla_iter_row(k, x, error):
    vals = "  ".join(f"{v:12.6f}" for v in x)
    print(f"  {k:>4}  {vals}  {error:12.2e}")

def resumen_final(metodo, x_final, n_iter, error_final):
    print(f"\n  {'─'*68}\n  RESULTADO FINAL — {metodo}\n  {'─'*68}")
    for z, v, ex in zip(zonas, x_final, x_exacta):
        print(f"  {z}:  calculado = {v:10.6f} °C   exacto = {ex:10.6f} °C   |e| = {abs(v-ex):.2e}")
    print(f"\n  Iteraciones:  {n_iter}\n  Error máximo: {error_final:.4e}")


def gauss_seidel(A, b, tol=TOLERANCIA, max_iter=MAX_ITER):
    """
    x_i^{k+1} = (b_i - Σ_{j<i} a_ij·x_j^{k+1} - Σ_{j>i} a_ij·x_j^k) / a_ii
    """
    encabezado("MÉTODO 1 — GAUSS-SEIDEL")
    print(f"\n  T1^(k+1) = ( 85 + 2·T2^(k)   +  T3^(k)   +  T4^(k)  ) / 10")
    print(f"  T2^(k+1) = (110 + 2·T1^(k+1) + 3·T3^(k)  +  T4^(k)  ) / 12")
    print(f"  T3^(k+1) = ( 95 +  T1^(k+1)  + 3·T2^(k+1)+  2·T4^(k)) / 11")
    print(f"  T4^(k+1) = ( 70 +  T1^(k+1)  +  T2^(k+1) + 2·T3^(k+1)) / 9")

    x = np.zeros(n)
    historial = []
    tabla_iter_header()
    tabla_iter_row(0, x, np.max(np.abs(x - x_exacta)))

    for k in range(1, max_iter + 1):
        x_prev = x.copy()
        for i in range(n):
            suma = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - suma) / A[i][i]
        error = np.max(np.abs(x - x_prev))
        historial.append((k, x.copy(), error))
        tabla_iter_row(k, x, error)
        if error < tol:
            resumen_final("GAUSS-SEIDEL", x, k, error)
            return x, k, historial

    resumen_final("GAUSS-SEIDEL (no convergió)", x, max_iter, error)
    return x, max_iter, historial


def sor(A, b, omega=1.25, tol=TOLERANCIA, max_iter=MAX_ITER):
    """
    x_i^{k+1} = (1-ω)·x_i^k + (ω/a_ii)·(b_i - Σ_{j≠i} a_ij·x_j)
    ω=1 → Gauss-Seidel;  1<ω<2 → sobrerelajación
    """
    encabezado(f"MÉTODO 2 — SOR  (ω = {omega})")
    print(f"\n  Ti^(k+1) = (1-ω)·Ti^(k) + ω·GS_Ti^(k+1)   [ω={omega} → sobrerelajación]")

    x = np.zeros(n)
    historial = []
    tabla_iter_header()
    tabla_iter_row(0, x, np.max(np.abs(x - x_exacta)))

    for k in range(1, max_iter + 1):
        x_prev = x.copy()
        for i in range(n):
            gs_val = (b[i] - sum(A[i][j] * x[j] for j in range(n) if j != i)) / A[i][i]
            x[i] = (1 - omega) * x_prev[i] + omega * gs_val
        error = np.max(np.abs(x - x_prev))
        historial.append((k, x.copy(), error))
        tabla_iter_row(k, x, error)
        if error < tol:
            resumen_final(f"SOR (ω={omega})", x, k, error)
            return x, k, historial

    resumen_final(f"SOR (ω={omega}, no convergió)", x, max_iter, error)
    return x, max_iter, historial


def gradiente_conjugado(A, b, tol=TOLERANCIA, max_iter=None):
    """
    α_k = (r_k·r_k) / (p_k·A·p_k)
    x_{k+1} = x_k + α_k·p_k
    r_{k+1} = r_k - α_k·A·p_k
    β_k     = (r_{k+1}·r_{k+1}) / (r_k·r_k)
    p_{k+1} = r_{k+1} + β_k·p_k
    Converge en exactamente n pasos para matrices SPD.
    """
    if max_iter is None:
        max_iter = n

    encabezado("MÉTODO 3 — GRADIENTE CONJUGADO (CG)")
    eigenvalues = np.linalg.eigvalsh(A)
    print(f"\n  Simétrica: {np.allclose(A, A.T)}  |  "
          f"Def. positiva: {np.all(eigenvalues > 0)}  |  "
          f"κ(A) = {np.linalg.cond(A):.4f}")

    x = np.zeros(n)
    r = b - A @ x
    p = r.copy()
    rTr = r @ r

    print(f"\n  r₀ = {r}   ‖r₀‖ = {np.sqrt(rTr):.4f}")
    print(f"\n  {'k':>3}  {'α_k':>10}  {'β_k':>10}  {'‖r_k‖':>12}  {'‖e‖∞':>12}")
    print(f"  {'─'*60}")

    for k in range(max_iter):
        Ap      = A @ p
        alpha   = rTr / (p @ Ap)
        x_new   = x + alpha * p
        r_new   = r - alpha * Ap
        rTr_new = r_new @ r_new
        beta    = rTr_new / rTr if rTr > 1e-30 else 0.0
        norm_r  = np.sqrt(rTr_new)
        error   = np.max(np.abs(x_new - x_exacta))

        print(f"  {k+1:>3}  {alpha:>10.6f}  {beta:>10.6f}  {norm_r:>12.4e}  {error:>12.4e}")
        print(f"       x_{k+1} = [{', '.join(f'{v:.6f}' for v in x_new)}]")

        x, r, rTr, p = x_new, r_new, rTr_new, r_new + beta * p

        if norm_r < tol:
            break

    resumen_final("GRADIENTE CONJUGADO", x, k+1, np.max(np.abs(x - x_exacta)))
    return x, k+1, []


def tabla_comparativa(resultados):
    encabezado("TABLA COMPARATIVA DE RESULTADOS")
    print(f"\n  {'Método':<28}  {'Iter':>5}  {'T1':>9}  {'T2':>9}  {'T3':>9}  {'T4':>9}  {'‖e‖∞':>10}")
    print(f"  {'─'*68}")
    for nombre, x_f, iters in resultados:
        err  = np.max(np.abs(x_f - x_exacta))
        vals = "  ".join(f"{v:9.4f}" for v in x_f)
        print(f"  {nombre:<28}  {iters:>5}  {vals}  {err:>10.2e}")
    print(f"  {'Solución exacta':<28}  {'—':>5}  " +
          "  ".join(f"{v:9.4f}" for v in x_exacta) + f"  {'0':>10}")
    print(f"  {'─'*68}")
    min_iter = min(r[2] for r in resultados)
    print(f"\n  Eficiencia relativa (referencia = CG):")
    for nombre, _, iters in resultados:
        print(f"    {nombre:<28}: {iters:>3} iter  ({iters/min_iter:.2f}×)")


def verificar_sistema():
    encabezado("SISTEMA Y PROPIEDADES DE LA MATRIZ A")
    print(f"\n  A = {A}\n  b = {b}")
    print(f"\n  Diagonal dominante:")
    for i in range(n):
        d = abs(A[i][i]); s = sum(abs(A[i][j]) for j in range(n) if j!=i)
        print(f"    Fila {i+1}: |{A[i][i]}| = {d} > {s}  {'✓' if d>s else '✗'}")
    residuo = A @ x_exacta - b
    print(f"\n  Solución exacta: {x_exacta}")
    print(f"  Residuo A·x*-b: ‖r‖ = {np.linalg.norm(residuo):.2e}")


if __name__ == "__main__":
    print(f"\n{'█'*72}")
    print(f"  TAREA 3 — MÉTODOS ITERATIVOS  |  Climatización Industrial (4 zonas)")
    print(f"  Joshua Erick Cossio Gallegos  |  C.I. 12544895  |  UMSA")
    print(f"{'█'*72}")

    verificar_sistema()

    x_gs,  k_gs,  _ = gauss_seidel(A, b)
    x_sor, k_sor, _ = sor(A, b, omega=1.25)
    x_cg,  k_cg,  _ = gradiente_conjugado(A, b)

    tabla_comparativa([
        ("Gauss-Seidel",        x_gs,  k_gs),
        ("SOR (ω = 1.25)",      x_sor, k_sor),
        ("Gradiente Conjugado", x_cg,  k_cg),
    ])

    print(f"\n{'█'*72}\n")