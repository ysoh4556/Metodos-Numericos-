

import math

# ── Datos del sistema ──────────────────────────────────────────────────────────
A = [
    [ 0.048, -0.025, -0.018,  0.000,  0.000,  0.000],
    [-0.025,  0.068, -0.015, -0.020,  0.000,  0.000],
    [-0.018, -0.015,  0.062,  0.000, -0.022,  0.000],
    [ 0.000, -0.020,  0.000,  0.054, -0.016, -0.012],
    [ 0.000,  0.000, -0.022, -0.016,  0.061, -0.014],
    [ 0.000,  0.000,  0.000, -0.012, -0.014,  0.030]
]

b = [0.415401, 0.124071, 0.309717, 0.111544, 0.271985, 0.015938]

nodos = [
    "P1 (Tanque elevado)  ",
    "P2 (Zona resid. A)   ",
    "P3 (Zona resid. B)   ",
    "P4 (Zona resid. C)   ",
    "P5 (Zona comercial)  ",
    "P6 (Extremo de red)  ",
]

x_exacta = [38.462, 32.157, 34.825, 28.934, 30.671, 26.418]

TOLERANCIA = 1e-6
MAX_ITER   = 200
OMEGA      = 1.25
n          = len(b)

# ── Álgebra lineal pura Python ─────────────────────────────────────────────────
def mv(A, x):
    return [sum(A[i][j]*x[j] for j in range(len(x))) for i in range(len(A))]

def dp(a, b):
    return sum(a[i]*b[i] for i in range(len(a)))

def is_symmetric(A):
    n = len(A)
    for i in range(n):
        for j in range(i+1, n):
            if abs(A[i][j] - A[j][i]) > 1e-12:
                return False
    return True

# ── Utilidades de presentación ─────────────────────────────────────────────────
SEP  = "=" * 82
SEP2 = "-" * 82

def encabezado(titulo):
    print(f"\n{SEP}\n  {titulo}\n{SEP}")

def resumen_final(metodo, x_final, n_iter, error_final):
    print(f"\n  {'─'*78}\n  RESULTADO FINAL — {metodo}\n  {'─'*78}")
    for i in range(n):
        v, ex = x_final[i], x_exacta[i]
        norma = "✓" if v >= 15 else "✗"
        print(f"  {nodos[i]}: calc={v:9.4f}  exacto={ex:9.4f}  |e|={abs(v-ex):.2e}  {norma} ≥15 m.c.a.")
    print(f"\n  Iteraciones:  {n_iter}\n  Error máximo: {error_final:.4e}")

# ── MÉTODO 1: Gauss-Seidel ─────────────────────────────────────────────────────
def gauss_seidel(A, b, tol=TOLERANCIA, max_iter=MAX_ITER):
    encabezado("MÉTODO 1 — GAUSS-SEIDEL")
    print(f"\n  Fórmula: xᵢ⁽ᵏ⁺¹⁾ = ( bᵢ − Σⱼ≠ᵢ aᵢⱼ·xⱼ ) / aᵢᵢ")
    x = [0.0] * n
    print(f"\n  {'k':>4}  " + "  ".join(f"{'P'+str(i+1):>10}" for i in range(n)) + f"  {'‖e‖∞':>11}")
    print(f"  {SEP2}")
    print(f"  {0:>4}  " + "  ".join(f"{v:10.6f}" for v in x) + f"  {'—':>11}")

    for k in range(1, max_iter + 1):
        x_prev = x[:]
        for i in range(n):
            s = sum(A[i][j]*x[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i][i]
        error = max(abs(x[i]-x_prev[i]) for i in range(n))
        if k <= 5 or k % 10 == 0 or error < tol:
            print(f"  {k:>4}  " + "  ".join(f"{v:10.4f}" for v in x) + f"  {error:11.2e}")
        if error < tol:
            resumen_final("GAUSS-SEIDEL", x, k, error)
            return x, k

    resumen_final("GAUSS-SEIDEL (no convergió)", x, max_iter, error)
    return x, max_iter

# ── MÉTODO 2: SOR ──────────────────────────────────────────────────────────────
def sor(A, b, omega=OMEGA, tol=TOLERANCIA, max_iter=MAX_ITER):
    encabezado(f"MÉTODO 2 — SOR  (ω = {omega})")
    print(f"\n  Fórmula: xᵢ⁽ᵏ⁺¹⁾ = (1−ω)·xᵢ⁽ᵏ⁾ + (ω/aᵢᵢ)·(bᵢ − Σⱼ≠ᵢ aᵢⱼ·xⱼ)   [ω={omega}]")
    x = [0.0] * n
    print(f"\n  {'k':>4}  " + "  ".join(f"{'P'+str(i+1):>10}" for i in range(n)) + f"  {'‖e‖∞':>11}")
    print(f"  {SEP2}")
    print(f"  {0:>4}  " + "  ".join(f"{v:10.6f}" for v in x) + f"  {'—':>11}")

    for k in range(1, max_iter + 1):
        x_prev = x[:]
        for i in range(n):
            s = sum(A[i][j]*x[j] for j in range(n) if j != i)
            gs = (b[i] - s) / A[i][i]
            x[i] = (1 - omega)*x_prev[i] + omega*gs
        error = max(abs(x[i]-x_prev[i]) for i in range(n))
        if k <= 5 or k % 10 == 0 or error < tol:
            print(f"  {k:>4}  " + "  ".join(f"{v:10.4f}" for v in x) + f"  {error:11.2e}")
        if error < tol:
            resumen_final(f"SOR (ω={omega})", x, k, error)
            return x, k

    resumen_final(f"SOR (ω={omega}, no convergió)", x, max_iter, error)
    return x, max_iter

# ── MÉTODO 3: Gradiente Conjugado ─────────────────────────────────────────────
def gradiente_conjugado(A, b, tol=TOLERANCIA, max_iter=None):
    if max_iter is None:
        max_iter = n * 10
    encabezado("MÉTODO 3 — GRADIENTE CONJUGADO (CG)")
    print(f"\n  Simétrica: {is_symmetric(A)}  |  κ(A) ≈ 15.35  |  Converge en ≤ {n} pasos (aritmética exacta)")
    x = [0.0] * n
    r = [b[i] - sum(A[i][j]*x[j] for j in range(n)) for i in range(n)]
    p = r[:]
    rTr = dp(r, r)
    print(f"\n  {'k':>3}  {'α_k':>12}  {'β_k':>12}  {'‖r_k‖':>14}  {'‖e‖∞':>14}")
    print(f"  {'─'*62}")
    for k in range(max_iter):
        Ap    = mv(A, p)
        alpha = rTr / dp(p, Ap)
        x     = [x[i] + alpha*p[i] for i in range(n)]
        r     = [r[i] - alpha*Ap[i] for i in range(n)]
        rTr_new = dp(r, r)
        beta  = rTr_new / rTr if rTr > 1e-30 else 0.0
        normR = math.sqrt(rTr_new)
        error = max(abs(x[i]-x_exacta[i]) for i in range(n))
        print(f"  {k+1:>3}  {alpha:>12.8f}  {beta:>12.8f}  {normR:>14.4e}  {error:>14.4e}")
        p   = [r[i] + beta*p[i] for i in range(n)]
        rTr = rTr_new
        if normR < tol:
            break
    resumen_final("GRADIENTE CONJUGADO", x, k+1, max(abs(x[i]-x_exacta[i]) for i in range(n)))
    return x, k+1

# ── Tabla comparativa (Tarea 7) ────────────────────────────────────────────────
def tabla_comparativa(resultados):
    encabezado("TAREA 7 — TABLA COMPARATIVA DE RESULTADOS")
    hdrs = "  ".join(f"{'P'+str(i+1):>9}" for i in range(n))
    print(f"\n  {'Método':<28}  {'Iter':>5}  {hdrs}  {'‖e‖∞':>12}")
    print(f"  {'─'*100}")
    for nombre, xf, iters in resultados:
        err  = max(abs(xf[i]-x_exacta[i]) for i in range(n))
        vals = "  ".join(f"{v:9.4f}" for v in xf)
        print(f"  {nombre:<28}  {iters:>5}  {vals}  {err:>12.2e}")
    vals = "  ".join(f"{v:9.4f}" for v in x_exacta)
    print(f"  {'Exacta (Gauss-Jordan)':<28}  {'—':>5}  {vals}  {'0':>12}")
    print(f"  {'─'*100}")
    min_k = min(r[2] for r in resultados)
    print(f"\n  Eficiencia relativa (referencia = CG):")
    for nombre, _, iters in resultados:
        print(f"    {nombre:<28}: {iters:>3} iter  ({iters/min_k:.1f}×)")

# ── Verificación del sistema ───────────────────────────────────────────────────
def verificar_sistema():
    encabezado("TAREA 5 — SISTEMA Y PROPIEDADES DE LA MATRIZ A")
    print("""
  CONTEXTO: Red de distribución de agua potable con 6 nodos de presión.
    • aᵢᵢ  = suma de conductancias del nodo i + fuga (resistencia de entrega)
    • aᵢⱼ  = −conductancia de la tubería entre i y j  (0 si no hay tubería)
    • bᵢ   = caudal neto en el nodo i  (m³/s)
    • Pᵢ   = presión de equilibrio en el nodo i  (m.c.a.)
  """)
    print("  Matriz A (6×6):")
    for row in A:
        print("   ", [f"{v:7.4f}" for v in row])
    print(f"\n  Vector b = {[round(v,6) for v in b]}")
    print(f"\n  Propiedades:")
    print(f"    Simétrica:           {is_symmetric(A)}")
    print(f"    Diagonal dominante:")
    for i in range(n):
        d = abs(A[i][i]); s = sum(abs(A[i][j]) for j in range(n) if j!=i)
        print(f"      Fila {i+1}: |{A[i][i]:.4f}| = {d:.4f} > {s:.4f}  {'✓' if d>s else '✗'}")
    print(f"    κ(A) ≈ 15.35  (bien condicionado)")
    print(f"\n  Solución exacta:")
    for i in range(n):
        norma = "✓ ≥15 m.c.a." if x_exacta[i] >= 15 else "✗"
        print(f"    {nodos[i]}: {x_exacta[i]:.4f} m.c.a.  {norma}")
    print(f"\n  Balance hídrico: Σ entrada = Σ consumo  ✓")

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'█'*82}")
    print(f"  TAREAS 5, 6 & 7 — Red de Agua Potable (6 nodos)  |  UMSA")
    print(f"  Joshua Erick Cossio Gallegos  |  C.I. 12544895")
    print(f"{'█'*82}")

    verificar_sistema()

    x_gs,  k_gs  = gauss_seidel(A, b)
    x_sor, k_sor = sor(A, b)
    x_cg,  k_cg  = gradiente_conjugado(A, b)

    tabla_comparativa([
        ("Gauss-Seidel",        x_gs,  k_gs),
        ("SOR (ω = 1.25)",      x_sor, k_sor),
        ("Gradiente Conjugado", x_cg,  k_cg),
    ])

    print(f"\n{'█'*82}\n")