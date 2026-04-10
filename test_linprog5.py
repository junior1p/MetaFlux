"""Deep debug of linprog issue."""
import numpy as np
from scipy.optimize import linprog

# The problematic S
S = np.array([
    [ 1,  0, -1],   # A: v1 - v3 = 0
    [ 1, -1, -1],   # B: v1 - v2 - v3 = 0
])

# Check constraint numerically
def check_constraints(x, S, name=""):
    residual = S @ x
    print(f"  {name} x={x} -> Sx={residual}")

check_constraints(np.array([10., 0., 10.]), S, "v1=10,v2=0,v3=10")
check_constraints(np.array([0., 0., 0.]), S, "zeros")
check_constraints(np.array([1., 0., 1.]), S, "v1=v3=1")

# Use minimize formulation
c = [0, 0, -1.0]  # minimize -v3 = maximize v3

print("\nDirect linprog call:")
result = linprog(c, A_eq=S, b_eq=np.zeros(2),
                 bounds=[(0,10)]*3, method="highs",
                 options={"disp": False})
print(f"  status={result.status}, x={result.x}, fun={result.fun}")
print(f"  message: {result.message}")

# Try scipy.optimize.milp (mixed integer LP) - maybe linprog has issues
try:
    from scipy.optimize import milp, LinearConstraint, Bounds
    constraints = LinearConstraint(S, lb=np.zeros(2), ub=np.zeros(2))
    bounds = Bounds(lb=[0,0,0], ub=[10,10,10])
    result_milp = milp(c, constraints=constraints, bounds=bounds, integrality=0)
    print(f"\nmilp: status={result_milp.status}, x={result_milp.x}, fun={result_milp.fun}")
except Exception as e:
    print(f"\nmilp failed: {e}")

# Try with different b_eq values
print("\nWith b_eq = [0, 0]:")
result0 = linprog(c, A_eq=S, b_eq=np.zeros(2), bounds=[(0,10)]*3, method="highs")
print(f"  x={result0.x}")

print("\nWith b_eq = [0.0, 0.0]:")
result0f = linprog(c, A_eq=S, b_eq=np.array([0.0, 0.0]), bounds=[(0,10)]*3, method="highs")
print(f"  x={result0f.x}")

# What if b_eq has tiny nonzeros due to float precision?
result_eps = linprog(c, A_eq=S, b_eq=np.array([1e-12, -1e-12]), bounds=[(0,10)]*3, method="highs")
print(f"\nWith tiny b_eq: x={result_eps.x}")

# What if we use method="highs-ds"?
for meth in ["highs", "highs-ds", "highs-ipm"]:
    try:
        r = linprog(c, A_eq=S, b_eq=np.zeros(2), bounds=[(0,10)]*3, method=meth)
        print(f"{meth}: x={r.x}, fun={r.fun:.4f}, status={r.status}")
    except Exception as e:
        print(f"{meth}: ERROR - {e}")

# What if we use bounds=None and separately set A_ub?
# No, that won't enforce v>=0.
# Try with explicit variable sense
print("\n--- Testing with cvxopt ---")
try:
    import cvxopt
    # CVXOPT formulation
    G = np.array([[-1,0,0],[0,-1,0],[0,0,-1]])  # -v <= 0 => v >= 0
    h = np.array([0., 0., 0.])
    A = S
    b = np.zeros(2)
    c_cvx = np.array([0., 0., -1.])
    cvxopt.solvers.options['show_progress'] = False
    res = cvxopt.solvers.lp(c_cvx, G, h, A, b)
    if res:
        print(f"CVXOPT: x={res['x']}, fun={res['primal objective']:.4f}")
except Exception as e:
    print(f"CVXOPT not available: {e}")
