"""Minimal test of linprog."""
import numpy as np
from scipy.optimize import linprog

# Simple LP: maximize x s.t. x <= 10
c = [-1.0]  # minimize -x = maximize x
A_ub = [[1.0]]  # x <= 10
b_ub = [10.0]
bounds = [(0, None)]

result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
print(f"Simple LP: status={result.status}, x={result.x[0]:.4f}, fun={result.fun:.4f}")

# LP: maximize 2x + 3y s.t. x + y <= 10, x, y >= 0
c2 = [-2, -3]
A_ub2 = [[1, 1]]
b_ub2 = [10]
bounds2 = [(0, None), (0, None)]
result2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, bounds=bounds2, method="highs")
print(f"2-var LP: status={result2.status}, x={result2.x[0]:.4f}, y={result2.x[1]:.4f}, fun={result2.fun:.4f}")

# Now test with equality constraints: maximize x s.t. x = 5
c3 = [-1.0]
A_eq3 = [[1.0]]
b_eq3 = [5.0]
bounds3 = [(0, None)]
result3 = linprog(c3, A_eq=A_eq3, b_eq=b_eq3, bounds=bounds3, method="highs")
print(f"Eq LP: status={result3.status}, x={result3.x[0]:.4f}, fun={result3.fun:.4f}")

# Test with S*v = 0 type constraint
# maximize v3 s.t. -v1 - v3 = 0, v1 - v2 - 0.5*v3 = 0, v1,v2,v3 >= 0
# Substitute: v1 = v3, then v3 - v2 - 0.5*v3 = 0 => v2 = 0.5*v3
# With v3 <= 10, optimum at v3=10, v1=10, v2=5
S = np.array([[-1, 0, -1],
              [ 1, -1, -0.5]])
c4 = [0, 0, -1.0]  # minimize -v3
result4 = linprog(c4, A_eq=S, b_eq=np.zeros(2), bounds=[(0,10),(0,10),(0,10)], method="highs")
print(f"FBA-style: status={result4.status}, v1={result4.x[0]:.4f}, v2={result4.x[1]:.4f}, v3={result4.x[2]:.4f}, fun={result4.fun:.4f}")
print(f"Expected: v1=10, v2=5, v3=10, fun=-10")
