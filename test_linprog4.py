"""Verify S sign convention."""
import numpy as np
from scipy.optimize import linprog

# Correct S: rows=metabolites, cols=reactions
# S[i,j] < 0 if metabolite i is consumed by reaction j (reactant)
# S[i,j] > 0 if metabolite i is produced by reaction j (product)
# v1: A -> B, v2: B -> C, v3: biomass: A + B -> biomass
# A: -v1 - v3 = 0  (consumed by v1 and v3)  => -v1 - v3 = 0
# B: +v1 - v2 - v3 = 0  (produced by v1, consumed by v2 and v3)  => v1 - v2 - v3 = 0
# C: +v2 = 0  (produced by v2)  => v2 = 0

S = np.array([
    [-1,  0, -1],   # A: -v1 - v3 = 0
    [ 1, -1, -1],   # B: v1 - v2 - v3 = 0
    [ 0,  1,  0],   # C: v2 = 0
])
c = [0, 0, -1.0]  # maximize v3

result = linprog(c, A_eq=S, b_eq=np.zeros(3), bounds=[(0,10)]*3, method="highs")
print(f"Correct signs: status={result.status}, x={result.x}, fun={result.fun:.4f}")
print(f"Expected: v1=10, v2=0, v3=10")

# Now check: what if C is not even in the model? (2 metabolites, 2 eqs)
# A: -v1 - v3 = 0  => v1 = -v3  => v1 = v3 = 0
# B: v1 - v2 - v3 = 0 => v1 = v2 + v3  => 0 = v2 + 0 => v2 = 0
# This gives v1=v2=v3=0
S2 = np.array([
    [-1,  0, -1],   # A
    [ 1, -1, -1],   # B
])
result2 = linprog(c, A_eq=S2, b_eq=np.zeros(2), bounds=[(0,10)]*3, method="highs")
print(f"\n2eq 3var: status={result2.status}, x={result2.x}, fun={result2.fun:.4f}")
# Still 0! Because v1 = -v3 from eq1, but v1>=0 and v3>=0 => both 0.

# The key insight: the stoichiometry must allow v1 and v3 to have the SAME sign
# for metabolite A. That means they must BOTH produce A or BOTH consume A.
# For the equation -v1 - v3 = 0 to allow v1>0 and v3>0:
# -v1 - v3 = 0 => v1 = -v3. Since v1>=0, v3<=0. But v3>=0, so v1=v3=0.
# For the equation +v1 + v3 = 0 to allow v1>0 and v3>0:
# v1 + v3 = 0 => both must be 0.
# So the issue is: two reactions both consuming the same metabolite gives no solution.

# The correct formulation: v1 produces A, v3 consumes A (biomass draws from pool)
# A: +v1 - v3 = 0  => v1 = v3  (both can be positive!)
S3 = np.array([
    [ 1,  0, -1],   # A: v1 - v3 = 0  (v1 produces, v3 consumes)
    [ 1, -1, -1],   # B: v1 - v2 - v3 = 0
])
result3 = linprog(c, A_eq=S3, b_eq=np.zeros(2), bounds=[(0,10)]*3, method="highs")
print(f"\nCorrect S: status={result3.status}, x={result3.x}, fun={result3.fun:.4f}")
print("Expected: v1=v3=10, v2=5")
