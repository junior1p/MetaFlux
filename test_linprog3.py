"""Debug linprog with S*v=0 - find the exact issue."""
import numpy as np
from scipy.optimize import linprog

# The S matrix rows are linearly dependent!
S = np.array([[-1, 0, -1],
              [ 1, -1, -0.5]])
print(f"S shape: {S.shape}")
print(f"Row 0: {S[0]}")
print(f"Row 1: {S[1]}")
print(f"Row 1 + Row 0 = {S[1] + S[0]}")
print(f"Row 1 is NOT a multiple of Row 0")

# But let's check rank
print(f"\nMatrix rank: {np.linalg.matrix_rank(S)}")
print(f"Number of rows: {S.shape[0]}")

# The issue: S has 2 rows but they might be "redundant" in another sense
# Let's try a different S that's clearly not redundant
S2 = np.array([[-1, 0, -1],
               [ 0, 1,  0.5]])  # different row 2
c = [0, 0, -1.0]
result = linprog(c, A_eq=S2, b_eq=np.zeros(2), bounds=[(0,10),(0,10),(0,10)], method="highs")
print(f"\nNon-dependent S: status={result.status}, x={result.x}, fun={result.fun:.4f}")

# Now try with the original but force no presolve
# Actually, let's try integrating out a variable manually
# From eq1: v1 = v3. Substitute into eq2: v3 - v2 - 0.5*v3 = 0 => v2 = 0.5*v3
# So we can eliminate v1 and v2, leaving only v3
# Maximize v3 s.t. 0 <= v3 <= 10
c3 = [-1.0]
bounds3 = [(0, 10)]
result3 = linprog(c3, bounds=bounds3, method="highs")
print(f"\nEliminated vars: status={result3.status}, v3={result3.x[0]:.4f}, fun={result3.fun:.4f}")
# Expected: v3=10, fun=-10

# Try a different approach: just use the A_eq as-is but with b_eq
# Maybe HiGHS doesn't like that both rows of S have nonzero entries in col 2?
# Or maybe the issue is numerical (0.5 vs 1.0)?
S3 = np.array([[-1, 0, -1],
               [ 1, -1, -1]])  # change -0.5 to -1
result4 = linprog(c, A_eq=S3, b_eq=np.zeros(2), bounds=[(0,10),(0,10),(0,10)], method="highs")
print(f"\nWith -1: status={result4.status}, x={result4.x}, fun={result4.fun:.4f}")
# With -1 instead of -0.5: v1=v3, v1-v2-v3=0 => v1=v3, v2=0 => optimum at v3=10

# Try with explicit int32 vs float64
S_f64 = S.astype(np.float64)
result5 = linprog(c, A_eq=S_f64, b_eq=np.zeros(2), bounds=[(0,10)]*3, method="highs")
print(f"\nFloat64: status={result5.status}, x={result5.x}, fun={result5.fun:.4f}")

# What if we negate one row?
S6 = np.array([[-1, 0, -1],
               [-1, 1, 0.5]])  # negate row 1
result6 = linprog(c, A_eq=S6, b_eq=np.zeros(2), bounds=[(0,10)]*3, method="highs")
print(f"\nNegated row 1: status={result6.status}, x={result6.x}, fun={result6.fun:.4f}")

# What if we just use bounds instead of A_eq for the substitution?
# Let me try: use only the first equation and put v2 <= 0.5*v3 via bounds
# Actually that doesn't work because bounds are constants not expressions
# Let's try a different LP formulation altogether
print("\n--- Alternative LP formulation ---")
# Maximize v3 s.t. v1 - v3 = 0 (eq1), v2 - 0.5*v3 = 0 (eq2 via penalty?)
# No, let's use: Maximize v3 s.t. v1 = v3, v2 = 0.5*v3
# This is equivalent to saying v2 = 0.5*v3 and v1 = v3
# With bounds 0 <= v3 <= 10, the optimum is v3 = 10
# Let's verify with a direct formulation:
# Maximize v3
# v1 - v3 = 0
# v2 - 0.5*v3 = 0
# 0 <= v1,v2,v3 <= 10
# This is a simple LP with solution v3=10
S7 = np.array([[1, 0, -1],   # v1 - v3 = 0
               [0, 1, -0.5]])  # v2 - 0.5*v3 = 0
result7 = linprog([0, 0, -1], A_eq=S7, b_eq=np.zeros(2), bounds=[(0,10)]*3, method="highs")
print(f"v1-v3=0 formulation: status={result7.status}, x={result7.x}, fun={result7.fun:.4f}")
