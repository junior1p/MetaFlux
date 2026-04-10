"""Debug linprog with S*v=0."""
import numpy as np
from scipy.optimize import linprog

S = np.array([[-1, 0, -1],
              [ 1, -1, -0.5]])
c = [0, 0, -1.0]  # minimize -v3

result = linprog(c, A_eq=S, b_eq=np.zeros(2), bounds=[(0,10),(0,10),(0,10)], method="highs")
print(f"FBA-style: status={result.status} ({'optimal' if result.status==0 else 'other'})")
print(f"  x = {result.x}")
print(f"  fun = {result.fun}")
print(f"  message = {result.message}")

# Try with different bounds
result2 = linprog(c, A_eq=S, b_eq=np.zeros(2), bounds=[(0,100),(0,100),(0,100)], method="highs")
print(f"\nWith 100 bounds: status={result2.status}, x={result2.x}, fun={result2.fun:.4f}")

# Try with no upper bounds
result3 = linprog(c, A_eq=S, b_eq=np.zeros(2), bounds=[(0,None),(0,None),(0,None)], method="highs")
print(f"\nNo ub: status={result3.status}, x={result3.x}, fun={result3.fun:.4f}")

# Try simplex method
try:
    result4 = linprog(c, A_eq=S, b_eq=np.zeros(2), bounds=[(0,10),(0,10),(0,10)], method="revised simplex")
    print(f"\nRevised simplex: status={result4.status}, x={result4.x}, fun={result4.fun:.4f}")
except Exception as e:
    print(f"\nRevised simplex failed: {e}")

# Try with dict bounds
result5 = linprog(c, A_eq=S, b_eq=np.zeros(2), bounds=[(0,10)]*3, method="highs")
print(f"\nList bounds: status={result5.status}, x={result5.x}, fun={result5.fun:.4f}")

# Check if HiGHS is actually being used
import scipy.sparse as sp
print(f"\nS matrix shape: {S.shape}, dtype: {S.dtype}")
print(f"S:\n{S}")

# Try with explicit equality constraints as separate rows
A_eq = S
b_eq = np.zeros(2)
print(f"\nA_eq shape: {A_eq.shape}, b_eq shape: {b_eq.shape}")
print(f"np.zeros(2) = {b_eq}")

# Try calling linprog with verbose output
import sys
result6 = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=[(0,10)]*3, method="highs",
                  options={"disp": True, "time_limit": 10})
print(f"\nVerbose: status={result6.status}, x={result6.x}, fun={result6.fun:.4f}")
