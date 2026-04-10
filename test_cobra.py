"""Test E. coli core model with COBRApy to compare."""
import sys

try:
    import cobra
    print(f"COBRApy version: {cobra.__version__}")
    model = cobra.io.load_model("textbook")
    solution = model.optimize()
    print(f"COBRApy textbook growth: {solution.objective_value:.4f}")
except ImportError:
    print("COBRApy not available")
except Exception as e:
    print(f"COBRApy error: {e}")
