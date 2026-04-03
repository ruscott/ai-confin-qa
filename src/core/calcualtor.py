# src/core/calculator.py

from typing import Any, Dict


class ExpressionCalculator:
    def __init__(self) -> None:
        self.ops = {
            "subtract": lambda a, b: a - b,
            "divide": lambda a, b: a / b,
            "multiply": lambda a, b: a * b,
            "add": lambda a, b: a + b,
            "percentage_change": lambda a, b: (a - b) / b * 100,
        }

    def evaluate(self, expr: Any) -> float:
        if isinstance(expr, (int, float)):
            return float(expr)

        if not isinstance(expr, dict):
            raise ValueError(f"Invalid expr node: {expr}")

        op = expr.get("op")
        if op not in self.ops:
            raise ValueError(f"Unknown operation: {op}")

        left = self.evaluate(expr["left"])
        right = self.evaluate(expr["right"])

        return self.ops[op](left, right)