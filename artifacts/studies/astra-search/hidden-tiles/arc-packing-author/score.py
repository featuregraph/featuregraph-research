"""Exact-match scoring of one submitted grid per test input."""
import json
from pathlib import Path
import sys


def rectangular_integer_grid(grid, expected):
    return (type(grid) is list and len(grid) == len(expected)
            and all(type(row) is list and len(row) == len(correct)
                    and all(type(cell) is int and 0 <= cell <= 9 for cell in row)
                    for row, correct in zip(grid, expected)))


def score(predictions, answers):
    if type(predictions) is not list or len(predictions) != len(answers):
        return {"task_exact_match": False, "error": "Wrong number of predicted grids."}
    tests = []
    for index, (predicted, expected) in enumerate(zip(predictions, answers), 1):
        if not rectangular_integer_grid(predicted, expected):
            tests.append({"test": index, "exact_match": False, "error": "Invalid grid."})
            continue
        differences = [
            {"row": r, "column": c, "predicted": actual, "expected": correct}
            for r, (row, expected_row) in enumerate(zip(predicted, expected), 1)
            for c, (actual, correct) in enumerate(zip(row, expected_row), 1)
            if actual != correct
        ]
        tests.append({"test": index, "exact_match": not differences,
                      "incorrect_cells": len(differences), "differences": differences})
    return {"task_exact_match": all(test["exact_match"] for test in tests),
            "matched_test_grids": sum(test["exact_match"] for test in tests), "tests": tests}


if __name__ == "__main__":
    predictions, answers = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
    print(json.dumps(score(predictions, answers), indent=2))
