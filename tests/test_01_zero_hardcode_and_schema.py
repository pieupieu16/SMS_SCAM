#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CI Gate #1: Syntax, Schema Order, Externalized Config & Strict Zero-Hardcode Audit.
"""

import ast
import json
from pathlib import Path

from app.main import BASE_DIR, FeedbackRequest, OnlineRouteRequest, PredictRequest


def test_all_python_files_compile_cleanly():
    py_dirs = [BASE_DIR / "app", BASE_DIR / "scripts", BASE_DIR / "tests"]
    scanned = 0
    for d in py_dirs:
        if not d.exists():
            continue
        for py_file in d.glob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            ast.parse(source, filename=str(py_file))
            scanned += 1
    assert scanned >= 5, "Expected to scan at least 5 Python source files"


def test_zero_sensitive_hardcode_in_backend():
    main_py = (BASE_DIR / "app" / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_py)

    forbidden_identifiers = {
        "test_exact_lookup",
        "build_linear_student",
        "embed_from_target_prob",
        "_score_student",
        "KerasH5ResidualClassifier",
    }
    defined_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    assigned_names = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    all_symbols = defined_names | assigned_names
    leaked = forbidden_identifiers & all_symbols
    assert not leaked, f"Found forbidden surrogate/lookup symbols in app/main.py: {leaked}"

    # Ensure no hardcoded developer home path in executable statements (ignore docstrings/comments)
    string_literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    for lit in string_literals:
        assert "/home/quan/ccltai" not in lit, "Hardcoded machine path found in app/main.py"


def test_pydantic_models_field_order_and_instantiation():
    # Verify required fields come before optional/defaulted fields in AST
    main_py = (BASE_DIR / "app" / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_py)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
            isinstance(b, ast.Name) and b.id == "BaseModel" for b in node.bases
        ):
            seen_default = False
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    has_default = stmt.value is not None
                    if has_default:
                        seen_default = True
                    else:
                        assert not seen_default, (
                            f"Model {node.name}: required field '{stmt.target.id}' "
                            f"declared after field with default value!"
                        )

    p1 = PredictRequest(message="Kiem tra CI")
    p2 = OnlineRouteRequest(message="Kiem tra router")
    p3 = FeedbackRequest(message="Kiem tra feedback", true_label=1)
    assert p1.message == "Kiem tra CI"
    assert p2.strategy == "ab_split" and p2.traffic_split_a_pct == 50
    assert p3.true_label == 1 and p3.request_id is None


def test_external_domain_config_integrity():
    cfg_path = BASE_DIR / "config" / "domain_config.json"
    assert cfg_path.exists(), "Missing config/domain_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in (
        "official_bank_domains",
        "trusted_commercial_extra_domains",
        "major_brands_for_typosquat",
        "viet_compounds",
    ):
        assert key in cfg and isinstance(cfg[key], list) and len(cfg[key]) >= 10
