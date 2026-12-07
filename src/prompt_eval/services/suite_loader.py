"""YAML evaluation suite loader, validator, and `{{var}}` template renderer."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from prompt_eval.models import EvalSuite

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_.-]+)\s*\}\}")


class SuiteValidationError(ValueError):
    """Raised when an evaluation suite YAML file fails schema or template validation."""


def _lookup_variable(variables: dict[str, Any], key: str) -> tuple[bool, Any]:
    """Resolve flat or dotted variable names against a mapping."""
    if key in variables:
        return True, variables[key]

    current: Any = variables
    for part in key.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def extract_template_variables(template: str) -> list[str]:
    """Return unique `{{var}}` placeholder names in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _PLACEHOLDER_RE.finditer(template):
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def render_template(
    template: str,
    variables: dict[str, Any],
    *,
    strict: bool = True,
) -> str:
    """Substitute `{{var}}` placeholders in `template` using `variables`."""
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        found, val = _lookup_variable(variables, key)
        if not found:
            missing.append(key)
            return match.group(0)
        if val is None:
            return ""
        return str(val)

    rendered = _PLACEHOLDER_RE.sub(_replace, template)
    if strict and missing:
        unique_missing = ", ".join(dict.fromkeys(missing))
        raise SuiteValidationError(f"Missing template variable(s): {unique_missing}")
    return rendered


def parse_suite_yaml(raw_yaml: str) -> EvalSuite:
    """Parse and validate an evaluation suite from raw YAML text."""
    try:
        data = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        raise SuiteValidationError(f"Invalid YAML syntax: {exc}") from exc

    if not isinstance(data, dict):
        raise SuiteValidationError("Suite YAML root must be a mapping/object.")

    try:
        suite = EvalSuite.model_validate(data)
    except ValidationError as exc:
        raise SuiteValidationError(f"Suite schema validation failed: {exc}") from exc

    if not suite.cases:
        raise SuiteValidationError("Evaluation suite must contain at least one case.")

    if not suite.prompt_template.strip():
        raise SuiteValidationError("Evaluation suite `prompt_template` must not be empty.")

    seen_ids: set[str] = set()
    required_vars = extract_template_variables(suite.prompt_template)
    if suite.system_prompt:
        for var_name in extract_template_variables(suite.system_prompt):
            if var_name not in required_vars:
                required_vars.append(var_name)

    for case in suite.cases:
        if case.id in seen_ids:
            raise SuiteValidationError(f"Duplicate case id detected: '{case.id}'")
        seen_ids.add(case.id)

        missing_for_case = [
            var_name
            for var_name in required_vars
            if not _lookup_variable(case.variables, var_name)[0]
        ]
        if missing_for_case:
            raise SuiteValidationError(
                f"Case '{case.id}' missing required template variable(s): "
                f"{', '.join(missing_for_case)}"
            )

    seen_providers: set[str] = set()
    for provider in suite.providers:
        if provider.name in seen_providers:
            raise SuiteValidationError(f"Duplicate provider name detected: '{provider.name}'")
        seen_providers.add(provider.name)

    return suite


def load_suite(path: Path | str) -> EvalSuite:
    """Load, parse, and validate an evaluation suite YAML file from disk."""
    suite_path = Path(path)
    if not suite_path.exists():
        raise SuiteValidationError(f"Suite file not found: {suite_path}")
    if not suite_path.is_file():
        raise SuiteValidationError(f"Suite path is not a file: {suite_path}")

    raw_yaml = suite_path.read_text(encoding="utf-8")
    return parse_suite_yaml(raw_yaml)
