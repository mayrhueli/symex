from __future__ import annotations

# Complexity level descriptions for the (1+1)-ES refinement loop.
COMPLEXITY_DESCRIPTIONS: dict[int, str] = {
    0: "one sentence describing the overall trend (which features drive the output up or down)",
    1: "feature directions — for each active feature state whether increasing it raises or lowers the output",
    2: "magnitudes and relative importance — quantify how much each feature contributes relative to the others",
    3: "interactions and non-linearities — describe any multiplicative interactions, quadratic or sinusoidal terms",
    4: "full term-by-term analysis — explain every term of the equation separately, then give a holistic interpretation",
}


def build_domain_explainer_prompt(
    expr_str: str,
    feature_names: list[str],
    domain_context: str,
    complexity_level: int,
) -> str:
    level_desc = COMPLEXITY_DESCRIPTIONS.get(
        complexity_level,
        COMPLEXITY_DESCRIPTIONS[4],
    )
    features_listed = ", ".join(feature_names)
    return (
        f"Domain context:\n{domain_context.strip()}\n\n"
        f"Features available: {features_listed}\n\n"
        f"Symbolic equation discovered by symbolic regression:\n"
        f"  {expr_str}\n\n"
        f"Task: Write a natural-language explanation at complexity level {complexity_level} "
        f"(c{complexity_level}): {level_desc}.\n\n"
        "Requirements:\n"
        "- Use domain-appropriate language.\n"
        "- Do NOT include LaTeX or markdown formatting.\n"
        "- Do NOT speculate beyond what the equation states.\n"
        "- Your explanation must be precise enough that a reader could reconstruct "
        "the mathematical relationship from it.\n"
        "- Output plain prose only.\n"
    )


def build_validator_prompt(
    expr_str: str,
    explanation: str,
    feature_names: list[str],
) -> str:
    features_listed = ", ".join(feature_names)
    return (
        f"Original symbolic equation:\n  {expr_str}\n\n"
        f"Features: {features_listed}\n\n"
        f"Natural-language explanation to validate:\n{explanation.strip()}\n\n"
        "Task: Extract the mathematical relationship described in the explanation "
        "and express it as a SymPy-compatible Python expression using the feature "
        "names listed above as variable names.\n\n"
        "Rules:\n"
        "- Output ONLY the expression string, nothing else.\n"
        "- Use Python/SymPy syntax (**, *, +, -, /, sin(), cos(), sqrt(), exp(), log()).\n"
        "- Use the exact feature names as variable names (e.g. bmi, age, x0).\n"
        "- If the explanation is too vague to extract a precise expression, "
        "output: EXTRACTION_FAILED\n"
    )


def build_validator_correction_prompt(
    expr_str: str,
    explanation: str,
    extracted_expr_str: str,
    issue: str,
) -> str:
    return (
        f"Original symbolic equation:\n  {expr_str}\n\n"
        f"Natural-language explanation:\n{explanation.strip()}\n\n"
        f"Your previous extraction:\n  {extracted_expr_str}\n\n"
        f"Problem with the extraction:\n{issue}\n\n"
        "Task: Correct your extracted expression. "
        "Output ONLY the corrected SymPy-compatible expression string, nothing else.\n"
        "If you cannot correct it, output: EXTRACTION_FAILED\n"
    )
