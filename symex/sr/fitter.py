from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import r2_score

from symex.sr.dataset_spec import DatasetSpec
from symex.sr.expression import SRResult, safe_sympify

SRBackend = Literal["pysr", "operon"]


def fit_sr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    spec: DatasetSpec,
    feature_names: list[str],
    seed: int = 0,
    n_iterations: int = 40,
    backend: SRBackend = "pysr",
) -> SRResult:
    """Unified entry point — dispatches to the chosen SR backend."""
    if backend == "pysr":
        return fit_pysr(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            spec=spec,
            feature_names=feature_names,
            seed=seed,
            n_iterations=n_iterations,
        )
    if backend == "operon":
        from symex.sr.operon_fitter import fit_operon
        return fit_operon(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            spec=spec,
            feature_names=feature_names,
            seed=seed,
            n_iterations=n_iterations * 25,  # operon counts generations differently
        )
    raise ValueError(f"Unknown SR backend: {backend!r}. Choose 'pysr' or 'operon'.")


def fit_pysr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    spec: DatasetSpec,
    feature_names: list[str],
    seed: int = 0,
    n_iterations: int = 40,
) -> SRResult:
    """
    Fit PySR on (X_train, y_train) using operator restrictions from spec,
    then select the best equation from the Pareto front via:
        score = r2_test - 0.005 * complexity
    Returns an SRResult with the selected expression.
    """
    from pysr import PySRRegressor

    model = PySRRegressor(
        binary_operators=spec.pysr_binary_ops,
        unary_operators=spec.pysr_unary_ops if spec.pysr_unary_ops else [],
        parsimony=spec.pysr_parsimony,
        maxsize=spec.pysr_maxsize,
        populations=spec.populations,
        niterations=n_iterations,
        random_state=seed,
        verbosity=0,
        parallelism="serial",  # avoids Julia threading conflicts in containers
        temp_equation_file=True,
        delete_tempfiles=True,
    )
    model.fit(X_train, y_train, variable_names=feature_names)

    equations = model.equations_
    if equations is None or len(equations) == 0:
        raise RuntimeError("PySR returned no equations.")

    best_score = float("-inf")
    best_row = None

    for _, row in equations.iterrows():
        y_pred = model.predict(X_test, index=row.name)
        if np.any(~np.isfinite(y_pred)):
            continue
        r2 = r2_score(y_test, y_pred)
        complexity = int(row["complexity"])
        score = r2 - 0.005 * complexity
        if score > best_score:
            best_score = score
            best_row = (row, r2, complexity)

    if best_row is None:
        raise RuntimeError("No finite-output equation found in Pareto front.")

    row, r2_test, complexity = best_row
    expr_str = str(row["sympy_format"])

    r2_train = r2_score(y_train, model.predict(X_train, index=row.name))

    sympy_expr = safe_sympify(expr_str, feature_names)
    if sympy_expr is None:
        # Fall back to raw string without alias resolution
        import sympy as sp
        sympy_expr = sp.sympify(expr_str)

    return SRResult(
        expression_str=expr_str,
        sympy_expr=sympy_expr,
        r2_train=r2_train,
        r2_test=r2_test,
        complexity=complexity,
        feature_names=feature_names,
    )


def load_dataset(spec: DatasetSpec, seed: int = 42):
    """
    Load or generate data according to spec.source.
    Returns (X, y, feature_names).
    """
    rng = np.random.default_rng(seed)

    if spec.source == "sklearn":
        return _load_sklearn(spec, rng)
    if spec.source == "synthetic":
        return _generate_synthetic(spec, rng)
    if spec.source == "openml":
        return _load_openml(spec, rng)
    if spec.source == "csv":
        return _load_csv(spec, rng)
    raise ValueError(f"Unknown source: {spec.source!r}. Choose from: sklearn, synthetic, openml, csv.")


def _subsample(X, y, n_samples: int | None, rng: np.random.Generator):
    if n_samples is not None and len(X) > n_samples:
        idx = rng.choice(len(X), size=n_samples, replace=False)
        return X[idx], y[idx]
    return X, y


def _load_csv(spec: DatasetSpec, rng: np.random.Generator):
    """Load a local CSV file.

    Drops group_column, time_column, and any drop_columns from the feature
    matrix. The target column is extracted separately. Subsamples if
    spec.n_samples is set.

    Raises FileNotFoundError with a clear message when the CSV is absent —
    this keeps CI green when the proprietary data file is not present.
    """
    import pandas as pd

    if not spec.csv_path:
        raise ValueError(f"Dataset '{spec.name}' has source='csv' but no csv_path set.")

    csv_path = spec.csv_path
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"CSV not found for dataset '{spec.name}': {csv_path}\n"
            "Place the data file at the declared path or update csv_path in the spec."
        )

    if spec.target_column not in df.columns:
        raise ValueError(
            f"target_column '{spec.target_column}' not found in {csv_path}. "
            f"Available columns: {list(df.columns)}"
        )

    # Columns to exclude from the feature matrix.
    exclude = {spec.target_column}
    if spec.group_column:
        exclude.add(spec.group_column)
    if spec.time_column:
        exclude.add(spec.time_column)
    for col in spec.drop_columns:
        exclude.add(col)

    feature_cols = [c for c in df.columns if c not in exclude]
    df_feats = df[feature_cols].select_dtypes(include=[np.number])
    feature_names = list(df_feats.columns)

    valid_mask = df_feats.notna().all(axis=1) & df[spec.target_column].notna()
    df_feats = df_feats[valid_mask]
    y_series = df[spec.target_column][valid_mask].astype(float)

    X = df_feats.to_numpy(dtype=float)
    y = y_series.to_numpy(dtype=float)

    X, y = _subsample(X, y, spec.n_samples, rng)
    return X, y, feature_names


def _load_sklearn(spec: DatasetSpec, rng: np.random.Generator):
    from sklearn import datasets

    loaders = {
        "diabetes": datasets.load_diabetes,
        "california_housing": datasets.fetch_california_housing,
        "friedman1": lambda: datasets.make_friedman1(
            n_samples=spec.n_samples, noise=spec.noise_std, random_state=int(rng.integers(1 << 31))
        ),
        "friedman2": lambda: datasets.make_friedman2(
            n_samples=spec.n_samples, noise=spec.noise_std, random_state=int(rng.integers(1 << 31))
        ),
    }
    name = spec.sklearn_dataset
    if name not in loaders:
        raise ValueError(f"Unknown sklearn dataset: {name}")

    result = loaders[name]()

    if isinstance(result, tuple):
        X, y = result
        feature_names = [f"x{i}" for i in range(X.shape[1])]
    else:
        bunch = result
        X = np.asarray(bunch.data)
        y = np.asarray(bunch.target)
        feature_names = list(bunch.feature_names)

    if spec.noise_std > 0 and not isinstance(result, tuple):
        y = y + rng.normal(0, spec.noise_std, size=y.shape)

    X, y = _subsample(X, y, spec.n_samples, rng)
    return X, y, feature_names


def _load_openml(spec: DatasetSpec, rng: np.random.Generator):
    """Fetch a dataset from OpenML; keep numeric feature columns, drop NaN
    rows, drop leakage columns listed in spec.drop_columns, subsample."""
    from sklearn.datasets import fetch_openml

    kwargs: dict = {"as_frame": True}
    if spec.openml_id is not None:
        kwargs["data_id"] = spec.openml_id
    elif spec.openml_name is not None:
        kwargs["name"] = spec.openml_name
        if spec.openml_version is not None:
            kwargs["version"] = spec.openml_version
    else:
        raise ValueError(f"openml source needs openml_id or openml_name: {spec.name}")

    bunch = fetch_openml(**kwargs)
    df = bunch.frame

    if spec.target_column not in df.columns:
        raise ValueError(
            f"target_column '{spec.target_column}' not in {spec.name}; "
            f"available: {list(df.columns)}"
        )

    y_series = df[spec.target_column].astype(float)
    features = df.drop(columns=[spec.target_column] + [
        c for c in spec.drop_columns if c in df.columns
    ])
    features = features.select_dtypes(include=[np.number])

    mask = features.notna().all(axis=1) & y_series.notna()
    features = features[mask]
    y_series = y_series[mask]

    X = features.to_numpy(dtype=float)
    y = y_series.to_numpy(dtype=float)
    feature_names = list(features.columns)

    X, y = _subsample(X, y, spec.n_samples, rng)
    return X, y, feature_names


def _generate_synthetic(spec: DatasetSpec, rng: np.random.Generator):
    n = spec.n_samples

    if spec.generator == "polynomial":
        # y = 3x1^3 - 2x1^2*x2 + x2^2 + 0.5*x3
        X = rng.uniform(-1, 1, (n, 3))
        y = (
            3 * X[:, 0] ** 3
            - 2 * X[:, 0] ** 2 * X[:, 1]
            + X[:, 1] ** 2
            + 0.5 * X[:, 2]
        )
        feature_names = ["x0", "x1", "x2"]

    elif spec.generator == "trigonometric":
        # y = sin(2pi*x1) + cos(pi*x2) - 0.5*sin(x1*x2)
        X = rng.uniform(0, 1, (n, 2))
        y = (
            np.sin(2 * np.pi * X[:, 0])
            + np.cos(np.pi * X[:, 1])
            - 0.5 * np.sin(X[:, 0] * X[:, 1])
        )
        feature_names = ["x0", "x1"]

    else:
        raise ValueError(f"Unknown generator: {spec.generator}")

    if spec.noise_std > 0:
        y = y + rng.normal(0, spec.noise_std, size=y.shape)

    return X, y, feature_names