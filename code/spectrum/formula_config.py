import json
from dataclasses import dataclass
from pathlib import Path

from .formulas import FORMULA_MAP


DEFAULT_FORMULA_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "formula.json"


@dataclass
class SpectrumFormulaConfig:
    name: str
    use_lambda: bool
    use_beta: bool
    use_gamma: bool
    lambda_value: float

    @property
    def no_lambda(self) -> bool:
        return not self.use_lambda

    @property
    def no_beta(self) -> bool:
        return not self.use_beta

    @property
    def no_gamma(self) -> bool:
        return not self.use_gamma


def _validate_formula_name(name: str) -> str:
    normalized_name = name.lower()
    if normalized_name not in FORMULA_MAP:
        raise ValueError(f"Unsupported formula: {name}. Choose from {list(FORMULA_MAP.keys())}")
    return normalized_name


def _validate_lambda_value(lambda_value: float) -> float:
    lambda_value = float(lambda_value)
    if not 0 < lambda_value <= 1:
        raise ValueError(f"lambda_value must be in (0, 1], got {lambda_value}")
    return lambda_value


def load_formula_config(config_path: str | None = None) -> SpectrumFormulaConfig:
    config_file = Path(config_path) if config_path else DEFAULT_FORMULA_CONFIG_PATH
    with open(config_file, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    return SpectrumFormulaConfig(
        name=_validate_formula_name(payload["name"]),
        use_lambda=bool(payload["use_lambda"]),
        use_beta=bool(payload["use_beta"]),
        use_gamma=bool(payload["use_gamma"]),
        lambda_value=_validate_lambda_value(payload["lambda_value"]),
    )


def resolve_formula_config(
    config_path: str | None = None,
    formula_name: str | None = None,
    no_lambda: bool | None = None,
    no_beta: bool | None = None,
    no_gamma: bool | None = None,
    lambda_value: float | None = None,
) -> SpectrumFormulaConfig:
    config = load_formula_config(config_path)

    if formula_name is not None:
        config.name = _validate_formula_name(formula_name)
    if no_lambda is not None:
        config.use_lambda = not no_lambda
    if no_beta is not None:
        config.use_beta = not no_beta
    if no_gamma is not None:
        config.use_gamma = not no_gamma
    if lambda_value is not None:
        config.lambda_value = _validate_lambda_value(lambda_value)

    return config
