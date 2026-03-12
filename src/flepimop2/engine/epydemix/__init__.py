"""Epydemix engine integration for flepimop2."""

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from flepimop2.configuration import IdentifierString, ModuleModel
from flepimop2.engine.abc import EngineABC
from flepimop2.exceptions import ValidationIssue
from flepimop2.system.abc import SystemABC, SystemProtocol
from flepimop2.typing import Float64NDArray

# Hardcoded SIR compartment mapping
INITIAL_CONDITION_MAP = {
    "s0": "Susceptible",
    "i0": "Infected",
    "r0": "Recovered",
}

RATE_PARAMETERS = ("transmission_rate", "recovery_rate")


def setup_model(
    model: Any,
    params: dict[IdentifierString, Any],
    initial_state: Float64NDArray | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Set up the EpiModel with initial conditions and rate parameters from params.

    Args:
        model: The EpiModel to configure.
        params: Parameter dict containing rate parameters (and optionally s0, i0, r0).
        initial_state: Optional initial state array [S, I, R]. Used when s0/i0/r0
            are not in params (e.g. when called via the CLI).

    Returns:
        A tuple of (configured EpiModel, initial conditions dict).
    """
    # Build initial conditions dict from params or initial_state
    initial_conditions_dict = {}
    compartment_names = list(INITIAL_CONDITION_MAP.values())

    if any(k in params for k in INITIAL_CONDITION_MAP):
        # Use s0/i0/r0 from params
        for param_key, compartment_name in INITIAL_CONDITION_MAP.items():
            if param_key in params:
                initial_conditions_dict[compartment_name] = np.array(
                    [params[param_key]]
                )
    elif initial_state is not None and len(initial_state) == len(compartment_names):
        # Fall back to initial_state array
        for i, compartment_name in enumerate(compartment_names):
            initial_conditions_dict[compartment_name] = np.array([initial_state[i]])

    # Validate that initial conditions sum matches the model's population size
    if initial_conditions_dict:
        ic_total = sum(v.sum() for v in initial_conditions_dict.values())
        pop_total = int(model.population.Nk.sum())
        if int(ic_total) != pop_total:
            msg = (
                f"Initial conditions sum ({int(ic_total)}) does not match "
                f"the model's population size ({pop_total})."
            )
            raise ValueError(msg)

    # Update model rate parameters from params
    for rate_param in RATE_PARAMETERS:
        if rate_param in params:
            model.add_parameter(rate_param, params[rate_param])

    return model, initial_conditions_dict


def runner(
    stepper: SystemProtocol,  # noqa: ARG001
    times: Float64NDArray,
    state: Float64NDArray,
    params: dict[IdentifierString, Any],
    **kwargs: Any,
) -> Float64NDArray:
    """Run epydemix simulations.

    Uses times array to derive dt and end_date relative to start_date.
    """
    model = kwargs["model"]
    start_date = pd.Timestamp(kwargs["start_date"])
    nsim = kwargs.get("Nsim", 100)
    dt = kwargs.get("dt", 1.0)

    # Derive end_date from times and dt
    # times gives step indices, dt is days per step
    end_date = start_date + timedelta(days=float(times[-1]) * dt)

    # Set parameter values to EpiModel and get initial conditions dict
    model, initial_conditions_dict = setup_model(model, params, initial_state=state)

    # Run simulation in epydemix. This returns SimulationResults.
    rng = kwargs.get("rng", None)
    results = model.run_simulations(
        start_date=start_date,
        end_date=end_date,
        initial_conditions_dict=initial_conditions_dict,
        Nsim=nsim,
        dt=dt,
        rng=rng,
    )

    # Get quantiles from SimulationResults
    quantiles_df = results.get_quantiles_compartments(quantiles=[0.5])
    total_cols = [c for c in quantiles_df.columns if c.endswith("_total")]

    # Convert to Float64NDArray
    return quantiles_df[total_cols].to_numpy(dtype=np.float64)


class EpydemixEngine(EngineABC):
    """Engine that runs epydemix simulations."""

    module = "flepimop2.engine.epydemix"

    def __init__(
        self,
        start_date: str = "2020-01-01",
        Nsim: int = 100,  # noqa: N803
        dt: float = 1.0,
        **kwargs: Any,
    ) -> None:
        """Initialize with simulation configuration."""
        super().__init__(**kwargs)
        self.start_date = start_date
        self.Nsim = Nsim
        self.dt = dt
        self._runner = runner

    def run(
        self,
        system: SystemABC,
        eval_times: Float64NDArray,
        initial_state: Float64NDArray,
        params: dict[IdentifierString, Any],
        **kwargs: Any,
    ) -> Float64NDArray:
        """Run the epydemix engine, passing model and config through kwargs."""
        return self._runner(
            system._stepper,  # noqa: SLF001
            eval_times,
            initial_state,
            params,
            model=system.model,
            start_date=self.start_date,
            Nsim=self.Nsim,
            dt=self.dt,
            **kwargs,
        )

    def validate_system(
        self,
        system: SystemABC,
    ) -> list[ValidationIssue] | None:
        """Check that the system has an epydemix model."""
        issues = []
        if not hasattr(system, "model"):
            issues.append(
                ValidationIssue(
                    msg="System must have a 'model' attribute (EpydemixSystem expected).",
                    kind="no_model_attribute",
                )
            )
        return issues or None


def build(config: dict[str, Any] | ModuleModel) -> EpydemixEngine:
    """Build an EpydemixEngine from config."""
    if isinstance(config, ModuleModel):
        config = config.model_dump()
    return EpydemixEngine(
        start_date=config.get("start-date", "2020-01-01"),
        Nsim=config.get("Nsim", 100),
        dt=config.get("dt", 1.0),
    )
