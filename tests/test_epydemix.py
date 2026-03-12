"""Test that flepimop2 epydemix engine produces the same results as running epydemix directly."""

import copy

import numpy as np
import pytest
from epydemix import load_predefined_model

from flepimop2.engine.epydemix import build as build_engine
from flepimop2.system.epydemix import build as build_system

# Model setup
START_DATE = "2020-01-01"
NSIM = 10
DT = 1.0
N_DAYS = 60
SEED = 42

# Parameters
TRANSMISSION_RATE = 0.3
RECOVERY_RATE = 0.1

# Initial conditions
S0 = 95000
I0 = 5000
R0 = 0


@pytest.fixture
def base_model():
    """Load a predefined SIR model (shared base for both runs)."""
    return load_predefined_model("SIR")


@pytest.fixture
def epydemix_results(base_model):
    """Run epydemix directly and return median quantiles."""
    model = copy.deepcopy(base_model)
    model.add_parameter("transmission_rate", TRANSMISSION_RATE)
    model.add_parameter("recovery_rate", RECOVERY_RATE)
    initial_conditions = {
        "Susceptible": np.array([S0]),
        "Infected": np.array([I0]),
        "Recovered": np.array([R0]),
    }
    results = model.run_simulations(
        start_date=START_DATE,
        end_date="2020-03-01",
        initial_conditions_dict=initial_conditions,
        Nsim=NSIM,
        dt=DT,
        rng=np.random.default_rng(SEED),
    )
    df = results.get_quantiles_compartments(quantiles=[0.5])
    total_cols = [c for c in df.columns if c.endswith("_total")]
    return df[total_cols].to_numpy(dtype=np.float64)


@pytest.fixture
def flepimop2_results(base_model):
    """Run through flepimop2 system/engine and return the output array."""
    system = build_system({"module": "epydemix", "model-name": "SIR"})
    system.model = copy.deepcopy(base_model)
    engine = build_engine(
        {
            "module": "epydemix",
            "start-date": START_DATE,
            "Nsim": NSIM,
            "dt": DT,
        }
    )
    times = np.arange(0, N_DAYS + 1, dtype=np.float64)
    initial_state = np.array([S0, I0, R0], dtype=np.float64)
    params = {
        "transmission_rate": TRANSMISSION_RATE,
        "recovery_rate": RECOVERY_RATE,
    }
    return engine.run(
        system, times, initial_state, params, rng=np.random.default_rng(SEED)
    )


class TestFlepimop2MatchesEpydemix:
    """Compare flepimop2 epydemix engine output against direct epydemix run."""

    def test_same_shape(self, epydemix_results, flepimop2_results):
        assert epydemix_results.shape == flepimop2_results.shape

    def test_same_values(self, epydemix_results, flepimop2_results):
        np.testing.assert_array_equal(epydemix_results, flepimop2_results)

    def test_epidemic_dynamics(self, flepimop2_results):
        """S should decline, R should increase."""
        s = flepimop2_results[:, 0]
        r = flepimop2_results[:, 2]
        assert s[-1] < s[0]
        assert r[-1] > r[0]
