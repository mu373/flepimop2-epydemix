"""Epydemix system integration for flepimop2."""

from typing import Any

from flepimop2.configuration import ModuleModel
from flepimop2.system.abc import SystemABC
from flepimop2.typing import StateChangeEnum

from epydemix import EpiModel, load_predefined_model


class EpydemixSystem(SystemABC):
    """Epydemix model system."""

    module = "flepimop2.system.epydemix"
    state_change = StateChangeEnum.FLOW

    def __init__(self, model: EpiModel) -> None:
        """Initialize the Epydemix system with an EpiModel."""
        self.model = model
        self._stepper = self._no_stepper

    @staticmethod
    def _no_stepper(*args: Any, **kwargs: Any) -> Any:
        """Stepper is not used for now. Engine calls run_simulations directly."""
        msg = "EpydemixSystem currently does not use stepper at the moment."
        raise NotImplementedError(msg)


def build(config: dict[str, Any] | ModuleModel) -> EpydemixSystem:
    """Build an Epydemix system from config."""
    if isinstance(config, ModuleModel):
        config = config.model_dump()

    # Get model name and load corresponding predefined EpiModel from epydemix
    model_name = config.get("model-name", "SIR")
    epimodel = load_predefined_model(model_name)
    return EpydemixSystem(model=epimodel)
