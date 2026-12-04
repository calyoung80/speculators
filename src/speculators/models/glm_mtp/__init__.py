"""GLM native-MTP speculator model (training port)."""

from speculators.models.glm_mtp.config import GLMMTPSpeculatorConfig
from speculators.models.glm_mtp.core import GLMMTPDraftModel

__all__ = ["GLMMTPDraftModel", "GLMMTPSpeculatorConfig"]
