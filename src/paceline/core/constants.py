"""Physical constants for cycling power model."""

GRAVITY: float = 9.80665
AIR_DENSITY_SEA_LEVEL: float = 1.225  # kg/m^3 at 15 C
DRIVETRAIN_EFFICIENCY: float = 0.977  # typical clean chain

CDA_PRIORS: dict[str, tuple[float, float]] = {
    "tops": (0.40, 0.05),
    "hoods": (0.32, 0.04),
    "drops": (0.28, 0.04),
    "tt": (0.22, 0.03),
}

CRR_PRIORS: dict[str, tuple[float, float]] = {
    "asphalt_smooth": (0.0040, 0.0010),
    "asphalt_rough": (0.0060, 0.0015),
    "concrete": (0.0050, 0.0012),
    "gravel": (0.0120, 0.0030),
    "cobble": (0.0250, 0.0060),
}
