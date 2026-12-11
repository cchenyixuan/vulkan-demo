"""
micropolar_chapter.py - what the tools of thesis chapter 6 share in the mechanism round
(claude/micropolar_mechanism_report.md): the epsilon of the r^2 + epsilon^2 denominators, the density storage, the
place of the runs' output, checkpoints of a run, and the energy terms a run records.

Settings of the round (the solver's defaults stay as they are):

    numerics.epsilon_squared_factor   EPSILON_SQUARED_FACTOR in every case file of the chapter (the first round ran
                                      0.0025, epsilon_h = 0.05 h; that data is the tag ch6-eps005). A run takes
                                      another value with --epsilon-squared-factor (the label gets a suffix), which
                                      replaces the loaded case's value and leaves the case file alone.
    V7_DELTA_DENSITY=1                every run (density_pressure.x holds rho - rho_ref); --density-storage absolute
                                      runs the solver's default with the label suffix _absolute.
    output                            logs/micropolar_mechanism/<tool>/<label>/ (the first round's runs stay in
                                      logs/micropolar/).

Energy terms (energy_terms below), per unit density, V = the area (volume) a particle holds, omega = curl v and lap w
from the solver's own operators (the diagnostic buffer of shaders/micropolar.glsl, MICROPOLAR_DIAGNOSTICS):

    K = sum V |v|^2 / 2                     S = sum V Theta |w|^2 / 2
    X = c sum V (w - omega / 2) . omega     the power the micro-rotation hands to the flow (c = kappa / rho)
    Phi_r = 2 c sum V |w - omega / 2|^2     Phi_gamma = -xi sum V w . lap w  (= xi int |grad w|^2 with w = 0 on the walls)
    Phi_N = (nu - c / 2) sum V |omega|^2    (= (2 mu + kappa) int D : D / rho between walls at rest)
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import sys
from typing import Optional

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

EPSILON_SQUARED_FACTOR = 1.0e-6
LOGS = REPOSITORY_ROOT / "logs" / "micropolar_mechanism"
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}


def add_run_options(parser) -> None:
    """The options every tool's run takes in this round."""
    parser.add_argument("--density-storage", choices=("delta", "absolute"), default="delta",
                        help="delta (default): V7_DELTA_DENSITY=1; absolute: the solver's default, label suffix "
                             "_absolute")
    parser.add_argument("--epsilon-squared-factor", type=float, default=None,
                        help="replace the case's numerics.epsilon_squared_factor (label suffix _eps<value>)")


def label_suffix(arguments) -> str:
    """The label's ending for the options of add_run_options (empty for the round's settings)."""
    suffix = "" if arguments.density_storage == "delta" else "_absolute"
    if arguments.epsilon_squared_factor is not None:
        suffix += f"_eps{arguments.epsilon_squared_factor:.0e}".replace("e-0", "e-")
    return suffix


def prepare(case, arguments):
    """Set the density storage of this process and return the case with the run's epsilon."""
    os.environ["V7_DELTA_DENSITY"] = "1" if arguments.density_storage == "delta" else "0"
    if arguments.epsilon_squared_factor is None:
        return case
    return with_epsilon_squared_factor(case, arguments.epsilon_squared_factor)


def with_epsilon_squared_factor(case, factor: float):
    """The case with numerics.epsilon_squared_factor replaced (eps_h_squared = factor x h^2, as the loader sets it)."""
    support = float(case.physics.smoothing_length)
    return dataclasses.replace(case, numerics=dataclasses.replace(case.numerics,
                                                                 eps_h_squared=float(factor) * support * support))


def epsilon_squared_factor_of(case) -> float:
    return float(case.numerics.eps_h_squared) / float(case.physics.smoothing_length) ** 2


# ------------------------------------------------------------------------------------------------ checkpoints
def write_checkpoint(path: pathlib.Path, simulators: list, step: int, **extra) -> None:
    """The restart state of every slab (alive own rows of RESTART_FIELD_LAYOUT, merged), the stored density offset,
    the volume constraint's entries, the step, and the caller's own arrays (names starting with extra_). Written to
    a temporary file and renamed: a crash leaves the previous checkpoint whole."""
    from experiment.validation.cavity_runner import atomic_savez, read_restart_state
    parts = [read_restart_state(simulator) for simulator in simulators]
    merged = {f"state_{name}": np.concatenate([part[name] for part in parts]) for name in parts[0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(path, _step=np.int64(step),
                 _stored_density_offset=np.float64(simulators[0].stored_density_offset()),
                 **simulators[0].volume_constraint_checkpoint_entries(), **merged,
                 **{f"extra_{name}": np.asarray(value) for name, value in extra.items()})


def read_checkpoint(path: pathlib.Path) -> Optional[dict]:
    """{"restart": the dict run_chain takes, "extra": the caller's arrays} of a checkpoint, or None without one."""
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        state = {name[len("state_"):]: archive[name] for name in archive.files if name.startswith("state_")}
        constraint = {name: float(archive[name]) for name in archive.files
                      if name.startswith("_volume_constraint_")} or None
        extra = {name[len("extra_"):]: archive[name] for name in archive.files if name.startswith("extra_")}
        restart = {"state": state, "stored_offset": float(archive["_stored_density_offset"]),
                   "step": int(archive["_step"]), "volume_constraint": constraint}
    return {"restart": restart, "extra": extra}


# ------------------------------------------------------------------------------------------------ energy terms
def with_diagnostics(case):
    """The case with physics.micropolar.diagnostics on (force also writes every particle's curl v and lap w; the
    run itself is the same bit for bit, claude/micropolar_mechanism_report.md)."""
    return dataclasses.replace(case, physics=dataclasses.replace(case.physics, micropolar_diagnostics=True))


def read_diagnostics(simulators: list) -> dict:
    """The alive own rows of every slab: positions, velocities, angular_velocity, curl_velocity,
    laplacian_angular_velocity (float64; SphSimulatorV7.readback_micropolar_diagnostics)."""
    parts = [simulator.readback_micropolar_diagnostics() for simulator in simulators]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


ENERGY_KEYS = ("kinetic", "spin", "exchange", "dissipation_rotation", "dissipation_gradient", "dissipation_newtonian")


def energy_terms(state: dict, volume: float, micro_inertia: float, viscosity: float, coupling: float,
                 rotation: float, regions: Optional[dict] = None) -> dict:
    """The energy terms of the module docstring from a state of read_diagnostics, per unit density (multiply by rho
    for watts per unit depth). volume: the area (volume) one particle holds; viscosity = nu = (mu + kappa) / rho,
    coupling = c = kappa / rho, rotation = xi = gamma / rho. regions: {name: boolean mask over the particles}; every
    term is returned for the whole fluid under its own name and for each region as <term>_<name>."""
    velocity, spin = state["velocities"], state["angular_velocity"]
    curl, laplacian = state["curl_velocity"], state["laplacian_angular_velocity"]
    departure = spin - 0.5 * curl
    densities = {
        "kinetic": 0.5 * (velocity ** 2).sum(axis=1),
        "spin": 0.5 * micro_inertia * (spin ** 2).sum(axis=1),
        "exchange": coupling * (departure * curl).sum(axis=1),
        "dissipation_rotation": 2.0 * coupling * (departure ** 2).sum(axis=1),
        "dissipation_gradient": -rotation * (spin * laplacian).sum(axis=1),
        "dissipation_newtonian": (viscosity - 0.5 * coupling) * (curl ** 2).sum(axis=1),
    }
    result = {}
    for name, values in densities.items():
        result[name] = float(volume * values.sum())
        for region, mask in (regions or {}).items():
            result[f"{name}_{region}"] = float(volume * values[mask].sum())
    return result
