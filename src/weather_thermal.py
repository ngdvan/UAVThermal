"""Nighttime surface energy balance and an approximate LWIR camera model."""
import numpy as np

from src.scene import band_radiance

SIGMA = 5.670374419e-8
# Isaac semantic order. Effective per-area heat capacity and core coupling
# are scenario priors, not identified material parameters.
NAMES = ('sky', 'land', 'road', 'roof', 'wall', 'water', 'tree', 'vehicle', 'lamp')
EMISSIVITY = np.array([1., .96, .95, .91, .91, .97, .98, .91, .94])
CAPACITY = np.array([1., 100e3, 160e3, 75e3, 120e3, 320e3, 20e3, 52e3, 28e3])
CORE_COUPLING = np.array([0., 2., 2.5, 2., 3., 5., 1., .8, .5])
SKY_VIEW = np.array([1., .85, .8, .9, .45, .98, .9, .75, .7])
INITIAL = np.array([285., 289., 294., 289., 292., 288., 286., 302., 310.])
CORE = np.array([285., 288., 291., 288., 293., 289., 286., 287., 289.])
HEAT = np.array([0., 0., 0., 0., 0., 0., 0., 0., 175.])
HOURS = (3, 6, 10)  # hours after an assumed 18:00 sunset


def boundary(hour, air_offset, wind, cloud):
    air = 287. - .65 * hour + air_offset
    sky = air - (17. - 14. * cloud)
    return air, sky, 3. + 2.8 * wind**.8


def surface_flux(temperature, air, sky, convection, ids, core, heat):
    """Net surface heat flux in W/m² for the selected material IDs."""
    return (convection * (air - temperature)
            + EMISSIVITY[ids] * SIGMA * (SKY_VIEW[ids] * sky**4
                + (1. - SKY_VIEW[ids]) * air**4 - temperature**4)
            + CORE_COUPLING[ids] * (core - temperature) + heat)


def evolve(air_offset, wind, cloud, step_s=30):
    """Integrate initial-state scenarios and bounded generative perturbations."""
    offsets = np.array([-3., 0., 3.])
    perturbs = np.array([-.6, 0., .6])
    temperature = INITIAL[None, None, 1:] + offsets[:, None, None] + perturbs[None, :, None]
    ids = np.arange(1, len(NAMES))
    snapshots = {}
    max_balance_error = 0.
    for step in range(1, int(HOURS[-1] * 3600 / step_s) + 1):
        hour = step * step_s / 3600
        air, sky, convection = boundary(hour, air_offset, wind, cloud)
        flux = surface_flux(temperature, air, sky, convection, ids, CORE[1:], HEAT[1:])
        change = step_s * flux / CAPACITY[1:]
        next_temperature = temperature + change
        error = np.max(np.abs(CAPACITY[1:] * (next_temperature - temperature) / step_s - flux))
        max_balance_error = max(max_balance_error, float(error))
        temperature = next_temperature
        if hour in HOURS:
            values = np.concatenate([np.full((*temperature.shape[:2], 1), sky), temperature], axis=-1)
            snapshots[hour] = (values, air, sky)
    return snapshots, max_balance_error


def temperature_map(states, ids, residual):
    """Interpolate physically evolved temperatures using fixed RGB-only texture."""
    center = states[1, ids]
    limit = np.where(residual >= 0, states[2, ids], states[0, ids])
    return center + np.abs(residual) * (limit - center)


def render_lwir(temperature, ids, depth, air, sky):
    """Estimated 8–14 µm radiance, with gray path loss and reflection."""
    if not (temperature.shape == ids.shape == depth.shape) or not np.isfinite(depth).all():
        raise ValueError('Expected finite co-registered Isaac Sim buffers')
    tau = np.exp(-.0015 * np.maximum(depth, 0))
    air_l = band_radiance(np.asarray(air))
    sky_l = band_radiance(np.asarray(sky))
    emitted = EMISSIVITY[ids] * band_radiance(temperature)
    reflected = (1 - EMISSIVITY[ids]) * (SKY_VIEW[ids] * sky_l + (1 - SKY_VIEW[ids]) * air_l)
    return np.where(ids == 0, sky_l, tau * (emitted + reflected) + (1 - tau) * air_l)
