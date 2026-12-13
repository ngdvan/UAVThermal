"""Relative thermal frame interface for simulator integration."""
import numpy as np

from src.scene import band_radiance


def relative_thermal_frame(rgb, depth_m, semantic_ids, camera_pose, environment, materials):
    """Return H×W intensity and provenance from co-registered scene buffers."""
    shape = semantic_ids.shape
    if rgb.shape != (*shape,3) or depth_m.shape != shape:
        raise ValueError('Expected co-registered RGB, range and IDs with the same dimensions')
    if 'position_m' not in camera_pose or 'camera_to_world_rotation' not in camera_pose:
        raise ValueError('Camera pose requires world position and camera-to-world rotation')
    if environment.get('band_um') != [8,14]:
        raise ValueError('This baseline is configured for the 8–14 µm band')
    temperatures = np.zeros(shape)
    emissivity = np.zeros(shape)
    mapped = np.zeros(shape,dtype=bool)
    for material in materials:
        region = semantic_ids==material['id']
        temperatures[region] = material['temperature_prior_kelvin']
        emissivity[region] = material['emissivity_prior']
        mapped |= region
    if (not mapped.all() or (temperatures <= 0).any() or
            not np.isfinite(depth_m).all() or (depth_m < 0).any() or
            ((emissivity<0)|(emissivity>1)).any()):
        raise ValueError('Expected a valid range, temperature and emissivity prior for every ray')
    reflected = band_radiance(np.array(environment['reflected_kelvin']))
    air = band_radiance(np.array(environment['air_kelvin']))
    transmission = np.exp(-environment['extinction_per_m']*np.where(semantic_ids==0,0,depth_m))
    radiance = transmission*(emissivity*band_radiance(temperatures)+(1-emissivity)*reflected)
    radiance += (1-transmission)*air
    low,high = band_radiance(np.array([272.,332.]))
    return np.clip((radiance-low)/(high-low),0,1).astype('float32'), {
        'method':'band-integrated material prior and gray atmospheric attenuation',
        'radiometric':False,'display_mapping_kelvin_reference':[272.,332.],
        'pose':camera_pose,'environment':dict(environment,radiometric=False),'materials':materials,
    }
