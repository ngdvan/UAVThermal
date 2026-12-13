"""CPU ray-cast geometry and relative LWIR proxy for a procedural test scene."""
import numpy as np


def band_radiance(kelvin):
    wavelengths = np.linspace(8e-6, 14e-6, 21)
    spectral = 1.19104297e-16 / (
        wavelengths**5 * np.expm1(0.01438777 / (kelvin[..., None] * wavelengths))
    )
    return np.trapezoid(spectral, wavelengths, axis=-1)


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def render(scene_id, azimuth=0., distance=8., lighting=1., heat=0., size=64):
    rng = np.random.default_rng(scene_id)
    position = np.array([distance*np.sin(azimuth), 0.48*distance, distance*np.cos(azimuth)])
    forward = normalize(np.array([0., .75, 0.]) - position)
    right = normalize(np.cross(forward, [0., 1., 0.]))
    down = np.cross(forward, right)
    rotation = np.column_stack([right, down, forward])
    focal = size * .85
    y, x = np.indices((size, size)) + .5 - size / 2
    rays = normalize(np.stack([x/focal, y/focal, np.ones_like(x)], -1) @ rotation.T)
    plane = -position[1] / np.minimum(rays[..., 1], -1e-9)
    depth = np.where(rays[..., 1] < 0, plane, 100.)
    ids = np.where(depth < 100., 1, 0)
    normals = np.zeros_like(rays)
    normals[ids == 1] = [0., 1., 0.]
    centers = [[-.95, .87, .35], [1.05, .65, .1], [.25, 1.1, -1.15]]
    for index, base in enumerate(centers, 2):
        center = np.array(base) + rng.uniform(-.28, .28, 3)
        radius = base[1] * rng.uniform(.77, 1.04)
        offset = position - center
        b = rays @ offset
        discriminant = b*b - (offset @ offset - radius*radius)
        hit = -b - np.sqrt(np.maximum(discriminant, 0.))
        visible = (discriminant >= 0.) & (hit > 0.) & (hit < depth)
        depth[visible] = hit[visible]
        ids[visible] = index
        normals[visible] = (position + hit[visible, None]*rays[visible] - center)/radius

    colors = np.vstack([[.45, .63, .76], [.48, .48, .46], rng.uniform(.2, .8, (3, 3))])
    sun = normalize(np.array([-.7, .7, .45]))
    shade = .25 + .75 * np.clip(normals @ sun, 0, 1)
    rgb = np.clip(colors[ids] * shade[..., None] * lighting, 0, 1)
    temperatures = np.array([280., 291., 308.+heat, 285., 299.])
    temperatures[1:] += rng.uniform(-5, 5, 4)
    emissivity = np.array([1., .96, .92, .84, .92])
    reflected = band_radiance(np.array(281.))
    ambient = band_radiance(np.array(290.))
    low, high = band_radiance(np.array([272., 332.]))
    surface = emissivity[ids] * band_radiance(temperatures[ids]) + (1-emissivity[ids])*reflected
    proxy = np.clip((surface-low)/(high-low), 0, 1)
    incidence = np.clip(np.sum(-rays * normals, axis=-1), 0, 1)
    actual = temperatures[ids] + (incidence-.65) * np.where(ids >= 2, 5., 0.)
    directional = emissivity[ids] * (1-.12*(1-incidence)**2)
    directional[ids == 0] = 1.
    transmission = np.exp(-.025 * np.where(ids > 0, depth, 0))
    sensor = transmission*(directional*band_radiance(actual)+(1-directional)*reflected) + (1-transmission)*ambient
    target = np.clip((sensor-low)/(high-low), 0, 1)
    return {
        'rgb': rgb.astype('float32'), 'depth': depth.astype('float32'),
        'normals': normals.astype('float32'), 'ids': ids.astype('uint8'),
        'proxy': proxy.astype('float32'), 'thermal': target.astype('float32'),
        'pose': {'position_m': position.tolist(), 'camera_to_world_rotation': rotation.tolist(),
                 'intrinsics': [[focal,0,size/2],[0,focal,size/2],[0,0,1]]},
        'environment': {'visible_lighting': lighting, 'air_kelvin': 290., 'reflected_kelvin': 281.,
                        'extinction_per_m': .025, 'band_um': [8,14], 'radiometric': False},
        'materials': [{'id': i, 'temperature_prior_kelvin': float(t), 'emissivity_prior': float(e)}
                      for i, (t,e) in enumerate(zip(temperatures, emissivity))],
    }
