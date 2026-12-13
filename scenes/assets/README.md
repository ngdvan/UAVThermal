# Night environment assets

The house and hill are from Kayque Ribeiro's [Low Poly City Kit](https://github.com/kayquer/kit-cidade-lowpoly/tree/54e61f6a26ab61f72dab6753ae66aa9b5da51a9e) at commit `54e61f6a26ab61f72dab6753ae66aa9b5da51a9e`. The upstream [CC0 1.0 license](LICENSE) is included. Both files were downloaded from that revision on 2026-12-09 (Asia/Bangkok). They are converted to embedded USD mesh geometry with display colors at scene build time.

| File | Repository path | SHA-256 |
|---|---|---|
| `casa_simples.glb` | `models/residencial/casa_simples.glb` | `22c3481f29f56725ac54aca37133396603e18b2981108dc2c331ade3b177a109` |
| `morro.glb` | `models/terreno/morro.glb` | `d3c522d876502aaccea6020b08c6262c59e3e0d401bb6ce939abdd3b20c15066` |

[Scene authoring code](../../src/night_scene.py) adds the ground collider, road, lamps, landing pad, and quadrotor. The stage has no remote references.
