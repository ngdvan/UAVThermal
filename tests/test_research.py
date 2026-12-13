import unittest

import numpy as np
from PIL import Image
from pathlib import Path

from src.datasets import load_pair
from src.handoff import relative_thermal_frame
from src.scene import render
from src.temporal import reproject
from src.vlm import parse_caption


class ResearchTests(unittest.TestCase):
    def test_same_camera_alignment_and_lighting(self):
        a,b = render(8),render(8,lighting=.4)
        self.assertFalse(np.array_equal(a['rgb'],b['rgb']))
        for name in ('depth','normals','ids','thermal','proxy'):
            np.testing.assert_array_equal(a[name],b[name])
        warped,valid = reproject(a,a,a['thermal'])
        self.assertGreater(valid.mean(),.7)
        np.testing.assert_allclose(a['thermal'][valid],warped[valid],atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(a['normals'][a['ids']>0],axis=-1),1,atol=1e-6)

    def test_heat_counterfactual_respects_occlusion(self):
        a,b = render(32),render(32,heat=10)
        visible = a['ids']==2
        self.assertTrue(visible.any())
        self.assertTrue(np.all(b['thermal'][visible]>a['thermal'][visible]))
        np.testing.assert_array_equal(a['thermal'][~visible],b['thermal'][~visible])
        np.testing.assert_array_equal(a['rgb'],b['rgb'])
        far = render(32,distance=12)
        self.assertLess((far['ids']==2).sum(),visible.sum())

    def test_vlm_negation_and_json_rejection(self):
        self.assertEqual(parse_caption('No cars or people. A bus is visible.','free')[0],
                         [{'class':'vehicle','bbox_or_region':'all'}])
        self.assertEqual(parse_caption('{"objects": "ghost"}','structured'),([],False))
        self.assertEqual(parse_caption('{"objects": [], "environment": {}, "unknowns": []}','structured'),([],True))

    def test_relative_handoff_preserves_alignment_and_provenance(self):
        scene=render(5)
        prediction,meta=relative_thermal_frame(scene['rgb'],scene['depth'],scene['ids'],
                                               scene['pose'],scene['environment'],scene['materials'])
        self.assertEqual(prediction.shape,scene['ids'].shape)
        self.assertTrue(np.isfinite(prediction).all())
        self.assertFalse(meta['radiometric'])
        self.assertEqual(meta['pose'],scene['pose'])

    def test_paired_16_bit_loader(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            a,b = Path(folder)/'rgb.png',Path(folder)/'ir.png'
            Image.fromarray(np.full((8,8,3),128,dtype=np.uint8)).save(a)
            Image.fromarray(np.full((8,8),32768,dtype=np.uint16)).save(b)
            rgb,ir = load_pair(dict(rgb_path=a,thermal_path=b,thermal_bit_depth=16),(4,4))
            self.assertEqual(rgb.shape,(4,4,3))
            self.assertEqual(ir.shape,(4,4))
            np.testing.assert_allclose(ir,32768/65535,atol=1e-6)


if __name__=='__main__':
    unittest.main()
