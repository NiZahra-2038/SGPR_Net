"""CPU numerical smoke test, independent of training data/checkpoints."""
import unittest
import torch
from sgpr.model import ContextSGPR, AGRIR, structural_features

class ModelTests(unittest.TestCase):
    def test_full(self):
        torch.manual_seed(42)
        x=torch.rand(1,3,65,97)
        b=ContextSGPR().eval()
        h=AGRIR("B_regional").eval()
        self.assertEqual(sum(p.numel() for p in b.parameters()),1177722)
        self.assertEqual(sum(p.numel() for p in h.parameters()),77642)
        with torch.no_grad():
            self.assertEqual(structural_features(x).shape[1],10)
            p=b(x)[0].clamp(0,1)
            y=h.apply(x,p)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(torch.isfinite(y).all())
            self.assertTrue(((y>=0)&(y<=1)).all())
if __name__=="__main__":
    unittest.main()
