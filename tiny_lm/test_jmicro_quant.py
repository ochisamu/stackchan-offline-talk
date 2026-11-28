"""Numerical checks for the PC-only W4 simulation and packed-size estimate."""
import math
import unittest
try:
    import torch
except ImportError:
    torch=None
from try_jmicro import quantize_weights

@unittest.skipIf(torch is None,"Optional PC torch dependency")
class QuantizationTests(unittest.TestCase):
    def test_zero_and_tiny_groups_remain_finite(self):
        model=torch.nn.Linear(32,2,bias=False)
        with torch.no_grad():
            model.weight.zero_()
            model.weight[1].fill_(1e-10)
        result=quantize_weights(model)
        self.assertTrue(torch.isfinite(model.weight).all())
        self.assertTrue(math.isfinite(result["max_matrix_mean_square_error"]))
        self.assertTrue(torch.equal(model.weight[0],torch.zeros(32)))

    def test_shared_embedding_is_not_counted_twice(self):
        model=torch.nn.Module()
        model.embedding=torch.nn.Embedding(64,32)
        model.output=torch.nn.Linear(32,64,bias=False)
        model.output.weight=model.embedding.weight
        model.norm=torch.nn.Parameter(torch.ones(32))
        result=quantize_weights(model)
        self.assertEqual(result["matrices"],1)
        self.assertEqual(result["matrix_parameters"],2048)
        self.assertEqual(result["packed_tensor_bytes_estimate"],1024+128+128)
        self.assertIs(model.embedding.weight,model.output.weight)

    def test_round_trip_error_is_bounded(self):
        torch.manual_seed(42)
        model=torch.nn.Linear(64,16,bias=False)
        original=model.weight.detach().clone()
        quantize_weights(model)
        group_scale=(original.reshape(-1,32).abs().amax(-1)/7).half().float()
        error=(original-model.weight).reshape(-1,32).abs().amax(-1)
        self.assertTrue(torch.all(error<=group_scale*.501+1e-6))

if __name__=="__main__":
    unittest.main()
