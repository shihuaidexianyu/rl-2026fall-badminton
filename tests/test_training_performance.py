"""底层优化与原Isaac缓冲、Torch力矩的数值对照；不启动仿真。"""
import ast
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ROOT/'source/badmintonlab_game/badmintonlab_game/assets/robots'


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Isaac的CircularBuffer本身仅依赖Torch。绕开utils包初始化，仍执行安装版本原源码。
isaac = Path(importlib.util.find_spec('isaaclab').submodule_search_locations[0])
if not (isaac/'utils/buffers/circular_buffer.py').exists():
    isaac = isaac/'source/isaaclab/isaaclab'
reference = load_file('_reference_circular_buffer', isaac/'utils/buffers/circular_buffer.py').CircularBuffer
tree = ast.parse((ROBOTS/'delay_buffer.py').read_text())
tree.body = [node for node in tree.body if not (
    isinstance(node, ast.ImportFrom) and node.module == 'isaaclab.utils.buffers')]
namespace = {'CircularBuffer': reference}
exec(compile(tree, str(ROBOTS/'delay_buffer.py'), 'exec'), namespace)
optimized = namespace['ActuatorCircularBuffer']


class RuntimeSettings(unittest.TestCase):
    def test_explicit_kit_settings_take_precedence(self):
        runtime = load_file('_training_perf_runtime', ROOT/'scripts/rsl_rl/performance.py')
        parser = argparse.ArgumentParser()
        runtime.add_performance_args(parser)
        args = parser.parse_args(['--sim_threads','8','--physics_threads','2'])
        args.kit_args = '--/plugins/carb.tasking.plugin/threadCount=6 --/persistent/physics/numThreads=0'
        report = runtime.configure_launcher(args)
        self.assertEqual(args.kit_args.count('--/plugins/carb.tasking.plugin/threadCount='), 1)
        self.assertIn('--/plugins/omni.tbb.globalcontrol/maxThreadCount=8', args.kit_args)
        self.assertEqual(report['effective_kit_settings']['/persistent/physics/numThreads'], '0')

    def test_task_backend_and_explicit_override(self):
        runtime = load_file('_training_perf_runtime', ROOT/'scripts/rsl_rl/performance.py')
        actuator = SimpleNamespace(compute_backend='warp', use_fast_delay_buffer=True)
        cfg = SimpleNamespace(scene=SimpleNamespace(robot_0=SimpleNamespace(actuators={'legs':actuator})))
        self.assertEqual(runtime.configure_actuators(cfg,None)['robot_0.legs']['backend'], 'warp')
        self.assertEqual(runtime.configure_actuators(cfg,'torch')['robot_0.legs']['backend'], 'torch')


class DelayParity(unittest.TestCase):
    def check_device(self, device):
        torch.manual_seed(42)
        for capacity, count, dimensions in ((1, 8, 3), (11, 32, 1), (41, 64, 8)):
            a, b = (cls(capacity, count, device) for cls in (reference, optimized))
            for step in range(120):
                if step % 13 == 0:
                    ids = torch.randperm(count, device=device)[:count//3]
                    a.reset(ids); b.reset(ids)
                    ids.fill_(0)  # reset须保存当时的indices，而非引用调用者会修改的Tensor。
                if step % 29 == 0:
                    a.reset(slice(0, count, 2)); b.reset(slice(0, count, 2))
                if step % 47 == 0:
                    a.reset(); b.reset()
                if step % 7 == 0:
                    ids = torch.empty(0, device=device, dtype=torch.long)
                    a.reset(ids); b.reset(ids)
                values = torch.randn(count, dimensions, device=device)
                a.append(values); b.append(values)
                key = torch.randint(0, 2*capacity, (count,), device=device)
                for actual, expected in ((b[key], a[key]), (b.buffer, a.buffer),
                                         (b.current_length, a.current_length)):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_cpu_resets_wraparound_and_lags(self):
        self.check_device('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), '需要CUDA')
    def test_cuda_resets_wraparound_and_lags(self):
        self.check_device('cuda')

    def test_errors_before_append_and_after_partial_reset(self):
        for cls in (reference, optimized):
            buffer = cls(41, 8, 'cpu')
            key = torch.zeros(8, dtype=torch.long)
            with self.assertRaises(RuntimeError):
                buffer[key]
            buffer.append(torch.randn(8, 2))
            buffer.reset([2])
            with self.assertRaises(RuntimeError):
                buffer[key]
            buffer.append(torch.randn(8, 2))
            with self.assertRaises(ValueError):
                buffer[torch.zeros(7, dtype=torch.long)]


@unittest.skipUnless(torch.cuda.is_available(), '需要CUDA')
class FusedPDParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp
        wp.init()
        cls.fused = load_file('_fused_pd_parity', ROBOTS/'fused_pd.py')

    def compare(self, strided=False, special=False):
        torch.manual_seed(128)
        shape = (256, 46 if strided else 23)
        values = [torch.randn(shape, device='cuda') for _ in range(10)]
        if strided:
            values = [value[:, ::2] for value in values]
        tq, tdq, ff, q, dq, kp, kd, vmax, taumax, denom = values
        kp.mul_(100); kd.mul_(10); vmax.abs_().add_(1); taumax.abs_().add_(10); denom.abs_().add_(1e-6)
        if special:
            vmax[:, :5] = torch.tensor([0., -1., float('inf'), -float('inf'), float('nan')], device='cuda')
            dq[1, 8] = float('nan')
            tq[2, 9] = float('nan')
        expected = kp*(tq-q) + kd*(tdq-dq) + ff
        linear = taumax*(vmax-dq.abs())/denom
        limit = linear.clamp(min=0).clamp(max=taumax)
        limit = torch.where(~torch.isfinite(vmax), taumax, limit)
        limit = torch.where(vmax <= 0, torch.zeros_like(limit), limit)
        clipped = torch.clip(expected, min=-limit, max=limit)
        computed, applied = torch.empty_like(q), torch.empty_like(q)
        self.fused.compute_pd(*values, computed, applied)
        torch.testing.assert_close(computed, expected, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(applied, clipped, atol=0, rtol=0, equal_nan=True)

    def test_torque_is_bitwise_equal(self):
        self.compare()

    def test_strided_inputs(self):
        self.compare(strided=True)

    def test_zero_infinite_limits_and_nan_propagation(self):
        self.compare(special=True)

    def test_torch_stream_order(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.compare()

    def test_persistent_views_see_in_place_gain_updates(self):
        q = torch.zeros((8, 3), device='cuda')
        one = torch.ones_like(q)
        kp = one.clone()
        computed, applied = torch.empty_like(q), torch.empty_like(q)
        kernel = self.fused.FusedPD(kp, one, one*100, one*100, one, computed, applied)
        kernel(one, q, q, q, q)
        torch.testing.assert_close(computed, one, rtol=0, atol=0)
        kp.fill_(3.)
        kernel(one*2, q, q, q, q)
        torch.testing.assert_close(computed, one*6, rtol=0, atol=0)

    def test_cuda_graph_replay_uses_updated_inputs(self):
        q = torch.zeros((8, 3), device='cuda')
        one = torch.ones_like(q)
        target = one.clone()
        computed, applied = torch.empty_like(q), torch.empty_like(q)
        kernel = self.fused.FusedPD(one, one, one*100, one*100, one, computed, applied)
        kernel(target, q, q, q, q)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kernel(target, q, q, q, q)
        target.fill_(4.)
        graph.replay()
        torch.testing.assert_close(computed, one*4, rtol=0, atol=0)
        torch.testing.assert_close(applied, one*4, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
