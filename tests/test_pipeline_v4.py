"""有意义的离线边界：出框恢复、不可行冲量、覆盖缺失、假模型考试拒绝。"""
import importlib.util,sys,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
sp=load('pipeline_spec_test',Path('source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/pipeline_spec.py'))
ex=load('pipeline_exam_test',Path('scripts/rsl_rl/pipeline_exam.py'))
class PipelineTests(unittest.TestCase):
 def test_current_outside_does_not_kill_batch(self):
  torch.manual_seed(3)
  start=torch.tensor((-6.75,0.)).repeat(64,1)
  p,recovery=sp.targets(start,.5,True)
  self.assertTrue(torch.isfinite(p).all())
  self.assertTrue((p[:,0]>=sp.BOUNDS[0]).all())
  impossible=torch.tensor((-9.,0.)).repeat(64,1)
  p,recovery=sp.targets(impossible,.5,True)
  self.assertTrue(recovery.all())
 def test_longest_distance_and_no_clipping(self):
  torch.manual_seed(889)
  start,_=sp.points(4096,'cpu');p,recovery=sp.targets(start,sp.DIAMETER,True)
  self.assertFalse(recovery.any())
  self.assertGreater(float((p-start).norm(dim=-1).max()),6.8)
  self.assertTrue((p[:,1].abs()<=2.44).all())
 def test_theory_fast_differs_from_slow(self):
  d=torch.full((3,),.5);t=sp.time_budget(d,torch.arange(3),torch.full((3,),.5))
  self.assertLess(float(t[0]),1.25);self.assertGreater(float(t[2]),4.)
 def test_ballistic_impossible_low_impulse(self):
  p=torch.tensor([[-6.15,0.,.7],[-6.15,0.,.7]])
  dv=torch.tensor([[8*.76,0.,8*.65],[25*.76,0.,25*.65]])
  v=sp.ballistic_valid(p,dv)
  self.assertFalse(bool(v[0]));self.assertTrue(bool(v[1]))
 def test_manifest_cross_coverage(self):
  f=ex.fixture(8.05)
  from collections import Counter
  c=Counter((r['direction'],r['band'],r['category']) for r in f[:576])
  self.assertEqual(len(c),72);self.assertEqual(set(c.values()),{8})
  self.assertEqual(len(f),720)
 def test_missing_coverage_rejected(self):
  report=dict(functional_only=False,zero_action=False,metrics=dict(success_rate=1.,fall_rate=0.,unfinished_rate=0.),groups={'cross':{},'start_cell':{},'height_band':{},'impulse_band':{}})
  self.assertFalse(ex.passes(report,2)[0])
  report['functional_only']=True
  self.assertFalse(ex.passes(report,0)[0])
if __name__=='__main__':unittest.main()
