import ast,unittest
from pathlib import Path
import numpy as np
SOURCE=Path("/run/user/1761608726/personarobotbench_gr00t_20261019/score_synthetic_raise_hand_damped.py")
source=SOURCE.read_text();tree=ast.parse(source);loop=next(n for n in tree.body if isinstance(n,ast.For));start=next(n.lineno for n in loop.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="original_success");end=next(n.end_lineno for n in loop.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="success");block=compile("\n".join(line[1:] for line in source.splitlines()[start-1:end]),str(SOURCE),"exec")
class HoldAuditTests(unittest.TestCase):
 def evaluate(self,drift,fragmented=False):
  t=np.arange(361)/120;w=np.zeros((len(t),3));w[:,0]=drift*t;speed=np.full(len(t),abs(drift));eligible=np.ones(len(t),dtype=bool)
  if fragmented:eligible[::120]=False
  env={"np":np,"times":t,"w":w,"speed":speed,"above":np.full(len(t),.15),"rise":np.full(len(t),.30),"eligible":eligible,"best":(3.,0.,3.),"initially_satisfied":False,"plan":{"criterion":{"semantic_hold_max_radius_m":.03}}};exec(block,env);return env
 def test_stationary_raise_has_two_second_window(self):
  result=self.evaluate(0);self.assertTrue(result["success"]);self.assertGreaterEqual(result["semantic_window"]["end_s"]-result["semantic_window"]["start_s"],2)
 def test_slow_drift_fails_despite_passing_speed(self):
  result=self.evaluate(.04);self.assertTrue(result["original_success"]);self.assertFalse(result["success"])
 def test_interrupted_height_or_speed_cannot_be_stitched(self):
  self.assertFalse(self.evaluate(0,True)["success"])
if __name__=="__main__":unittest.main()
