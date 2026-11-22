"""Opt-in source body C1 interpolation with existing linear inferred adapters.

Does not smooth, replace or retime archived source keys. Six inferred wrists
and fingers retain their existing piecewise-linear substep sampling; only
source body23 and source root use the native-key interpolant. This is a
replay hypothesis, not measured between-frame source motion.
"""
import numpy as np
from source_joint_c1_sampling import NativeJointC1

class NativeBodyC1LinearAdapters(NativeJointC1):
    def joint_values(self,t):
        q=super().joint_values(t)
        for j,n in enumerate(self.names):
            if '_wrist_' in n:q[j]=np.interp(t,self.times,self.values[:,j])
        return q

    def finger_values(self,t):
        if self.fingers is None:return {}
        k=min(max(int(np.searchsorted(self.times,t,side='right')-1),0),len(self.times)-2)
        u=float(np.clip((t-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
        # Interpolator values at native keys equal original inferred arrays.
        x=np.asarray(self.fingers(self.times[k]));y=np.asarray(self.fingers(self.times[k+1]))
        return dict(zip(self.finger_names,map(float,(1-u)*x+u*y)))
