"""One-dimensional equivalent drive in SI. It reads no frames or target sequence."""
import math
def rollout(v0,a0,k,duration,hz=1200,direction=1):
    """Position and speed relative to initial condition. Net traction saturates at zero before the end of winding."""
    dt=1/hz; out=[];x=0.;v=v0
    def acc(x):return max(0.,a0-k*x) if a0>=0 else a0
    for j in range(round(duration*hz)+1):
        a=acc(x) if v>0 or a0>0 else 0.
        out.append((j/hz,x*direction,v*direction,a*direction))
        x+=max(0,v*dt+.5*a*dt*dt)
        v=max(0.,v+.5*(a+acc(x))*dt)
    return out
