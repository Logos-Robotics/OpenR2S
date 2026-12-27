"""Taichi CUDA distance constraints for measured pad trajectories."""
import numpy as np
import taichi as ti

@ti.data_oriented
class Solver:
    def __init__(self,name,q,adj,rest,floor,p,h):
        ti.init(arch=ti.cuda,enable_fallback=False,device_memory_GB=1.)
        if ti.lang.impl.current_cfg().arch!=ti.cuda:raise RuntimeError("CUDA required")
        self.label="Taichi CUDA distance constraints"
        self.version=".".join(map(str,ti.__version__))
        self.n,self.k=adj.shape
        self.x,self.v,self.y,self.tmp=[ti.Vector.field(3,ti.f32,shape=self.n) for _ in range(4)]
        self.rest=ti.field(ti.f32,shape=adj.shape)
        self.adj=ti.field(ti.i32,shape=adj.shape)
        self.floor=ti.field(ti.f32,shape=self.n)
        self.floor.from_numpy(floor.astype('f'))
        self.adj.from_numpy(adj)
        self.rest.from_numpy(rest.astype("f"))
        self.x.from_numpy(q.astype("f"))
        self.g=h*h*9.81
        self.alpha=p['stiffness']/self.k
        self.nonlinear=p['material']=='hardening'
        self.mu=p['friction']
        self.r=p['retention']
    @ti.kernel
    def integrate(self,goal:ti.types.ndarray(),w:ti.types.ndarray(),pad:ti.types.ndarray(),motion:ti.types.ndarray(),count:ti.i32):
        for i in self.x:
            self.y[i]=self.x[i]+self.r*self.v[i]-ti.Vector([0.,0.,self.g])
        for _ in ti.static(range(3)):
            for i in self.x:
                delta=ti.Vector([0.,0.,0.])
                for j in range(self.k):
                    e=self.y[self.adj[i,j]]-self.y[i]
                    s=1.-self.rest[i,j]/ti.max(e.norm(),1.e-6)
                    if ti.static(self.nonlinear):
                        s*=1.+.25*ti.tanh(4.*s)**2
                    delta+=s*e
                self.tmp[i]=self.y[i]+self.alpha*delta
            for i in self.x:
                self.y[i]=self.tmp[i]
        for i in self.x:
            a=self.y[i]+w[i]*(ti.Vector([goal[i,l] for l in ti.static(range(3))])-self.y[i])
            for j in range(count):
                d=a-ti.Vector([pad[j,l] for l in ti.static(range(3))])
                u=ti.Vector([motion[j,l] for l in ti.static(range(3))])
                normal=d/ti.max(1.e-6,d.norm())
                a+=ti.min(1.,ti.max(0.,(.024-d.norm())/.012))*ti.max(0.,normal.dot(u))*normal
            if a[2]<self.floor[i]:
                a[2]=self.floor[i]
                for j in ti.static(range(2)):
                    a[j]-=self.mu*(a[j]-self.x[i][j])
            self.v[i]=a-self.x[i]
            self.x[i]=a
    def step(self,goal,w,pads,delta,push):
        self.integrate(*[np.ascontiguousarray(a,dtype='f') for a in (goal,w,pads,delta)],len(pads) if push else 0)
    def points(self):return self.x.to_numpy()
