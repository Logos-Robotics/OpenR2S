"""Warp CUDA Jacobi distance constraints or Newton XPBD springs with a shared pad model."""
import numpy as np
import warp as wp

@wp.kernel
def move(x:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),y:wp.array(dtype=wp.vec3),retain:float,h:float):
    i=wp.tid()
    y[i]=x[i]+retain*v[i]-wp.vec3(0.,0.,9.81*h*h)

@wp.kernel
def relax(q:wp.array(dtype=wp.vec3),out:wp.array(dtype=wp.vec3),nbr:wp.array2d(dtype=int),rest:wp.array2d(dtype=float),k:int,alpha:float,hard:int):
    i=wp.tid()
    delta=wp.vec3(0.,0.,0.)
    for j in range(k):
        e=q[nbr[i,j]]-q[i]
        s=1.-rest[i,j]/wp.max(1.e-6,wp.length(e))
        if hard==1:
            t=wp.tanh(4.*s)
            s=s*(1.+.25*t*t)
        delta+=s*e
    out[i]=q[i]+alpha/float(k)*delta

@wp.kernel
def project(x:wp.array(dtype=wp.vec3),y:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),
    goal:wp.array(dtype=wp.vec3),w:wp.array(dtype=float),floor:wp.array(dtype=float),
    pad:wp.array(dtype=wp.vec3),motion:wp.array(dtype=wp.vec3),count:int,friction:float,invdt:float):
    i=wp.tid()
    a=y[i]+w[i]*(goal[i]-y[i])
    for j in range(count):
        d=a-pad[j]
        normal=wp.normalize(d)
        a+=wp.clamp((.024-wp.length(d))/.012,0.,1.)*wp.max(0.,wp.dot(normal,motion[j]))*normal
    if a[2]<floor[i]:
        a=wp.vec3(a[0],a[1],floor[i])
        a=a-friction*wp.vec3(a[0]-x[i][0],a[1]-x[i][1],0.)
    v[i]=(a-x[i])*invdt
    y[i]=a

def vec(x):
    return wp.array(np.asarray(x,dtype='f'),dtype=wp.vec3)

class Solver:
    def __init__(self,name,q,adj,rest,floor,p,h):
        wp.init()
        wp.set_device("cuda:0")
        if not wp.get_device().is_cuda: raise RuntimeError("CUDA required")
        self.n=len(q)
        self.p,self.h=p,h
        self.floor=wp.array(floor.astype("f"),dtype=float)
        self.x=vec(q)
        self.solver=None
        self.v=wp.zeros_like(self.x)
        self.tmp=wp.empty_like(self.x)
        self.y=wp.empty_like(self.x)
        self.adj=wp.array(adj,dtype=int)
        self.rest=wp.array(rest.astype("f"),dtype=float)
        self.k=adj.shape[1]
        self.version=wp.__version__
        self.label="Warp CUDA distance constraints"
        if name=="newton":
            import newton as nt
            self.version=nt.__version__
            self.label="Newton XPBD springs with Warp pad projection"
            b=nt.ModelBuilder(gravity=(0.,0.,-9.81))
            for point in q:b.add_particle(tuple(point.tolist()),(0.,0.,0.),.001,radius=.0005)
            pairs=sorted({tuple(sorted((i,int(j)))) for i,near in enumerate(adj) for j in near if i!=j})
            for i,j in pairs:b.add_spring(i,j,0.001*p['stiffness']/(self.k*h*h),.0001,0.)
            self.m=b.finalize(device="cuda:0")
            self.solver=nt.solvers.SolverXPBD(self.m,iterations=5)
            self.a,self.b=self.m.state(),self.m.state()
            self.ctrl=self.m.control()
            self.x=self.a.particle_q

    def step(self,goal,w,pads,delta,push):
        if self.solver is None:
            wp.launch(move,self.n,[self.x,self.v,self.y,self.p["retention"],self.h])
            for _ in range(3):
                wp.launch(relax,self.n,[self.y,self.tmp,self.adj,self.rest,self.k,self.p["stiffness"],int(self.p["material"]=="hardening")])
                self.y,self.tmp=self.tmp,self.y
            invdt=1.
        else:
            self.a.clear_forces()
            self.solver.step(self.a,self.b,self.ctrl,None,self.h)
            self.y=self.b.particle_q
            self.v=self.b.particle_qd
            invdt=self.p['retention']/self.h
        wp.launch(project,self.n,[self.x,self.y,self.v,vec(goal),wp.array(w.astype('f'),dtype=float),self.floor,vec(pads),vec(delta),len(pads) if push else 0,self.p['friction'],invdt])
        self.x,self.y=self.y,self.x
        if self.solver is not None:self.a,self.b=self.b,self.a

    def points(self):return self.x.numpy()
