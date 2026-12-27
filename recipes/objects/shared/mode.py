"""One-mode recovery in dimensionless displacement. Only initial conditions enter the integrator."""
import numpy as np
def solve(omega,zeta,stop,frames,hz=1200,load=1.,v0=0.,theta=0.):
 assert hz%30==0
 dt=1./hz
 w,d,k=np.broadcast_arrays(omega,zeta,stop)
 q,v=np.ones_like(w,dtype=float)*load,np.ones_like(w,dtype=float)*v0
 def rhs(a,b):
  spring=np.sin(theta*a)/theta if theta else a
  return b,-w*w*(spring+k*np.minimum(a,0))-2*w*(d+np.where(a<0,.38*np.sqrt(k),0.))*b
 states=[]
 for i in range((frames-1)*(hz//30)+1):
  if not i%(hz//30): states.append(np.stack([q,v]))
  a,b=rhs(q,v);c,e=rhs(q+dt*a/2,v+dt*b/2);f,g=rhs(q+dt*c/2,v+dt*e/2);h,j=rhs(q+dt*f,v+dt*g)
  q,v=q+dt/6*(a+2*c+2*f+h),v+dt/6*(b+2*e+2*g+j)
 return np.array(states)
def view(q,theta):
 if not theta:return q
 def loss(a):return 1-.6*np.sinc(a/np.pi)-.4*np.cos(a)
 # Normalised shortening of circular arc + tip. The continuation past neutral denotes axial overshoot.
 return np.where(q>=0,loss(theta*q)/loss(theta),q)
def forward(p,hz=1200,load=1.):
 s=solve(p['omega'],p['zeta'],p['stop'],p['count'],hz,load,theta=p['theta'])
 return s,p['neutral']+(p['loaded']-p['neutral'])*view(s[:,0],p['theta'])
if __name__=='__main__':
 from batch import *
 p=read(S/'mode.json')
 s,y=forward(p)
 tab(S/'states.csv',['source_frame','time_s','q','dq_s','pred_px'],[[p['first']+i,i/30,*a,b] for i,(a,b) in enumerate(zip(s,y))])
