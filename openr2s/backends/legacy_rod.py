"""RSI 01 table-supported push control, CPU only."""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
def section(x):
    y=x[:,[0,2]].astype(float);a=np.linalg.svd(y-y.mean(0),full_matrices=False)[2][0];u=y@a
    if a[0]<0:u=-u
    knots=np.linspace(u.min()+.008,u.max()-.008,43)
    w=np.exp(-.5*((knots[:,None]-u[None])/.009)**2);w/=w.sum(1,keepdims=True)
    c=gaussian_filter1d(w@y,1.4,axis=0)
    return c,u,knots
@njit(cache=True)
def step(c,T,half,h,rad,sub,mu):
    # Table-supported discrete rod. Kinematic oriented pads at both fingers.
    # Project only approaching contact velocities. Friction is bounded by the normal impulse.
    n=len(c);nt=len(T);q=c.copy();v=q*0
    dl=np.sqrt(np.sum((c[1:]-c[:-1])**2,axis=1))
    hist=np.zeros((nt,n,2));hist[0]=c
    for t in range(1,nt):
      for ss in range(sub):
        y=q+v*.55
        for j in range(T.shape[1]):
            B=T[t-1,j];E=T[t,j];a=ss/sub
            M=B+(E-B)*a
            wid=half[t-1,j]+a*(half[t,j]-half[t-1,j])+.009
            for i in range(n):
                u=q[i,0]-M[0,3];w=q[i,1]-M[2,3];l=h-M[1,3]
                x=u*M[0,0]+l*M[1,0]+w*M[2,0]
                yy=u*M[0,1]+l*M[1,1]+w*M[2,1]
                z=u*M[0,2]+l*M[1,2]+w*M[2,2]
                px=max(-wid,min(wid,x));py=max(.1395,min(.2015,yy));pz=max(-.0148,min(.0102,z))
                dx=x-px;dy=yy-py;dz=z-pz
                gap=np.sqrt(dx*dx+dy*dy+dz*dz)
                if gap>rad+.005:continue
                nx=M[0,0]*dx+M[0,1]*dy+M[0,2]*dz
                nz=M[2,0]*dx+M[2,1]*dy+M[2,2]*dz
                scale=np.sqrt(nx*nx+nz*nz)
                if scale<1e-7:continue
                nx/=scale;nz/=scale
                vx=((E[0,0]-B[0,0])*px+(E[0,1]-B[0,1])*py+(E[0,2]-B[0,2])*pz+E[0,3]-B[0,3])/sub
                vz=((E[2,0]-B[2,0])*px+(E[2,1]-B[2,1])*py+(E[2,2]-B[2,2])*pz+E[2,3]-B[2,3])/sub
                vx-=y[i,0]-q[i,0];vz-=y[i,1]-q[i,1]
                vn=vx*nx+vz*nz
                if vn<=0 and gap>=rad:continue
                fr=max(0.,min(1.,(rad+.003-gap)/.003))
                vn=max(0.,vn+.78*min(.0035*8/sub,max(0.,rad-gap)))
                vt=max(-mu*vn,min(mu*vn,nx*vz-nz*vx))
                y[i,0]+=fr*(vn*nx-vt*nz);y[i,1]+=fr*(vn*nz+vt*nx)
        # Distributed sticking over the contact patch of a closed pad. Relative
        # motion is unilateral along the approach axis, bounded tangentially.
        for j in range(T.shape[1]):
            B=T[t-1,j];E=T[t,j];a=ss/sub
            M=B+(E-B)*a
            tip=.198
            tx=M[0,3]+tip*M[0,1];tz=M[2,3]+tip*M[2,1]
            height=M[1,3]+tip*M[1,1]-h
            if height>rad+.013:continue
            nx=M[0,1];nz=M[2,1];m=max(1.e-6,np.sqrt(nx*nx+nz*nz));nx/=m;nz/=m
            vx=(E[0,3]-B[0,3]+tip*(E[0,1]-B[0,1]))/sub
            vz=(E[2,3]-B[2,3]+tip*(E[2,1]-B[2,1]))/sub
            drive=nx*vx+nz*vz
            if drive<=0:continue
            for i in range(n):
                u=q[i,0]-tx;w=q[i,1]-tz
                ahead=u*nx+w*nz;side=abs(u*nz-w*nx)
                if ahead<-.012 or ahead>rad+.014 or side>rad+.017:continue
                pressure=min(1.,max(0.,(rad+.013-height)/.009))*min(1.,(rad+.017-side)/.008)
                y[i,0]+=pressure*(vx-y[i,0]+q[i,0])
                y[i,1]+=pressure*(vz-y[i,1]+q[i,1])
        # Near-inextensible stretch constraints, with weak bending resistance.
        for k in range(24):
            for jj in range(n-1):
                i=jj if k%2==0 else n-2-jj
                dx=y[i+1,0]-y[i,0];dz=y[i+1,1]-y[i,1]
                factor=(.5*(1.-.02**(8/sub)))*(1.-dl[i]/max(1.e-9,np.sqrt(dx*dx+dz*dz)))
                y[i,0]+=dx*factor;y[i+1,0]-=dx*factor
                y[i,1]+=dz*factor;y[i+1,1]-=dz*factor
            if k%4==0:
             for dd in (4,8):
              for i in range(n-dd):
                dx=y[i+dd,0]-y[i,0];dz=y[i+dd,1]-y[i,1]
                rest=np.sqrt((c[i+dd,0]-c[i,0])**2+(c[i+dd,1]-c[i,1])**2)
                factor=.055*(8/sub)*(1.-rest/max(1.e-9,np.sqrt(dx*dx+dz*dz)))
                y[i,0]+=dx*factor;y[i+dd,0]-=dx*factor
                y[i,1]+=dz*factor;y[i+dd,1]-=dz*factor
             for i in range(1,n-1):
              for b in range(2):
                force=.080*(8/sub)*((y[i+1,b]+y[i-1,b]-2*y[i,b])-(c[i+1,b]+c[i-1,b]-2*c[i,b]))
                y[i,b]+=force;y[i-1,b]-=force/2;y[i+1,b]-=force/2
        # PBD complementarity projection after the length solve. At the table, the normal response must be horizontal.
        for j in range(T.shape[1]):
            B=T[t-1,j];E=T[t,j];a=(ss+1)/sub
            M=B+(E-B)*a
            wid=half[t-1,j]+a*(half[t,j]-half[t-1,j])+.009
            for i in range(n):
                u=y[i,0]-M[0,3];w=y[i,1]-M[2,3];l=h-M[1,3]
                x=u*M[0,0]+l*M[1,0]+w*M[2,0]
                yy=u*M[0,1]+l*M[1,1]+w*M[2,1]
                z=u*M[0,2]+l*M[1,2]+w*M[2,2]
                dx=x-max(-wid,min(wid,x));dy=yy-max(.1395,min(.2015,yy));dz=z-max(-.0148,min(.0102,z))
                gap=np.sqrt(dx*dx+dy*dy+dz*dz)
                if gap>=rad:continue
                nx=M[0,0]*dx+M[0,1]*dy+M[0,2]*dz
                nz=M[2,0]*dx+M[2,1]*dy+M[2,2]*dz
                scale=np.sqrt(nx*nx+nz*nz)
                if scale<1e-7:continue
                s=min(.002*8/sub,(rad-gap)*gap/scale)/scale
                y[i,0]+=s*nx;y[i,1]+=s*nz
        v=y-q
        for i in range(n):
            speed=np.sqrt(v[i,0]**2+v[i,1]**2)
            v[i]*=max(0.,1.-.00011/(max(1e-9,speed)*sub))
        q=y
      hist[t]=q
    return hist

def predict(x,T,gap,sub=8):
    c,u,knots=section(x)
    half=np.maximum(0,.03546242-.038+(np.clip(gap,.04,.112)-.04)*.033/.072)
    h=np.median(x[:,1])
    radius=np.ptp(x[:,1])*.5
    a=step(c,T.astype('f8'),half.astype('f8'),h,radius,sub,.75)
    # Transfer planar section rotations as well as translations to the tracked material points.
    pred=np.broadcast_to(x,(len(a),*x.shape)).copy()
    j=np.clip(np.searchsorted(knots,u)-1,0,len(knots)-2)
    f=np.clip((u-knots[j])/(knots[j+1]-knots[j]),0,1)
    anchors=a[:,j,:]+f[None,:,None]*(a[:,j+1,:]-a[:,j,:])
    tangent=np.gradient(a,axis=1);theta=np.arctan2(tangent[:,j,1],tangent[:,j,0]);theta=theta-theta[0]
    offset=x[:,[0,2]]-anchors[0];cs=np.cos(theta);sn=np.sin(theta)
    pred[:,:,0]=anchors[:,:,0]+cs*offset[:,0]-sn*offset[:,1]
    pred[:,:,2]=anchors[:,:,1]+sn*offset[:,0]+cs*offset[:,1]
    return pred,a
