#ifndef _WIN32
#define __declspec(x)
#endif
/* Inextensible sheet approximation: Verlet, directional rod curvature and
   left/right symmetric sweeps of distance constraints. Units mm and s. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct {double x,y,z;} P;
static inline P add(P a,P b){return(P){a.x+b.x,a.y+b.y,a.z+b.z};}
static inline P sub(P a,P b){return(P){a.x-b.x,a.y-b.y,a.z-b.z};}
static inline P mul(P a,double t){return(P){a.x*t,a.y*t,a.z*t};}
static inline double dot(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline P cross(P a,P b){return(P){a.y*b.z-b.y*a.z,a.z*b.x-b.z*a.x,a.x*b.y-b.x*a.y};}
static inline double clamp(double x,double l,double h){return x<l?l:(x>h?h:x);}
static inline void edge(P*a,P*b,double u,double v,double len,double strength){
 double s=u+v;if(s<=0)return;
 P d=sub(*a,*b);double m=dot(d,d);if(m<1.e-12)return; if(strength<.5 && m<len*len)strength*=.009;
 d=mul(d,strength*(len/sqrt(m)-1)/s);
 *a=add(*a,mul(d,u));*b=sub(*b,mul(d,v));
}
static inline void bound(P*a,P*b,double u,double v,double len){
 P r=sub(*a,*b);double rr=dot(r,r);
 if(rr>len*len*1.036324)edge(a,b,u,v,len*1.018,1.16);
 if(rr<len*len*.964324)edge(a,b,u,v,len*.982,1.16);
}
static inline void bend(P*a,P*b,P*c,double u,double v,double w,double s,P target){
 P d=mul(sub(add(sub(*a,*b),sub(*c,*b)),target),s);
 *a=sub(*a,mul(d,u));*b=add(*b,mul(d,2*v));*c=sub(*c,mul(d,w));
}
typedef struct {double x,y,z,feed,tab,load;} Drive;
__declspec(dllexport) int evolve(int W,int H,int count,int substeps,int iters,
 double dx,double dy,double lip,double gripZ,double jaw,double band,double g,double drag,
 double normdrag,double bendRate, P*rest,Drive*input,P*out,double*curv){
 int n=W*H;
 P *q=calloc(n,sizeof(P)),*last=calloc(n,sizeof(P)),*tmp=calloc(n,sizeof(P));
 double *w=calloc(n,sizeof(double));
 if(!q||!last||!tmp||!w)return 0;
 double dt=1./(30*substeps),diag=hypot(dx,dy),keep=exp(-drag*dt);
 double bendK=bendRate*dt*dt/(1+6*bendRate*dt*dt);
 memcpy(q,rest,n*sizeof(P));memcpy(last,rest,n*sizeof(P));
 for(int step=0;step<=(count-1)*substeps;step++){
  Drive a=input[step];
  if(a.load>0){
   for(int j=0;j<H;j++)for(int i=0;i<W;i++){
    int k=j*W+i;
    P p=q[k];P d=mul(sub(p,last[k]),keep);
    P t=cross(sub(q[k+(i<W-1)],q[k-(i>0)]),sub(q[k+(j<H-1?W:0)],q[k-(j>0?W:0)]));
    double t2=dot(t,t);
    if(t2>1e-10)d=sub(d,mul(t,(dot(t,d)/t2)*(1-exp(-dt*normdrag))));
    last[k]=p;tmp[k]=add(p,d);tmp[k].z-=g*a.load*dt*dt;w[k]=1;
    if(rest[k].z+a.feed<=lip+.7){
     tmp[k]=rest[k];tmp[k].z+=a.feed;w[k]=0;
    }else if(fabs((i-W/2)*dx)<=jaw && j*dy<=gripZ+band){
     tmp[k]=(P){a.x+(i-W/2)*dx,a.y,a.z+gripZ-j*dy};w[k]=0;
    }
   }
   /* Material-local damping of short wavelength velocity, preserving bulk translation. */
   for(int j=0;j<H;j++)for(int i=0;i<W;i++){
     int k=j*W+i;if(!w[k])continue;
     int ix[4]={k+(i<W-1),k-(i>0),k+(j<H-1?W:0),k-(j>0?W:0)};
     P acc={0};
     for(int m=0;m<4;m++) acc=add(acc,sub(tmp[ix[m]],q[ix[m]]));
     last[k]=add(q[k],add(mul(sub(tmp[k],q[k]),.42),mul(acc,-.105)));
   }
   P*swap=q;q=tmp;tmp=swap;
   /* A free boundary has no ghost cells. Curvature is penalized per warp/weft. */
   for(int j=0;j<H;j++)for(int i=0;i<W;i++){
    int k=j*W+i;
    P normal=cross(sub(q[k+(i<W-1)],q[k-(i>0)]),sub(q[k+(j<H-1?W:0)],q[k-(j>0?W:0)]));
    normal=mul(normal,1./sqrt(1.e-10+dot(normal,normal)));
    if(i>0&&i<W-1)bend(q+k-1,q+k,q+k+1,w[k-1],w[k],w[k+1],bendK*a.load,mul(normal,curv[2*k]));
    if(j>0&&j<H-1)bend(q+k-W,q+k,q+k+W,w[k-W],w[k],w[k+W],bendK*a.load,mul(normal,curv[2*k+1]));
   }
   /* At each stored time further converge the membrane. Move the history
      by the same small projection to avoid injecting a velocity impulse. */
   int polish=(step%substeps==0)?220:0;
   for(int l=0;l<iters+polish;l++){
    if(l==iters)memcpy(tmp,q,n*sizeof(P));
    int rev=l%2,dir=rev?-1:1;
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
     int j=rev?H-1-y:y,i=rev?W-1-x:x,k=j*W+i,r=k+dir,b=k+dir*W;
     if(l<iters/2){
      int c=W/2+(i<W/2?-1:1)*(int)fmin(abs(i-W/2),floor(jaw/dx));
      int row=(int)fmin(j,floor((gripZ+band)/dy));
      int anchor=c+row*W;
      if(w[k]&&j>row+3){
       double lim=hypot((i-c)*dx,(j-row)*dy)*1.004;
       P e=sub(q[k],q[anchor]);
       if(dot(e,e)>lim*lim)edge(q+k,q+anchor,1.,0.,lim,.22);
      }

      if(x<W-4&&w[k]&&w[k+4*dir])edge(q+k,q+k+4*dir,w[k],w[k+4*dir],4*dx,.008);
      if(x<W-10&&w[k]&&w[k+10*dir])edge(q+k,q+k+10*dir,w[k],w[k+10*dir],10*dx,.001);
      if(y<H-4&&x<W-4){
       int m=4*dir,h=m*W;
       if(w[k]&&w[k+m+h])edge(q+k,q+k+m+h,w[k],w[k+m+h],4*diag,.095);
       if(w[k+m]&&w[k+h])edge(q+k+m,q+k+h,w[k+m],w[k+h],4*diag,.095);
      }
      if(y<H-4&&w[k]&&w[k+4*dir*W])edge(q+k,q+k+4*dir*W,w[k],w[k+4*dir*W],4*dy,.23);
      if(y<H-12&&w[k]&&w[k+12*dir*W])edge(q+k,q+k+12*dir*W,w[k],w[k+12*dir*W],12*dy,.21);
     }
     if(l>=iters+120){
      if(x<W-1)bound(q+k,q+r,w[k],w[r],dx);
      if(y<H-1)bound(q+k,q+b,w[k],w[b],dy);
      continue;
     }
     if(l>=iters){
      if(x<W-1)edge(q+k,q+r,w[k],w[r],dx,1.03);
      if(y<H-1)edge(q+k,q+b,w[k],w[b],dy,1.03);
      if(y<H-1&&x<W-1){
       edge(q+k,q+b+dir,w[k],w[b+dir],diag,.52);
       edge(q+r,q+b,w[r],w[b],diag,.52);
      }
      continue;
     }
     if(x<W-1)edge(q+k,q+r,w[k],w[r],dx,1.12);
     if(y<H-1)edge(q+k,q+b,w[k],w[b],dy,1.12);
     if(x<W-1&&y<H-1){
      edge(q+k,q+b+dir,w[k],w[b+dir],diag,.71);
      edge(q+r,q+b,w[r],w[b],diag,.71);
     }
    }
    /* Simple contacts with slit, pack shoulders, idealized finger pads and
       a rear separator at the next leaf. No self collision or force feedback. */
    for(int k=0;k<n;k++)if(w[k]){
      P*p=q+k;
      if(p->z>a.z-band-3.3){
       int col=k%W-W/2;
       if(col*dx>jaw)p->x=fmax(p->x,a.x+jaw+2.35-fmax(0,a.z-band-.8-p->z)*3.1);
       if(col*dx<-jaw)p->x=fmin(p->x,a.x-jaw-2.35+fmax(0,a.z-band-.8-p->z)*3.1);
      }
      if(p->z<lip+5.5){
       if(fabs(p->x)>62.2 || fabs(p->y)>5.){p->x=clamp(p->x,-62.1,62.1);p->y=clamp(p->y,-4.75,1.0);}
       else p->y=clamp(p->y,-4.75,1.0);
      }
      if(a.tab>0 && fabs(p->x+4)<65 && p->z<lip+a.tab+4){
       p->y=fmin(p->y,1.0+.20*fmax(0,p->z-lip-4));
      }
    }
   }
   if(polish)for(int k=0;k<n;k++)last[k]=add(last[k],sub(q[k],tmp[k]));
  }
  if(step%substeps==0)memcpy(out+(step/substeps)*n,q,n*sizeof(P));
 }
 free(tmp);free(q);free(last);free(w);return 1;
}
