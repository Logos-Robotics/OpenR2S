#ifndef _WIN32
#define __declspec(x)
#endif
/* V6 software studio. Coordinates mm. Inputs are transformed meshes and camera basis. */
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
typedef unsigned char U;
typedef struct{float x,y,z,nx,ny,nz,u,v;} V;
typedef struct{float z,x,y,d,u,v;int id;} P;
typedef struct{V *p; int *f; int n,m,kind;float rgb[3],T[12];} Part;
static inline float sat(float x){return x<0?0:x>1?1:x;}
static inline float sq(float x){return x*x;}
static inline float lobe(float t){return 1/(1+t*t);}
static inline float mix(float a,float b,float k){return a+(b-a)*k;}
static inline float boxes(float x,float y,float z){
 float u=2*x*z,v=2*y*z;
 return .74f*lobe((u+.81f+v*.19f)*12)+.32f*lobe((u+.68f)*38)+.76f*lobe((u-.93f+.19f*v)*21)+.73f*lobe((v-.9f)*12)*lobe(u*1.2f)+.24f*lobe((v+.8f)*11);
}
static inline int mini(int a,int b){return a<b?a:b;}
static inline int maxi(int a,int b){return a>b?a:b;}
static inline float mn(float a,float b){return a<b?a:b;}
static inline float mx(float a,float b){return a>b?a:b;}
static void tris(V *v,int *f,int nt,P *buf,int W,int H,int id){
 for(int t=0;t<nt;t++,f+=3){
  V a=v[f[0]],b=v[f[1]],c=v[f[2]];
  float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
  float den=bx*cy-cx*by;
  if(fabsf(den)<1.e-6f)continue;
  int i0=maxi(0,(int)ceilf(mn(a.x,mn(b.x,c.x)))),i1=mini(W-1,(int)mx(a.x,mx(b.x,c.x)));
  int j0=maxi(0,(int)ceilf(mn(a.y,mn(b.y,c.y)))),j1=mini(H-1,(int)mx(a.y,mx(b.y,c.y)));
  float inv=1/den;
  for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){
    float u=((i-a.x)*cy-(j-a.y)*cx)*inv,w=((j-a.y)*bx-(i-a.x)*by)*inv,h=1-u-w;
    if(u<-.00001f||w<-.00001f||h<-.00001f)continue;
    float z=a.z*h+b.z*u+c.z*w;
    P *p=buf+j*W+i;
    if(p->id&&z<=p->z)continue;
    p->z=z;p->id=id;
    p->x=a.nx*h+b.nx*u+c.nx*w;p->y=a.ny*h+b.ny*u+c.ny*w;
    p->d=a.nz*h+b.nz*u+c.nz*w;
    p->u=a.u*h+b.u*u+c.u*w;p->v=a.v*h+b.v*u+c.v*w;
  }
 }
}
#define DOT(a,X,Y,Z) ((X)*a[0]+(Y)*a[1]+(Z)*a[2])
static inline void normal(P p,float*x,float*y,float*z){
 float r=(p.d<0?-1.f:1.f)/sqrtf(.000001f+p.x*p.x+p.y*p.y+p.d*p.d);
 *x=p.x*r;*y=p.y*r;*z=p.d*r;
}
__declspec(dllexport) void image(Part*parts,int N,int W,int H,float px,float*cam,U*out,U*tex,U*shadow,int fluid){
 int L=W*H;P *buf=calloc((fluid?3:1)*L,sizeof(P));if(!buf)return;
 int maxv=0;for(int k=0;k<N;k++)maxv=maxi(maxv,parts[k].n);
 V* v=malloc(sizeof(V)*maxv);if(!v){free(buf);return;}
 for(int k=0;k<N;k++){
  Part p=parts[k];float *t=p.T,T[12];int type=p.kind;
  for(int a=0;a<3;a++)for(int b=0;b<4;b++)
   T[4*a+b]=cam[a*4]*t[b]+cam[4*a+1]*t[4+b]+cam[4*a+2]*t[8+b]+(b==3?cam[4*a+3]:0);
  float *A=T,*B=T+4,*C=T+8;
  float lowx=W,highx=0,lowy=H,highy=0;
  for(int j=0;j<p.n;j++){
    V d=p.p[j];
    float x=(DOT(A,d.x,d.y,d.z)+A[3])*px+W*.5f;
    float y=H*.5f-(DOT(B,d.x,d.y,d.z)+B[3])*px;
    v[j]=(V){x,y,DOT(C,d.x,d.y,d.z)+C[3],DOT(A,d.nx,d.ny,d.nz),DOT(B,d.nx,d.ny,d.nz),DOT(C,d.nx,d.ny,d.nz),d.u,d.v};
    lowx=mn(lowx,x);highx=mx(highx,x);lowy=mn(lowy,y);highy=mx(highy,y);
    if((j&3)==0&&type!=8&&type!=9){
     float z=t[8]*d.x+t[9]*d.y+t[10]*d.z+t[11];
     int sx=(int)((x+px*z*(.32f*cam[0]+.18f*cam[1]-cam[2]))*.25f);
     int sy=(int)((y-px*z*(.32f*cam[4]+.18f*cam[5]-cam[6]))*.25f);
     if(sx>=0&&sx<W/4&&sy>=0&&sy<H/4)shadow[sx+sy*(W/4)]=255;
    }
  }
  if(highx<=0||highy<=0||lowx>=W-1||lowy>=H-1)continue;
  int layer=fluid&&type==8?1:fluid&&type==9?2:0;
  tris(v,p.f,p.m,buf+L*layer,W,H,k+1);
 }
 free(v);
 int a=maxi(1,(int)(px*1.6f)),b=maxi(2,(int)(px*7)),ds[2]={a,b};
 for(int j=0;j<H;j++)for(int i=0;i<W;i++){
  int pos=j*W+i;P p=buf[pos];U* o=out+pos*4;
  float r=o[0],g=o[1],bl=o[2],x,y,z;
  if(p.id){
   Part *m=parts+p.id-1;int typ=m->kind;
   normal(p,&x,&y,&z);
   float ao=0;
   if(i>=b&&j>=b&&i<W-b&&j<H-b){
    for(int d=0;d<2;d++){
     int step=ds[d];float s=step/px;
     for(int u=-1;u<2;u++)for(int v=-1;v<2;v++){
      if(!u&&!v)continue;
      P q=buf[pos+(u+v*W)*step];if(!q.id)continue;
      float dz=q.z-p.z;
      if(fabsf(dz)>47)continue;
      float len=sqrtf(s*s*(u*u+v*v)+dz*dz);
      ao+=sat((x*s*u-y*s*v+z*dz)/len-.055f)*lobe(len/22);
     }
    }
   }
   float side=sat(-x*.53f+y*.71f+z*.45f),fill=sat(x*.84f+y*.46f+.22f*z);
   float edge=sq(1-z),bands=boxes(x,y,z);
   float light=.43f+.115f*y+.139f*z+.435f*side+.145f*fill;
   float shine=18*bands+27*lobe((x+.32f)*10)*lobe((y-.4f)*10)+17*edge;
   float color[3]={m->rgb[0],m->rgb[1],m->rgb[2]};
   if(typ>=4&&typ<=6){
    int u=(int)(sat(p.u)*1535),v=(int)(sat(1-p.v)*863);
    U* t=tex+3*(1536*(v+864*(typ-4))+u);
    for(int b=0;b<3;b++)color[b]=t[b];
    shine*=1.28f;
   }
   if(typ==1)shine*=2.75f;
   if(typ==2){light=.54f+.46f*side+.17f*fill+.22f*y;shine=6+25*edge+((pos*16777619u ^ ((pos*21169u)>>13))%18)-9.f;}
   if(typ==3){light=.55f+.36f*side+.18f*fill+.08f*z;shine=5*edge;}
   if(typ==10){
    /* Grain and light embossing in material UV. Pattern stays on the sheet. */
    float u=p.u,v=p.v,h=mn(mn(u,128-u),mn(v,186-v));
    unsigned seed=(unsigned)(u*4.5f)*177113u^(unsigned)(v*6.2f)*119049u;
    seed=(seed^(seed>>11))*2246822519u;
    float fiber=(((seed>>21)&255)/255.f-.5f)*10.f;
    float t=cosf(2.78f*u+.36f*sinf(.7f*v))*cosf(2.78f*v);
    float mark=6*sinf(.65f*u+1.3f*v)+5*t+8*cosf(3.14159265f*h);
    float emboss=sat((9-h)*.7f)*mark+2.3f*t;
    light=.48f+.43f*side+.19f*fill+.123f*z+.035f*y;
    shine=fiber+emboss+4*edge;
   }
   if(typ==7){light=.35f+.5f*side+.26f*z+.3f*fill;shine*=2;}
   float amb=1-sat(.087f*ao)*.78f;
   r=(color[0]*light+shine)*amb;g=(color[1]*light+shine)*amb;bl=(color[2]*light+shine)*amb;
   o[3]=255;
  }
  if(fluid)for(int layer=2;layer>=1;layer--){
   P q=buf[pos+layer*L];if(!q.id||(p.id&&q.z<p.z+.02f))continue;
   normal(q,&x,&y,&z);
   float edge=sq(1-z),band=boxes(x,y,z);
   float line=0;
   if(i>0&&j>0&&i<W-1&&j<H-1){
    int steps[4]={-1,1,-W,W};
    for(int e=0;e<4;e++){P a=buf[pos+layer*L+steps[e]];if(!a.id||fabsf(a.z-q.z)>2.4)line+=.13f;}
   }
   float f=sat(.07f+edge*.36f+band*(layer==1?.46f:.64f));
   float l=(layer==2?-28.f:-12.f)+14*y+7*x-39*edge-line*108-16*lobe((z-.35f)*12)+17*lobe((y-.89f)*20);
   if(layer==2){
    int u=i+(int)(x*z*px*7),v=j-(int)(y*z*px*7);
    if(u>0&&v>0&&u<W&&v<H){
     U* b=out+4*(u+W*v);
     if(!b[3]&&!p.id){r=mix(r,b[0],.58f);g=mix(g,b[1],.58f);bl=mix(bl,b[2],.58f);}
    }
   }
   r=mix(r+l-3,255,f);g=mix(g+l,255,f);bl=mix(bl+l+1,255,f);o[3]=255;
  }
  o[0]=255*sat(r/255);o[1]=255*sat(g/255);o[2]=255*sat(bl/255);
 }
 free(buf);
}
