// Off-screen triangle rasterization for research video data on compute-only nodes.
// One camera, a directional shadow atlas and a second camera reflected across the water.
// The renderer has no access to rules, actions, scores or model parameters.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <algorithm>
using u64=unsigned long long;
using v3=float3;
using v4=float4;
using v2=float2;
#define FN __device__ __forceinline__
#define CHECK(f) do { cudaError_t e=(f);if (e!=cudaSuccess) {fprintf(stderr,"render %d %s\n",__LINE__,cudaGetErrorString(e));return __LINE__;} }while(false)
constexpr float PI=3.14159265358979323846f;
constexpr int W=640;
constexpr int LW=1920;
constexpr int MIP=10;
constexpr int MAXT=900000;
constexpr int MAXI=420;
constexpr float SURFACE=-.205f;
struct Vertex {v3 p,n;v2 uv;};
struct Face {Vertex a,b,c;v4 props;};
struct Material {v4 color;v4 shader;v4 effects;};
struct Instance {v4 a,b,c;v4 range;};
struct Camera {v4 eye,r,u,f,light,lr,lu,radiance,ambient,options;};
struct Maps {cudaTextureObject_t alb,norm,sky;};
static_assert(sizeof(Vertex)==32 && sizeof(Face)==112 && sizeof(Instance)==64 && sizeof(Camera)==160 && sizeof(Material)==48);
FN v3 v(float x){return {x,x,x};}
FN v3 xyz(v4 a){return {a.x,a.y,a.z};}
FN v3 operator+(v3 a,v3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
FN v3 operator-(v3 a,v3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
FN v3 operator-(v3 a){return {-a.x,-a.y,-a.z};}
FN v3 operator*(v3 a,v3 b){return {a.x*b.x,a.y*b.y,a.z*b.z};}
FN v3 operator*(v3 a,float b){return {a.x*b,a.y*b,a.z*b};}
FN v3 operator*(float b,v3 a){return a*b;}
FN v3 operator/(v3 a,v3 b){return {a.x/b.x,a.y/b.y,a.z/b.z};}
FN v3 operator/(v3 a,float b){return a*(1.f/b);}
FN v2 operator+(v2 a,v2 b){return {a.x+b.x,a.y+b.y};}
FN v2 operator-(v2 a,v2 b){return {a.x-b.x,a.y-b.y};}
FN v2 operator*(v2 a,float b){return {a.x*b,a.y*b};}
FN float sq(float x){return x*x;}
FN float dot(v3 a,v3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
FN float sat(float x){return __saturatef(x);}
FN v3 sat(v3 a){return {sat(a.x),sat(a.y),sat(a.z)};}
FN v3 cross(v3 a,v3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
FN v3 unit(v3 a){return a*rsqrtf(fmaxf(1.e-23f,dot(a,a)));}
FN v3 mix(v3 a,v3 b,float t){return a+(b-a)*t;}
FN float pow5(float x){return sq(sq(x))*x;}
FN float az(float v){return v-floorf(v);}
FN v3 reflect(v3 d,v3 n){return d-n*(2.f*dot(n,d));}
FN float smooth(float a,float b,float x){float t=sat((x-a)/(b-a));return t*t*(3.f-2.f*t);}
FN float depth(u64 item){return __uint_as_float(item>>32);}
FN int which(u64 item){return (int)(item&0xffffffffull);}
FN bool valid(u64 item){return which(item)>=0;}
FN v3 mv(const Instance& ag,v3 v){return {dot(xyz(ag.a),v),dot(xyz(ag.b),v),dot(xyz(ag.c),v)};}
FN Vertex world(const Vertex& a,const Instance& ag,v3 s){
    v3 p=mv(ag,a.p);
    return {{p.x+ag.a.w,p.y+ag.b.w,p.z+ag.c.w},unit(mv(ag,a.n*s)),a.uv};
}
__global__ void assemble(const Face* __restrict__ lib,const Instance* __restrict__ transforms,int size,Face* __restrict__ faces,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int lo=0,hi=size;
    while(lo+1<hi){int m=(hi+lo)>>1; if(transforms[m].range.y<=i)lo=m;else hi=m;}
    auto inst=transforms[lo];
    int j=(int)inst.range.x+i-(int)inst.range.y;
    Face f=lib[j];
    v3 a=xyz(inst.a),b=xyz(inst.b),c=xyz(inst.c);
    v3 scales=v(1.f)/(a*a+b*b+c*c+v(1.e-14f)); // R times a diagonal scale
    f.a=world(f.a,inst,scales);f.b=world(f.b,inst,scales);f.c=world(f.c,inst,scales);
    if(inst.range.w>0.f)f.props.y=inst.range.w;
    v2 uv=f.b.uv-f.a.uv,uv1=f.c.uv-f.a.uv;
    v3 cr=cross(f.b.p-f.a.p,f.c.p-f.a.p);
    float ar=fabsf(uv.x*uv1.y-uv.y*uv1.x)*rsqrtf(fmaxf(1.e-21f,dot(cr,cr)));
    f.props.z=sqrtf(ar);
    faces[i]=f;
}
template<int pass> FN v3 project(v3 p,const Camera& cam,int side){
    if(pass==1)return {side*.5f+cam.lr.w*dot(p,xyz(cam.lr)),side*.5f+cam.lr.w*dot(p,xyz(cam.lu)),26.f-dot(p,xyz(cam.light))};
    if(pass==2)p.z=2.f*SURFACE-p.z;
    p=p-xyz(cam.eye);
    float d=dot(p,xyz(cam.f)),s=cam.eye.w*side/d;
    return {side*.5f+s*dot(p,xyz(cam.r)),side*.5f-s*dot(p,xyz(cam.u)),d};
}
template<int pass> __global__ void raster(const Face* __restrict__ faces,int n,Camera cam,int size,u64* __restrict__ buffer){
    int thread=blockIdx.x*blockDim.x+threadIdx.x;
    int i=thread/32;int lane=thread&31;
    if(i>=n)return;
    const Face& face=faces[i];
    int flags=(int)face.props.w;
    if((flags&1)&&pass!=1)return; // outside camera, casts shadows only
    if((flags&2)&&pass==1)return;
    if(pass==2&&fmaxf(face.a.p.z,fmaxf(face.b.p.z,face.c.p.z))<=SURFACE)return;
    v3 a=project<pass>(face.a.p,cam,size),b=project<pass>(face.b.p,cam,size),c=project<pass>(face.c.p,cam,size);
    if(a.z<=.05f||b.z<=.05f||c.z<=.05f)return;
    int u0=max(0,__float2int_rd(fminf(a.x,fminf(b.x,c.x)))),v0=max(0,__float2int_rd(fminf(a.y,fminf(b.y,c.y))));
    int w=min(size-1,__float2int_rd(fmaxf(a.x,fmaxf(b.x,c.x))))-u0+1;
    int h=min(size-1,__float2int_rd(fmaxf(a.y,fmaxf(b.y,c.y))))-v0+1;
    float dx=b.x-a.x,dy=b.y-a.y,ex=c.x-a.x,ey=c.y-a.y;
    float area=dx*ey-dy*ex;
    if(w<=0||h<=0||fabsf(area)<1.e-7f)return;
    float norm=1.f/area;
    for(int t=lane;t<w*h;t+=32){
        int j=t/w;int x=u0+t-j*w,y=v0+j;
        float X=x+.5f-a.x,Y=y+.5f-a.y;
        float u=(X*ey-Y*ex)*norm,vv=(Y*dx-X*dy)*norm,l=1.f-u-vv;
        if(fminf(l,fminf(u,vv))<-2.e-6f)continue;
        float d=pass==1?l*a.z+u*b.z+vv*c.z:1.f/(l/a.z+u/b.z+vv/c.z);
        atomicMin(&buffer[y*size+x],(u64(__float_as_uint(d))<<32)|u64(i));
    }
}
FN v3 sky(const Camera& cam,Maps tex,v3 dir){
    float u=.5f+atan2f(dir.y,dir.x)*.159154943f+cam.options.z;
    float v0=.5f-asinf(fminf(.99999f,fmaxf(-.99999f,dir.z)))*.318309886f;
    v3 light=xyz(tex2DLayered<float4>(tex.sky,u,v0,int(cam.options.y)));
    return light*cam.ambient.w;
}
__constant__ float2 disk[16]={{.153f,.127f},{-.285f,.089f},{.175f,-.284f},{-.063f,.428f},{-.31f,-.33f},{.53f,.102f},{-.51f,.351f},{.055f,-.65f},{.415f,.529f},{-.704f,-.213f},{.73f,-.382f},{-.234f,.778f},{-.428f,-.742f},{.931f,.254f},{-.896f,.417f},{.421f,-.902f}};
FN float visibleLight(const Camera& cam,const u64* shadow,v3 p,v3 n,float spread=1.f){
    v3 item=project<1>(p+n*.0062f,cam,LW);
    int ix=int(item.x),iy=int(item.y);
    if(ix<10||iy<10||ix>=LW-10||iy>=LW-10)return 1.f;
    float dep=item.z-.0042f;
    u64 b=shadow[iy*LW+ix];
    float radius=1.52f+fminf(3.2f,valid(b)?2.1f*fmaxf(0.f,item.z-depth(b)):0.f);
    float angle=dot(n,xyz(cam.light));
    float gx=-dot(n,xyz(cam.lr))/(fmaxf(.28f,angle)*cam.lr.w);
    float gy=-dot(n,xyz(cam.lu))/(fmaxf(.28f,angle)*cam.lr.w);
    float hit=0;
    #pragma unroll
    for(int k=0;k<12;k++){
        v2 offset=disk[k]*radius*spread;
        int x=int(item.x+offset.x),y=int(item.y+offset.y);
        u64 z=shadow[y*LW+x];
        float t=dep-(gx*(x+.5f-item.x)+gy*(y+.5f-item.y));
        hit+=float(!valid(z)||depth(z)>=t);
    }
    return hit/12.f;
}
FN v3 ray(const Camera& cam,float x,float y,int n){
    float inv=1.f/(cam.eye.w*n);
    return xyz(cam.f)+xyz(cam.r)*((x-n*.5f)*inv)-xyz(cam.u)*((y-n*.5f)*inv);
}
FN float ao(const Camera& cam,const u64* buf,v3 p,v3 n,int x,int y,int side,float i){
    float a=0.f;
    float step=side*(.018f+.002f*sat(1.f-i*.05f));
    #pragma unroll
    for(int k=0;k<16;k++){
        v2 dir=disk[k];
        float m=step*(.42f+.103f*k);
        int u=min(side-1,max(0,__float2int_rn(x+dir.x*m))),v0=min(side-1,max(0,__float2int_rn(y+dir.y*m)));
        u64 b=buf[v0*side+u];if(!valid(b))continue;
        v3 rel=xyz(cam.eye)+ray(cam,u+.5f,v0+.5f,side)*depth(b)-p;
        float q=dot(rel,rel);
        a+=sat((dot(rel,n)-.005f)*rsqrtf(q+1.e-6f))*(1.f-smooth(.002f,.25f,q));
    }
    return fmaxf(.24f,1.f-a*.162f);
}
FN v3 lookup(const Face& face,v3 p,v3 &normal,v2 &uv){
    v3 e=face.b.p-face.a.p,f=face.c.p-face.a.p,d=p-face.a.p;
    v3 cr=cross(e,f);
    float inv=1.f/fmaxf(1.e-24f,dot(cr,cr));
    float b=dot(cr,cross(d,f))*inv;
    float c=dot(cr,cross(e,d))*inv;
    float a=1.f-b-c;
    normal=unit(face.a.n*a+face.b.n*b+face.c.n*c);
    uv=face.a.uv*a+face.b.uv*b+face.c.uv*c;
    return unit(cr);
}
FN v3 hdrLight(const Camera& cam,Maps tex,v3 n,v3 reflection,float rough) {
    v3 h=sky(cam,tex,reflection);
    h=h/(v(1.f)+h*.32f);
    return mix(h,xyz(cam.ambient)*1.5f,smooth(.06f,.7f,rough));
}
FN v3 shade(const Camera& cam,Maps tex,v3 p,v3 V,const Face& face,Material mat,const u64* buf,const u64* shadow,int x,int y,int size,float dep,bool reflected){
    v3 N;v2 st;
    v3 geom=lookup(face,p,N,st);
    if(dot(N,V)<0)N=-N;
    if(dot(geom,V)<0)geom=-geom;
    v3 macro=N,albedo=xyz(mat.color);
    float rough=mat.shader.x,metal=mat.shader.y,cavity=1.f;
    int surface=int(mat.color.w);
    if(surface>=0){
        float lod=fminf(8.f,fmaxf(0.f,log2f(fmaxf(1.e-4f,face.props.z*dep*1024.f/(cam.eye.w*size*fmaxf(.4f,dot(V,geom)))))-.25f));
        v4 t=tex2DLayeredLod<float4>(tex.alb,st.x,st.y,surface,lod);
        v4 u=tex2DLayeredLod<float4>(tex.norm,st.x,st.y,surface,lod);
        albedo=albedo*xyz(t)*xyz(t);
        rough=fminf(.96f,fmaxf(.08f,u.w*rough));
        cavity=.4f+.6f*t.w;
        if(mat.shader.z>.001f){
            v2 du=face.b.uv-face.a.uv,dv=face.c.uv-face.a.uv;
            float sign=du.x*dv.y-du.y*dv.x<0.f?-1.f:1.f;
            v3 tangent=unit(((face.b.p-face.a.p)*dv.y-(face.c.p-face.a.p)*du.y)*sign);
            tangent=unit(tangent-N*dot(N,tangent));
            v3 bitan=cross(N,tangent)*sign*(dot(N,unit(cross(face.b.p-face.a.p,face.c.p-face.a.p)))<0.f?-1.f:1.f);
            N=unit(N+(tangent*(u.x*2.f-1.f)+bitan*(u.y*2.f-1.f))*mat.shader.z);
        }
    }
    v3 L=xyz(cam.light),H=unit(L+V);
    float occlusion=reflected?.86f:ao(cam,buf,p,macro,x,y,size,dep);
    float nl=sat(dot(N,L)),nv=fmaxf(.08f,dot(N,V)),nh=sat(dot(N,H)),hv=sat(dot(H,V));
    float sun=nl>.001f?visibleLight(cam,shadow,p,geom):0.f;
    float a=sq(rough),a2=sq(a),k=sq(rough+1.f)*.125f;
    float D=a2/(PI*sq(nh*nh*(a2-1.f)+1.f)+.000001f);
    float G=(nv*(1.f-k)+k)*(nl*(1.f-k)+k);
    v3 f0=mix(v(.043f),sat(albedo),metal);
    v3 F=f0+(v(1.f)-f0)*pow5(1.f-hv);
    v3 spec=F*(D/(4.f*G+.0001f));
    v3 irr=albedo*(1.f-metal)*(.318309886f);
    v3 direct=(irr+spec)*xyz(cam.radiance)*(nl*sun);
    v3 amb=mix(v(.18f)+albedo*.09f,xyz(cam.ambient),sat(.55f+N.z*.45f));
    float fake=sat(dot(unit(v3{.28f,-.55f,.81f}),N));
    if(cam.options.x<.5f){
        // Diffuse light spilling from the open loading dock and skylights.
        amb=amb*(.82f+.28f*fake+.15f*smooth(2.f,-3.f,p.x));
    }
    v3 rb=reflect(-V,N);
    v3 ks=f0+(v(1.f)-f0)*(pow5(1.f-nv)*(1.f-rough));
    v3 env=hdrLight(cam,tex,N,rb,rough);
    if(cam.options.x<.5f){
        float dist=fminf(4.13f-fabsf(p.x),4.487f-p.y);
        amb=amb*(.50f+.5f*smooth(-.42f,1.3f,dist+.46f*p.z));
        if(p.z<.01f){
           float tyre=.0f;
           for(int k=-1;k<=1;k+=2){
                float dr=fabsf(fabsf(p.x+.51f*__sinf(.72f*p.y+.14f)+1.6f*k)-.49f);
                tyre+=.16f*(1.f-smooth(.05f,.16f,dr));
           }
           direct=direct*(1.f-tyre);
           amb=amb*(1.f-tyre);
        }
    }
    v3 indirect=albedo*amb*(1.f-.63f*metal)+ks*env*mix(v(.91f),v(.35f),rough);
    v3 lit=(direct*(.68f+.32f*occlusion)+indirect*occlusion)*cavity+albedo*mat.shader.w;
    return lit;
}
// Band-limited stationary waves. Directional gradients come from the derivative of a
// continuous random height field, so repeated frames and alternate rules share the same water.
FN unsigned tea(int x,int y){
 unsigned k=unsigned(x)*0xb5297a4du+unsigned(y)*0x68e31da4u;
 k^=k>>15;k*=0x1b56c4e9u;k^=k>>16;k*=0xa993d321u;k^=k>>16;return k;
}
FN float wave(int x,int y){return float(tea(x,y)&65535u)*(1.f/32767.5f)-1.f;}
FN v3 gradient(float x,float y) {
 int i=__float2int_rd(x),j=__float2int_rd(y);
 float u=x-i,vv=y-j,s=u*u*(3.f-2.f*u),t=vv*vv*(3.f-2.f*vv);
 float a=wave(i,j),b=wave(i+1,j),c=wave(i,j+1),d=wave(i+1,j+1);
 float k=a-b-c+d;
 return {6.f*u*(1.f-u)*(b-a+t*k),6.f*vv*(1.f-vv)*(c-a+s*k),a+s*(b-a)+t*(c-a+s*k)};
}
FN v3 water(const Camera& cam, Maps tex,const Face* faces,const Material* mats,const u64* mirror,const u64* shadow,v3 p,v3 V,int x,int y,int size) {
    float u=p.x,v=p.y;
    float seed=cam.options.z*34.f;
    v3 longwave=gradient(.91f*u+.15f*v+seed,1.47f*v-.13f*u);
    float a=u+.184f*longwave.z+seed;
    float b=v+.059f*longwave.z+.038f*__sinf(4.83f*u+seed);
    v3 swell=gradient(3.56f*a+1.14f*b,-1.51f*a+6.18f*b);
    v3 chop=gradient(7.28f*a-3.36f*b,3.75f*a+16.04f*b+1.94f*longwave.z);
    v3 glint=gradient(15.75f*u+3.61f*v,-4.17f*u+36.09f*v+seed+1.17f*swell.z);
    v3 micro=gradient(24.78f*u+17.72f*v,-13.99f*u+75.91f*v+seed);
    float amp=.88f+.33f*longwave.z;
    v3 slope=longwave*.006f+(swell*.022f+chop*.024f+glint*.018f+micro*.009f)*amp;
    float r=longwave.z,t=swell.z,s=glint.z;
    v3 normal=unit(v3{.77f*slope.x,1.38f*slope.y,1.f});
    v3 R=reflect(-V,normal);
    v3 shine=sky(cam,tex,R);shine=shine/(v3{1.f,1.f,1.f}+shine*.021f);
    int ix=min(W-1,max(0,int((x+.5f)*W/size+normal.x*156.f)));
    int iy=min(W-1,max(0,int((y+.5f)*W/size-normal.y*145.f)));
    u64 entry=mirror[iy*W+ix];
    if(valid(entry)){
        const Face& f=faces[which(entry)];
        v3 q=xyz(cam.eye)+ray(cam,ix+.5f,iy+.5f,W)*depth(entry);
        q.z=2.f*SURFACE-q.z;
        v3 vv=xyz(cam.eye);vv.z=2.f*SURFACE-vv.z;
        if(q.z>SURFACE)shine=mix(shine,shade(cam,tex,q,unit(vv-q),f,mats[int(f.props.x)],mirror,shadow,ix,iy,W,depth(entry),true),.89f);
    }
    float light=visibleLight(cam,shadow,p,v3{0.f,0.f,1.f},1.4f);
    float co=sat(dot(V,normal));
    float fr=.071f+.89f*pow5(1.f-co);
    float edge=fmaxf(0.f,fminf(p.y-.061f,3.79f-p.y));
    float shore=.14f+.86f*smooth(-.11f,.89f,edge+.14f*t);
    v3 deep=mix(v3{.011f,.077f,.061f},v3{.014f,.043f,.063f},cam.options.w);
    float ndl=sat(dot(normal,xyz(cam.light)));
    float spec=__powf(sat(dot(R,xyz(cam.light))),170.f);
    return deep*(.23f+.77f*light*ndl)*(.96f+.11f*r+.09f*t)*shore+shine*(fr+.019f*s)*(.75f+.25f*shore)+xyz(cam.radiance)*(spec*.55f*light);
}
FN v3 tonemap(v3 c){
 c=sat((c*(c*2.51f+v(.03f)))/(c*(c*2.43f+v(.59f))+v(.14f)));
 return {__powf(c.x,.45454545f),__powf(c.y,.45454545f),__powf(c.z,.45454545f)};
}
template<int SS> __global__ void composite(Camera cam,Maps tex,const Face* __restrict__ faces,const Material* __restrict__ materials,const u64* __restrict__ buf,const u64* __restrict__ shadow,const u64* __restrict__ mirror,uchar4* dst){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=W*W)return;
    int px=i%W,py=i/W;
    constexpr int size=W*SS;
    v3 out=v(0);int id=0;
    #pragma unroll 1
    for(int s=0;s<SS*SS;s++){
        int x=px*SS+s%SS,y=py*SS+s/SS;
        v3 d=ray(cam,x+.5f,y+.5f,size),V=unit(-d);
        u64 rec=buf[y*size+x];
        float z=valid(rec)?depth(rec):1.e3f;
        v3 p=xyz(cam.eye)+d*z;
        v3 a=v(0);
        if(cam.options.x>.5f&&p.z<SURFACE){
            p=xyz(cam.eye)+d*((SURFACE-cam.eye.z)/d.z);
            a=water(cam,tex,faces,materials,mirror,shadow,p,V,x,y,size);
        }else if(valid(rec)){
            const Face& f=faces[which(rec)];
            a=shade(cam,tex,p,V,f,materials[int(f.props.x)],buf,shadow,x,y,size,z,false);
            if(!s)id=int(f.props.y);
        }else a=sky(cam,tex,d);
        out=out+a;
    }
    float vignette=1.f-.23f*(sq((px-319.5f)/640.f)+sq((py-319.5f)/640.f));
    v3 fc=tonemap((out*(cam.radiance.w*vignette/(SS*SS)))*v3{1.015f,.996f,.975f});
    float luma=dot(fc,v3{.262f,.677f,.061f});
    float sensor=wave(px,py)*(.0039f+.0047f*sat(1.f-luma));
    fc=sat(mix(v(luma),fc,.929f)*.985f+v(.007f+sensor));
    dst[i]=make_uchar4(__float2uint_rn(255*fc.z),__float2uint_rn(255*fc.y),__float2uint_rn(255*fc.x),id);
}
static Face *lib=nullptr,*faces=nullptr;
static Material* materials=nullptr;
static Instance* obj=nullptr;
static u64 *depths=nullptr,*shadows=nullptr,*mirror=nullptr;
static uchar4* pix=nullptr;
static int maxfaces=0;
static Maps maps;
static cudaMipmappedArray_t mip[2];
static cudaArray_t heavens;
extern "C" int initialize(int device,const void* geometry,int count,const void* mat,int mat_count,const void* sky,int numSky){
    CHECK(cudaSetDevice(device));
    maxfaces=count;
    CHECK(cudaMalloc(&lib,sizeof(Face)*count));CHECK(cudaMemcpy(lib,geometry,sizeof(Face)*count,cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&materials,sizeof(Material)*mat_count));CHECK(cudaMemcpy(materials,mat,sizeof(Material)*mat_count,cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&faces,sizeof(Face)*MAXT));CHECK(cudaMalloc(&obj,sizeof(Instance)*MAXI));
    CHECK(cudaMalloc(&depths,sizeof(u64)*4*W*W));CHECK(cudaMalloc(&shadows,sizeof(u64)*LW*LW));CHECK(cudaMalloc(&mirror,sizeof(u64)*W*W));
    CHECK(cudaMalloc(&pix,sizeof(uchar4)*W*W));
    auto desc=cudaCreateChannelDesc<uchar4>();
    auto chan=cudaCreateChannelDesc<float4>();
    auto extent=make_cudaExtent(1024,512,numSky);
    CHECK(cudaMalloc3DArray(&heavens,&chan,extent,cudaArrayLayered));
    cudaMemcpy3DParms p={};
    p.srcPtr=make_cudaPitchedPtr(const_cast<void*>(sky),1024*16,1024,512);
    p.dstArray=heavens;p.extent=extent;p.kind=cudaMemcpyHostToDevice;
    CHECK(cudaMemcpy3D(&p));
    cudaResourceDesc rd={}; rd.resType=cudaResourceTypeArray;rd.res.array.array=heavens;
    cudaTextureDesc set={};set.readMode=cudaReadModeElementType;set.normalizedCoords=1;set.filterMode=cudaFilterModeLinear;set.addressMode[0]=cudaAddressModeWrap;set.addressMode[1]=cudaAddressModeClamp;
    CHECK(cudaCreateTextureObject(&maps.sky,&rd,&set,nullptr));
    return 0;
}
extern "C" int texture_level(int whichMap,int resolution,int level,int layers,void* source){
    cudaExtent ext=make_cudaExtent(resolution,resolution,layers);
    if(!level){
        auto desc=cudaCreateChannelDesc<uchar4>();
        CHECK(cudaMallocMipmappedArray(&mip[whichMap],&desc,ext,MIP+1,cudaArrayLayered));
        cudaResourceDesc res={};res.resType=cudaResourceTypeMipmappedArray;res.res.mipmap.mipmap=mip[whichMap];
        cudaTextureDesc set={};
        set.normalizedCoords=1;set.readMode=cudaReadModeNormalizedFloat;
        set.addressMode[0]=set.addressMode[1]=cudaAddressModeWrap;set.filterMode=cudaFilterModeLinear;
        set.mipmapFilterMode=cudaFilterModeLinear;set.maxMipmapLevelClamp=MIP;
        CHECK(cudaCreateTextureObject(whichMap==0?&maps.alb:&maps.norm,&res,&set,nullptr));
    }
    cudaArray_t dest;
    CHECK(cudaGetMipmappedArrayLevel(&dest,mip[whichMap],level));
    cudaMemcpy3DParms read={};
    read.srcPtr=make_cudaPitchedPtr(source,resolution*4,resolution,resolution);
    read.dstArray=dest;read.extent=ext;read.kind=cudaMemcpyHostToDevice;
    CHECK(cudaMemcpy3D(&read));
    return 0;
}
extern "C" int draw(const Camera* camera,const Instance* data,int count,int n,int aa,void* result){
    if(count<1||count>MAXI||n>MAXT||n<1||aa<1||aa>2)return -1;
    for(int i=0;i<count;i++){
        auto x=data[i].range;
        if(x.x<0||x.x+x.z>maxfaces||x.y+x.z>n||x.y<0)return -2;
    }
    Camera cam=*camera;int side=W*aa;
    CHECK(cudaMemcpy(obj,data,sizeof(Instance)*count,cudaMemcpyHostToDevice));
    assemble<<<(n+255)/256,256>>>(lib,obj,count,faces,n);
    CHECK(cudaMemset(depths,0xff,side*side*8));
    CHECK(cudaMemset(shadows,0xff,LW*LW*8));
    raster<1><<<(n+3)/4,128>>>(faces,n,cam,LW,shadows);
    raster<0><<<(n+3)/4,128>>>(faces,n,cam,side,depths);
    if(cam.options.x>.5f){
       CHECK(cudaMemset(mirror,0xff,W*W*8));
       raster<2><<<(n+3)/4,128>>>(faces,n,cam,W,mirror);
    }
    if(aa==1)composite<1><<<W*W/128,128>>>(cam,maps,faces,materials,depths,shadows,mirror,pix);
    else composite<2><<<W*W/128,128>>>(cam,maps,faces,materials,depths,shadows,mirror,pix);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(result,pix,W*W*4,cudaMemcpyDeviceToHost));
    return 0;
}
