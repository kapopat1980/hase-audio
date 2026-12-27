/* Embedding schemes, structural detectors and feature extractor. 16-bit mono PCM. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "stc.c"
typedef int16_t s16; typedef uint64_t u64;
/* --- splitmix/xoshiro for experiments; hase.py uses an AES-CTR keystream for u_i --- */
static u64 sm(u64*s){u64 z=(*s+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static double U(u64*s){return ((sm(s)>>11)+0.5)*(1.0/9007199254740992.0);}
static inline s16 lsbm(s16 v,int b,u64*s){ if((v&1)==b) return v; if(v==32767) return 32766; if(v==-32768) return -32767; return (sm(s)>>63)? v+1:v-1;}
static inline s16 lsbr(s16 v,int b){return (v&~1)|b;}
static void perm(int*p,int n,u64*s){for(int i=0;i<n;i++)p[i]=i;for(int i=n-1;i>0;i--){int j=sm(s)%(i+1);int t=p[i];p[i]=p[j];p[j]=t;}}
/* integer activity of odd sample i from EVEN samples only: sum |second difference on even lattice| over 2W+... */
void activity(const s16*x,int n,int W,int32_t*a){ /* a[j] for sample 2j+1 */
  int m=n/2; int32_t*e=malloc(m*sizeof*e); 
  for(int j=0;j<m;j++){int l=j>0?x[2*j-2]:x[0],r=j<m-1?x[2*j+2]:x[2*m-2];e[j]=abs(l-2*x[2*j]+r);}
  for(int j=0;j<m;j++){int32_t s=0;for(int k=j-W+1;k<=j+W;k++){int q=k<0?0:k>=m?m-1:k;s+=e[q];}a[j]=s;}
  free(e);}
typedef struct{double k;int i;}ki; static int cmp(const void*a,const void*b){double d=((ki*)a)->k-((ki*)b)->k;return d<0?-1:d>0?1:((ki*)a)->i-((ki*)b)->i;}
static double wt(double a,int p){double b=a+1,w=1;while(p--)w*=b;return w;}
/* select nb odd samples by sequential Poisson sampling; u supplied by caller */
int select_odd(const s16*x,int n,int W,int p,const double*u,int nb,int*out){
  int m=n/2;int32_t*a=malloc(m*4);activity(x,n,W,a);ki*q=malloc(m*sizeof*q);int c=0;
  for(int j=0;j<m;j++){ if(u[j]<0)continue; q[c].k=u[j]/wt(a[j],p);q[c++].i=2*j+1;}
  qsort(q,c,sizeof*q,cmp); if(nb>c)nb=-1; for(int j=0;j<nb;j++)out[j]=q[j].i; free(a);free(q);return nb;}
#define NT 4096
static double TB[NT],TH[NT];static int tinit=0; /* beta and ternary entropy tabulated on ln(b) in [-60,60] */
static void mk(void){if(tinit)return;for(int t=0;t<NT;t++){double b=exp(-60+120.*t/(NT-1)),lo=1e-30,hi=1/3.;for(int k=0;k<110;k++){double m=.5*(lo+hi);if(m<b*log((1-2*m)/m))lo=m;else hi=m;}TB[t]=lo;TH[t]=-2*lo*log2(lo)-(1-2*lo)*log2(1-2*lo);}tinit=1;}
static double lk(const double*T,double lb){double q=(lb+60)/120*(NT-1);if(q<0)q=0;if(q>NT-1.001)q=NT-1.001;int k=(int)q;return T[k]+(q-k)*(T[k+1]-T[k]);}
/* scheme: 0 LSBR seq,1 LSBR rand,2 LSBM rand,3 LSBMR rand pairs,4 frame-entropy k=2 LSBR (original design),
   10+p HASE exponent p (p=0 uniform on odd lattice), 20 ideal-coding simulator (all samples, p=4 weights from cover) */
double frame_ent(const s16*f,int B){int lo=f[0],hi=f[0];for(int i=1;i<512;i++){if(f[i]<lo)lo=f[i];if(f[i]>hi)hi=f[i];}if(hi==lo)return 0;int h[64]={0};
  for(int i=0;i<512;i++){int b=(int)((double)(f[i]-lo)/(hi-lo)*B);if(b>=B)b=B-1;h[b]++;}double H=0;for(int b=0;b<B;b++)if(h[b]){double p=h[b]/512.;H-=p*log2(p);}return H;}
static int dc(const void*a,const void*b){double d=*(double*)a-*(double*)b;return d<0?-1:d>0;}
int frames_sel(const s16*x,int n,int*sel){int F=n/512;double*h=malloc(F*8),*g=malloc(F*8);for(int i=0;i<F;i++)g[i]=h[i]=frame_ent(x+512*i,32);qsort(g,F,8,dc);
  double pos=.6*(F-1);int k=(int)pos;double t=g[k]+(pos-k)*((k+1<F?g[k+1]:g[k])-g[k]);int c=0;for(int i=0;i<F;i++)if(h[i]>=t)sel[c++]=i;free(h);free(g);return c;}
int embed(const s16*x,int n,int scheme,int W,int nb,u64 seed,s16*y){u64 s=seed*7919+scheme+1;memcpy(y,x,n*2);
  if(scheme==0){for(int i=0;i<nb;i++)y[i]=lsbr(x[i],sm(&s)&1);return nb;}
  if(scheme==1||scheme==2){int*p=malloc(n*4);perm(p,n,&s);for(int i=0;i<nb;i++)y[p[i]]=scheme==1?lsbr(x[p[i]],sm(&s)&1):lsbm(x[p[i]],sm(&s)&1,&s);free(p);return nb;}
  if(scheme==3){int P=n/2;int*p=malloc(P*4);perm(p,P,&s);for(int i=0;i<nb/2;i++){int a=2*p[i],b=a+1;int m1=sm(&s)&1,m2=sm(&s)&1;int u=x[a],v=x[b];
     #define F(l,r) ((((l)>>1)+(r))&1)
     if(m1==(u&1)){ if(m2!=F(u,v)) y[b]=v+((sm(&s)>>63)&&v<32767||v==-32768?1:-1);} else {int z=(m2==F(u-1,v))?-1:1; if((u==32767&&z>0)||(u==-32768&&z<0))z=0; y[a]=u+z;}}free(p);return nb;}
  if(scheme==4){int*f=malloc(n);int c=frames_sel(x,n,f),k=0;for(int q=0;q<c&&k<nb;q++)for(int i=0;i<512&&k<nb;i++,k+=2){int j=f[q]*512+i;y[j]=(x[j]&~3)|(sm(&s)&3);}free(f);return k>=nb?nb:-1;}
  if(scheme>=10&&scheme<20){int m=n/2;double*u=malloc(m*8);for(int j=0;j<m;j++)u[j]=U(&s);int*o=malloc((nb+1)*4);int r=select_odd(x,n,W,scheme-10,u,nb,o);
     for(int i=0;i<r;i++)y[o[i]]=lsbm(x[o[i]],sm(&s)&1,&s);free(u);free(o);return r;}
  if(scheme==20){double*w=malloc(n*8),*pr=malloc(n*8);int*e=malloc(n*4);for(int i=0;i<n;i++){int l=i>0?x[i-1]:x[1],r=i<n-1?x[i+1]:x[n-2];e[i]=abs(l-2*x[i]+r);}
     double tot=0;for(int i=0;i<n;i++){double a=0;for(int k=i-W;k<=i+W;k++){int q=k<0?-k:k>=n?2*n-2-k:k;a+=e[q];}w[i]=wt(a,4);tot+=w[i];}
     mk();double mean=tot/n;for(int i=0;i<n;i++)w[i]=log(w[i]/mean); double lo=-50,hi=50;for(int k=0;k<32;k++){double m=.5*(lo+hi),h=0;for(int i=0;i<n;i++)h+=lk(TH,m+w[i]);if(h<nb)lo=m;else hi=m;}
     for(int i=0;i<n;i++)pr[i]=lk(TB,lo+w[i]);
     for(int i=0;i<n;i++){double u=U(&s);if(u<pr[i]&&x[i]<32767)y[i]++;else if(u<2*pr[i]&&x[i]>-32768)y[i]--;}free(w);free(pr);free(e);return nb;}
  if(scheme==21||scheme==22){ /* EXPLORATORY, not used in the paper: MiPOD-type table allocation with log-weights ln(mean|diff|+1). This is NOT the Gibbs allocation of a derivative cost; scheme 54 is the correct ternary simulator */
     int ord=scheme==21?2:3;double*w=malloc(n*8),*pr=malloc(n*8),*e=malloc(n*8);
     for(int i=0;i<n;i++){
#define X_(k) ((k)<0?x[-(k)]:(k)>=n?x[2*n-2-(k)]:x[k])
       e[i]=ord==2?fabs(X_(i-1)-2.0*X_(i)+X_(i+1)):fabs(-X_(i-1)+3.0*X_(i)-3.0*X_(i+1)+X_(i+2));}
     for(int i=0;i<n;i++){double a=0;int c=0;for(int k=i-W;k<=i+W;k++){int q=k<0?-k:k>=n?2*n-2-k:k;a+=e[q];c++;}w[i]=log(a/c+1);} /* w = -ln rho */
     mk();double lo=-50,hi=50;for(int k=0;k<40;k++){double m=.5*(lo+hi),h=0;for(int i=0;i<n;i++)h+=lk(TH,m+w[i]);if(h<nb)lo=m;else hi=m;}
     for(int i=0;i<n;i++)pr[i]=lk(TB,lo+w[i]);
     for(int i=0;i<n;i++){double u=U(&s);if(u<pr[i]&&x[i]<32767)y[i]++;else if(u<2*pr[i]&&x[i]>-32768)y[i]--;}free(w);free(pr);free(e);return nb;}
  if(scheme==30||scheme==31){ /* Random-lattice variant (Sect. 5.4, CNN only): keyed random lattice. map/modifiable split by a keyed coin per sample (31: per block of 2, keyed phase) */
     u64 ks=seed*104729+77; char*isM=malloc(n);
     if(scheme==30) for(int i=0;i<n;i++) isM[i]=sm(&ks)&1;
     else for(int i=0;i<n;i+=2){int b=sm(&ks)&1; isM[i]=b; if(i+1<n)isM[i+1]=!b;}
     int M=0;for(int i=0;i<n;i++)M+=isM[i]; int*mi=malloc(M*4);M=0;for(int i=0;i<n;i++)if(isM[i])mi[M++]=i;
     double*e=malloc(M*8),*cs=malloc((M+1)*8);for(int k=0;k<M;k++){int l=x[mi[k>0?k-1:k]],r=x[mi[k<M-1?k+1:k]];e[k]=abs(l-2*x[mi[k]]+r);}
     cs[0]=0;for(int k=0;k<M;k++)cs[k+1]=cs[k]+e[k];
     ki*q=malloc((n-M)*sizeof*q);int c=0,pos=-1;
     for(int i=0;i<n;i++){ if(isM[i]){pos++;continue;} int lo=pos-W+1,hi=pos+W;if(lo<0)lo=0;if(hi>M-1)hi=M-1; double a=cs[hi+1]-cs[lo];
        double u=U(&s); q[c].k=u/wt(a,4); q[c++].i=i;}
     qsort(q,c,sizeof*q,cmp); int r=nb<=c?nb:-1;
     for(int k=0;k<r;k++)y[q[k].i]=lsbm(x[q[k].i],sm(&s)&1,&s);
     free(isM);free(mi);free(e);free(cs);free(q);return r;}
  if((scheme>=40&&scheme<=49)||scheme==50||scheme==51){ /* real STC (h=10) with LSB matching. 40+p: activity cost (a+1)^-p; 50: derivative cost; 51: ideal binary simulator, p=4 */
     double*rho=malloc(n*8),*e=malloc(n*8);
     for(int i=0;i<n;i++){int l=i>0?x[i-1]:x[1],r=i<n-1?x[i+1]:x[n-2];e[i]=abs(l-2*x[i]+r);}
     for(int i=0;i<n;i++){double a=0;int c=0;for(int k=i-W;k<=i+W;k++){int q=k<0?-k:k>=n?2*n-2-k:k;a+=e[q];c++;}
        rho[i]=scheme==50?1.0/(a/c+1):scheme==51?pow(a+1,-4.0):pow(a+1,-(double)(scheme-40));}
     if(scheme==51){ /* binary Gibbs: p=1/(1+exp(lam*rho)); find lam for entropy nb */
        double lo=-60,hi=60; for(int it=0;it<60;it++){double m=.5*(lo+hi),H=0,lam=exp(m);for(int i=0;i<n;i++){double p=1/(1+exp(fmin(lam*rho[i],700)));if(p>1e-300&&p<1)H+=-p*log2(p)-(1-p)*log2(1-p);}if(H>nb)lo=m;else hi=m;}
        double lam=exp(.5*(lo+hi)); for(int i=0;i<n;i++){double p=1/(1+exp(fmin(lam*rho[i],700)));if(U(&s)<p)y[i]=lsbm(x[i],!(x[i]&1),&s);} free(rho);free(e);return nb;}
     int*pm=malloc(n*4);perm(pm,n,&s); uint8_t*xb=malloc(n),*yb=malloc(n),*msg=malloc(nb);double*rp=malloc(n*8);
     for(int i=0;i<n;i++){xb[i]=x[pm[i]]&1;rp[i]=rho[pm[i]];} for(int j=0;j<nb;j++)msg[j]=sm(&s)&1;
     double c=stc_embed(xb,rp,n,msg,nb,10,s,yb); int ret=c<0?-1:nb;
     if(ret>0)for(int i=0;i<n;i++)if(yb[i]!=xb[i]){int q=pm[i];y[q]=lsbm(x[q],yb[i],&s);}
     free(rho);free(e);free(pm);free(xb);free(yb);free(msg);free(rp);return ret;}
  if(scheme==52||scheme==53){ /* detectability-minimising binary allocation: beta*I/ln((1-b)/b)=const, I=(a+1)^-4; 52 real STC with rho=ln(1/b-1); 53 simulator */
     static double GB[NT];static int gi=0; if(!gi){for(int t=0;t<NT;t++){double tt=exp(-60+120.*t/(NT-1)),lo=1e-300,hi=.5-1e-15;for(int k=0;k<200;k++){double m=.5*(lo+hi);if(m/log((1-m)/m)<tt)lo=m;else hi=m;}GB[t]=lo;}gi=1;}
     double*lw=malloc(n*8),*e=malloc(n*8),*b=malloc(n*8);
     for(int i=0;i<n;i++){int l=i>0?x[i-1]:x[1],r=i<n-1?x[i+1]:x[n-2];e[i]=abs(l-2*x[i]+r);}
     for(int i=0;i<n;i++){double a=0;for(int k=i-W;k<=i+W;k++){int q=k<0?-k:k>=n?2*n-2-k:k;a+=e[q];}lw[i]=4*log(a+1);} /* ln(1/I) */
     double lo=-80,hi=80;for(int it=0;it<60;it++){double m=.5*(lo+hi),H=0;for(int i=0;i<n;i++){double p=lk(GB,m+lw[i]);if(p>1e-300)H+=-p*log2(p)-(1-p)*log2(1-p);}if(H<nb)lo=m;else hi=m;}
     for(int i=0;i<n;i++)b[i]=lk(GB,lo+lw[i]);
     if(scheme==53){for(int i=0;i<n;i++)if(U(&s)<b[i])y[i]=lsbm(x[i],!(x[i]&1),&s);free(lw);free(e);free(b);return nb;}
     for(int i=0;i<n;i++){double p=b[i]<1e-300?1e-300:b[i]>.5-1e-12?.5-1e-12:b[i]; b[i]=log(1/p-1);} /* cost */
     int*pm=malloc(n*4);perm(pm,n,&s); uint8_t*xb=malloc(n),*yb=malloc(n),*msg=malloc(nb);double*rp=malloc(n*8);
     for(int i=0;i<n;i++){xb[i]=x[pm[i]]&1;rp[i]=b[pm[i]];} for(int j=0;j<nb;j++)msg[j]=sm(&s)&1;
     double c=stc_embed(xb,rp,n,msg,nb,10,s,yb); int ret=c<0?-1:nb;
     if(ret>0)for(int i=0;i<n;i++)if(yb[i]!=xb[i]){int q=pm[i];y[q]=lsbm(x[q],yb[i],&s);}
     free(lw);free(e);free(b);free(pm);free(xb);free(yb);free(msg);free(rp);return ret;}
  if(scheme==54||scheme==55){ /* ternary Gibbs simulator: 54 derivative cost (Chen), 55 activity cost (a+1)^-4 */
     double*rho=malloc(n*8),*e=malloc(n*8);
     for(int i=0;i<n;i++){int l=i>0?x[i-1]:x[1],r=i<n-1?x[i+1]:x[n-2];e[i]=abs(l-2*x[i]+r);}
     for(int i=0;i<n;i++){double a=0;int c=0;for(int k=i-W;k<=i+W;k++){int q=k<0?-k:k>=n?2*n-2-k:k;a+=e[q];c++;}rho[i]=scheme==54?1.0/(a/c+1):pow(a+1,-4.0);}
     double lo=-80,hi=80,lam=1;for(int it=0;it<70;it++){double m=.5*(lo+hi),H=0;lam=exp(m);for(int i=0;i<n;i++){double z=exp(-fmin(lam*rho[i],700)),p=z/(1+2*z);if(p>1e-300)H+=-2*p*log2(p)-(1-2*p)*log2(1-2*p);}if(H>nb)lo=m;else hi=m;}
     lam=exp(.5*(lo+hi));for(int i=0;i<n;i++){double z=exp(-fmin(lam*rho[i],700)),p=z/(1+2*z),u=U(&s);if(u<p&&x[i]<32767)y[i]++;else if(u>=p&&u<2*p&&x[i]>-32768)y[i]--;}
     free(rho);free(e);return nb;}
  return -2;}
/* Sample pair analysis (Dumitrescu et al.), adjacent pairs, quadratic estimator */
double spa(const s16*x,int n){double P=0,X=0,Y=0,Z=0,Wc=0;for(int i=0;i+1<n;i++){int u=x[i],v=x[i+1];P++;
   if((u>>1)==(v>>1)&&u!=v)Wc++; if(u==v)Z++; if(((v&1)==0&&u<v)||((v&1)==1&&u>v))X++; if(((v&1)==0&&u>v)||((v&1)==1&&u<v))Y++;}
   double a=.5*(Wc+Z),b=2*X-P,c=Y-X; if(a==0)return b!=0?-c/b:0; double D=b*b-4*a*c;if(D<0)D=0;double r1=(-b+sqrt(D))/(2*a),r2=(-b-sqrt(D))/(2*a);return fabs(r1)<fabs(r2)?r1:r2;}
/* RS analysis, groups of 4, mask 0110 */
static int fl(int v,int m){return m==1?v^1:m==-1?(((v+1)^1)-1):v;}
static void rs(const s16*x,int n,int inv,double*R,double*S,double*Rm,double*Sm){static const int M[4]={0,1,1,0};*R=*S=*Rm=*Sm=0;int G=n/4;for(int g=0;g<G;g++){int v[4],a[4],b[4];for(int k=0;k<4;k++){v[k]=x[4*g+k];if(inv)v[k]^=1;a[k]=fl(v[k],M[k]);b[k]=fl(v[k],-M[k]);}
   #define V(q) (abs(q[0]-q[1])+abs(q[1]-q[2])+abs(q[2]-q[3]))
   int f=V(v),f1=V(a),f2=V(b);*R+=f1>f;*S+=f1<f;*Rm+=f2>f;*Sm+=f2<f;}*R/=G;*S/=G;*Rm/=G;*Sm/=G;}
double rsa(const s16*x,int n){double R,S,r,s,R1,S1,r1,s1;rs(x,n,0,&R,&S,&r,&s);rs(x,n,1,&R1,&S1,&r1,&s1);double d0=R-S,d1=R1-S1,m0=r-s,m1=r1-s1;double a=2*(d1+d0),b=m0-m1-d1-3*d0,c=d0-m0;double z;
   if(fabs(a)<1e-12)z=b!=0?-c/b:0;else{double D=b*b-4*a*c;if(D<0)D=0;double z1=(-b+sqrt(D))/(2*a),z2=(-b-sqrt(D))/(2*a);z=fabs(z1)<fabs(z2)?z1:z2;}return fabs(z-.5)<1e-9?0:z/(z-.5);}
/* features: d1,d2,d3 truncated histograms + joint d2 pairs, optionally lattice/activity aware */
#define T1 12
#define T2 4
#define J (2*T2+1)
int featdim(int aware){int b=3*(T1+1)+J*J; return aware? 2*3*(T1+1)*5 : b;}
static void basef(const s16*x,int n,double*f){int o=0;memset(f,0,sizeof(double)*featdim(0));double c=1.0/n;
   for(int i=3;i<n;i++){int d1=x[i]-x[i-1],d2=x[i]-2*x[i-1]+x[i-2],d3=x[i]-3*x[i-1]+3*x[i-2]-x[i-3],e2=x[i-1]-2*x[i-2]+x[i-3];
     int a=abs(d1);if(a<=T1)f[a]+=c;a=abs(d2);if(a<=T1)f[T1+1+a]+=c;a=abs(d3);if(a<=T1)f[2*(T1+1)+a]+=c; if(abs(d2)<=T2&&abs(e2)<=T2)f[3*(T1+1)+(d2+T2)*J+e2+T2]+=c;}}
/* aware: residual centred on odd / even samples, 5 activity classes set by even (resp. odd) lattice, 3 scales */
static void awf(const s16*x,int n,double*f){memset(f,0,sizeof(double)*featdim(1));int m=n/2;int32_t*a=malloc(m*4);
   for(int par=0;par<2;par++){const s16*z=par?x+1:x;int nn=par?n-1:n;activity(z,nn,4,a);int mm=nn/2;
     for(int j=2;j+2<mm;j++){int i=2*j+1;int r=2*z[i]-z[i-1]-z[i+1]; int r2=(16*z[i]-9*(z[i-1]+z[i+1])+(z[i-3]+z[i+3]));
       int cl=a[j]<8?0:a[j]<24?1:a[j]<72?2:a[j]<216?3:4; int q=abs(r);int sh=cl>0?cl-1:0; int b=q>>sh; int base=par*3*(T1+1)*5+cl*3*(T1+1); if(b<=T1)f[base+b]+=1./mm; b=abs(r2)>>(3+sh);if(b<=T1)f[base+T1+1+b]+=1./mm;
       b=q; if(b<=T1)f[base+2*(T1+1)+b]+=1./mm;}}free(a);}
void feats(const s16*x,int n,int aware,u64 seed,double*f){int d=featdim(aware);(aware?awf:basef)(x,n,f);
   /* calibration: difference to the same features after an extra full-rate LSBM re-embedding */
   s16*y=malloc(n*2);u64 s=seed;for(int i=0;i<n;i++)y[i]=lsbm(x[i],sm(&s)&1,&s);(aware?awf:basef)(y,n,f+d);for(int i=0;i<d;i++)f[d+i]=f[i]-f[d+i];free(y);}
/* HASE-informed features: samples ranked by the true selection weight (activity), six rank bins, odd (payload) vs even centres */
static int c32(const void*a,const void*b){int32_t x=*(int32_t*)a,y=*(int32_t*)b;return (x<y)-(x>y);}
int infdim(void){return 6*3*6;}
static void inff(const s16*x,int n,double*f){static const double Q[7]={0,.05,.1,.2,.4,.6,1.0001};double T[2][6][6];memset(T,0,sizeof T);int m=n/2-1;int32_t*a=malloc((m+2)*4),*s=malloc((m+2)*4);
  for(int par=0;par<2;par++){const s16*z=par?x+1:x;int nn=2*(m+0);activity(z,nn,4,a);memcpy(s,a,m*4);qsort(s,m,4,c32);int32_t th[6];for(int q=0;q<6;q++){int k=(int)(Q[q+1]*m);th[q]=q==5?-1:s[k<m?k:m-1];}double c[6]={0};
    for(int j=2;j+2<m;j++){int i=2*j+1;int q=0;while(q<5&&a[j]<th[q])q++;double r=abs(2*z[i]-z[i-1]-z[i+1]),r2=abs(16*z[i]-9*(z[i-1]+z[i+1])+z[i-3]+z[i+3])/16.;double sc=a[j]/8.+1;c[q]++;
      T[par][q][0]+=r/sc;T[par][q][1]+=r2/sc;T[par][q][2]+=r2*r2/(sc*sc);T[par][q][3]+=r<=1;T[par][q][4]+=r2<.1*sc;T[par][q][5]+=r2<.5*sc;}
    for(int q=0;q<6;q++)for(int k=0;k<6;k++)T[par][q][k]/=c[q]+1e-9;}
  int o=0;for(int q=0;q<6;q++)for(int k=0;k<6;k++){f[o++]=T[0][q][k];f[o++]=T[1][q][k];f[o++]=T[0][q][k]-T[1][q][k];}free(a);free(s);}
void infeats(const s16*x,int n,u64 seed,double*f){int d=infdim();inff(x,n,f);s16*y=malloc(n*2);u64 s=seed;for(int i=0;i<n;i++)y[i]=lsbm(x[i],sm(&s)&1,&s);inff(y,n,f+d);for(int i=0;i<d;i++)f[d+i]=f[i]-f[d+i];free(y);}
