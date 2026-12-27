/* Binary syndrome-trellis codes (Filler, Judas, Fridrich 2011). Embeds m bits into the LSBs of n samples
   minimising sum of costs of flipped LSBs. Submatrix: h rows, keyed random columns with first and last bit set. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef uint64_t u64;
static u64 sm2(u64*s){u64 z=(*s+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void hhat(int h,int w,u64 key,uint32_t*col){u64 s=key^0x5743u;for(int i=0;i<w;i++){uint32_t c=(uint32_t)sm2(&s)&((1u<<h)-1);c|=1u|(1u<<(h-1));col[i]=c;}}
static int bw(int j,int n,int m){return (int)(((long long)(j+1)*n)/m-((long long)j*n)/m);}
/* returns total cost, -1 on failure. cover: bits x[n], cost rho[n] (inf = wet), msg[m]; out: y[n] */
double stc_embed(const uint8_t*x,const double*rho,int n,const uint8_t*msg,int m,int h,u64 key,uint8_t*y){
  if(m<=0||m>n)return -1; int S=1<<h; int wmax=(n+m-1)/m+1; uint32_t*col=malloc(wmax*4); hhat(h,wmax,key,col);
  double*c=malloc(S*8),*c2=malloc(S*8); uint8_t*path=malloc((size_t)n*S); /* path[i*S+s]=1 if flipped (y bit != x bit) chosen... store y bit */
  for(int s=0;s<S;s++)c[s]=INFINITY; c[0]=0; int i=0;
  for(int j=0;j<m;j++){int W=bw(j,n,m); int rows=m-j<h?m-j:h; uint32_t mask=(1u<<rows)-1;
    for(int k=0;k<W;k++,i++){uint32_t hc=col[k]&mask; double r0=x[i]?rho[i]:0, r1=x[i]?0:rho[i]; /* cost of y bit 0 / 1 */
      uint8_t*P=path+(size_t)i*S;
      for(int s=0;s<S;s++){double a=c[s]+r0,b=c[s^hc]+r1; if(a<=b){c2[s]=a;P[s]=0;}else{c2[s]=b;P[s]=1;}}
      double*t=c;c=c2;c2=t;}
    /* prune by message bit and shift */
    int mb=msg[j]&1; for(int s=0;s<S/2;s++)c2[s]=c[2*s+mb]; for(int s=S/2;s<S;s++)c2[s]=INFINITY; double*t=c;c=c2;c2=t;}
  double best=c[0]; if(!isfinite(best)){free(col);free(c);free(c2);free(path);return -1;}
  /* backtrack: state after all blocks is 0 (shifted). reverse */
  int s=0; i=n;
  for(int j=m-1;j>=0;j--){int W=bw(j,n,m); int rows=m-j<h?m-j:h; uint32_t mask=(1u<<rows)-1; int mb=msg[j]&1;
    s=(2*s+mb)&(S-1);
    for(int k=W-1;k>=0;k--){i--; uint8_t b=path[(size_t)i*S+s]; y[i]=b; if(b)s^=col[k]&mask;}}
  free(col);free(c);free(c2);free(path); return best;}
void stc_extract(const uint8_t*y,int n,int m,int h,u64 key,uint8_t*msg){int wmax=(n+m-1)/m+1;uint32_t*col=malloc(wmax*4);hhat(h,wmax,key,col);
  memset(msg,0,m);int i=0;for(int j=0;j<m;j++){int W=bw(j,n,m);int rows=m-j<h?m-j:h;uint32_t mask=(1u<<rows)-1;
    for(int k=0;k<W;k++,i++)if(y[i]&1){uint32_t hc=col[k]&mask;for(int r=0;r<rows;r++)if(hc>>r&1)msg[j+r]^=1;}}free(col);}
