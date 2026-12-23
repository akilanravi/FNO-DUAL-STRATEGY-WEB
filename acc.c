#include <stdint.h>
#include <string.h>
#define N 65536
/* one stock. bits[side][bar], sig bar allowed flag, out/opt per side, day index; stats[period][mask][4]: n,wins,sumnet,sumopt */
void run(int nb,const uint16_t*bc,const uint16_t*bp,const uint8_t*ok,const float*nc,const float*np,const float*oc,const float*op,const int32_t*day,const int32_t*per,float*st){
  static uint8_t f[2][N] __attribute__((aligned(64)));
  for(int a=0;a<nb;){int b=a;while(b<nb&&day[b]==day[a])b++;
    for(int s=0;s<2;s++){memset(f[s],255,N);const uint16_t*x=s?bp:bc;for(int i=b-1;i>=a;i--)if(ok[i])f[s][x[i]]=i-a;
      for(int k=0;k<16;k++){int h=1<<k;for(int m=0;m<N;m+=2*h){uint8_t*p=f[s]+m,*q=p+h;for(int j=0;j<h;j++)p[j]=p[j]<q[j]?p[j]:q[j];}}}
    float*S=st+(long)per[a]*N*4;
    for(int m=0;m<N;m++){int c=f[0][m],p=f[1][m];if(c==p)continue;/* none, or both sides at once: no clear side */
      int s=p<c;int i=a+(s?p:c);float r=s?np[i]:nc[i],o=s?op[i]:oc[i];float*q=S+4*m;q[0]+=1;q[1]+=r>0;q[2]+=r;q[3]+=o;}
    a=b;}
}
