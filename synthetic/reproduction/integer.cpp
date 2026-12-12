// Independent transport certificate. No floating-point operation in the bound.
#include <gmpxx.h>
#include <vector>
#include <algorithm>
using Z=mpz_class;
using V=std::vector<Z>;
extern "C" int certify(int n,int *A,long long *B,const char **Q,int *scale,int bits,int degree){
 int N=n*n;
 Z den=1,err=0;
 V L(N),R(N);
 for(int i=0;i<N;i++)R[i]=Z(Q[i]);
 for(int k=0;k<4;k++){
  if(k){
   int r=0;
   std::vector<int> edges;
   for(int i=0;i<n;i++){
    int s=0;
    for(int j=i*n;j<i*n+n;j++)if(A[j]){s+=A[j];edges.push_back(j);}
    r=std::max(s,r);
   }
   if(r>=degree+2)return 0;
   Z M=0;
   for(auto& a:L)if(a>M)M=a;
   // Horner computes degree! * sum A^j L / j! for 0<=j<=degree
   V Y=L,T(N); Z fac=1;
   for(int d=degree;d>=1;--d){
    fac*=d;
    for(int i=0;i<N;i++)T[i]=fac*L[i];
    for(int j:edges){
     int src=(j%n)*n,dest=(j/n)*n;
     for(int h=0;h<n;h++)if(Y[src+h]!=0)
       mpz_addmul_ui(T[dest+h].get_mpz_t(),Y[src+h].get_mpz_t(),A[j]);
    }
    Y.swap(T);
   }
   Z z;mpz_ui_pow_ui(z.get_mpz_t(),r,degree+1);
   Z b=(degree+1)*(degree+2-r);
   Z up;mpz_ui_pow_ui(up.get_mpz_t(),3,r);
   err=fac*up*err+(M*z*(degree+2)+b-1)/b;
   den*=fac;L.swap(Y);
  }
  for(int i=0;i<N;i++)if(B[i])L[i]+=den*(long)B[i];
  A+=N;B+=N;
 }
 den<<=bits;
 for(int i=0;i<n;i++){
  V row(n);row[i]=-(den<<scale[i]);Z e=0;
  for(int j=0;j<n;j++){
   Z &v=R[i*n+j];if(v==0)continue;
   e+=abs(v)*err;
   for(int h=0;h<n;h++)if(L[j*n+h]!=0)mpz_addmul(row[h].get_mpz_t(),v.get_mpz_t(),L[j*n+h].get_mpz_t());
  }
  Z s=0;
  for(int h=0;h<n;h++)s+=(abs(row[h])+e)>>scale[h],s+=1;
  if(s>=den)return 0;
 }
 return 1;
}
