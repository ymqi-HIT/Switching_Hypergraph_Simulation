#include <bits/stdc++.h>
using namespace std;
using M=__uint128_t;
int pc(M a){return __builtin_popcountll((uint64_t)a)+__builtin_popcountll(a>>64);}
int idx(M a){return (uint64_t)a?__builtin_ctzll(a):64+__builtin_ctzll(a>>64);}
M bit(int a){return M(1)<<a;}
struct Rule{M t,h;};
struct G{
 int n,L;vector<vector<Rule>> rules;
 M close(M a){for(auto &w:rules){M b;do{b=a;for(auto e:w)if(!(e.t&~a))a|=e.h;}while(b!=a);}return a;}
};
extern "C" int traps(int n,int L,int m,int*data,int repeats,uint8_t*out){
 G g{n,L,vector<vector<Rule>>(L)};M full=bit(n)-1,must=full;
 for(int j=0;j<m;j++,data+=5){
 M t=bit(data[1])|bit(data[2]),h=bit(data[3])|bit(data[4]);must&=~h;g.rules[data[0]].push_back({t,h});}
 mt19937 gen(9427);vector<int> order(n);iota(order.begin(),order.end(),0);
 set<M> cuts;M best=full;
 for(int r=0;r<repeats;r++){
 shuffle(order.begin(),order.end(),gen); M d=full;
 for(int i:order)if(!(must&bit(i))&&g.close(d^bit(i))==full)d^=bit(i);
 if(pc(d)<pc(best))best=d;
 for(M a=d&~must;a;a&=a-1){
 M fail=d^(a&-a);
 for(int i:order)if(!(fail&bit(i))&&g.close(fail|bit(i))!=full)fail|=bit(i);
 cuts.insert(full^fail);
 }}
 for(int j=0;j<n;j++)*out++=bool(best&bit(j));
 for(M c:cuts)for(int j=0;j<n;j++)*out++=bool(c&bit(j));
 return (int)cuts.size();
}
const long long P=1000003;
using V=vector<long long>;
long long inv(long long a){long long r=1;for(int m=P-2;m;m/=2,a=a*a%P)if(m%2)r=r*a%P;return r;}
struct Span{
 int n;vector<V> cols;vector<int> piv;
 bool add(V x){for(int j=0;j<(int)piv.size();j++){long long b=x[piv[j]];if(b)for(int i=piv[j];i<n;i++)x[i]=(x[i]-b*cols[j][i])%P;}
 for(int i=0;i<n;i++)if(x[i]){
 long long z=inv(x[i]);for(int k=i;k<n;k++)x[k]=x[k]*z%P;
 cols.push_back(x);piv.push_back(i);return true;}
 return false;}
};
struct E{int a,b,h,w;};
extern "C" int closure(int n,int m,int* data,int*D,int nd,int*missing){
 vector<E> lin,quad;for(int j=0;j<m;j++,data+=4){E e{data[0],data[1],data[2],data[3]};(e.b<0?lin:quad).push_back(e);}
 auto A=[&](const V&x){V y(n);for(auto e:lin)y[e.h]+=x[e.a]*e.w;for(auto &z:y)z%=P;return y;};
 auto H=[&](const V&x,const V&y){V z(n);for(auto e:quad)z[e.h]+=e.w*(x[e.a]*y[e.b]+x[e.b]*y[e.a]);for(auto &t:z)t%=P;return z;};
 Span s{n};
 for(int j=0;j<nd;j++){V v(n);v[D[j]]=1;s.add(v);}
 if(!quad.empty())for(int i=0;i<(int)s.cols.size()&&s.cols.size()<n;i++)for(int j=0;j<=i;j++)s.add(H(s.cols[i],s.cols[j]));
 int nc=s.cols.size();
 auto krylov=[&](int i){if(!lin.empty())for(;i<(int)s.cols.size()&&s.cols.size()<n;i++)s.add(A(s.cols[i]));};
 krylov(0);
 // The affine fields [v,f] have linear part H(v,.) and value Av at rest.
 // Their brackets are again in the strong ideal. Add their values and A powers.
 if(!quad.empty()&&!lin.empty()&&s.cols.size()<n){
 int start=s.cols.size();
 for(int i=0;i<nc&&s.cols.size()<n;i++)for(int j=0;j<i;j++){
 V x=H(s.cols[i],A(s.cols[j])),y=H(s.cols[j],A(s.cols[i]));
 for(int k=0;k<n;k++)x[k]=(x[k]-y[k])%P;
 s.add(x);}
 krylov(start);}
 int r=0;for(int i=0;i<n;i++)if(find(s.piv.begin(),s.piv.end(),i)==s.piv.end())missing[r++]=i;
 return r;
}
// Columns of the inverse variational flow along a forced local orbit.
// P is prime. Rows indexed by the column of W, contiguous in state.
extern "C" int pull(int n,int m,int*data,int*D,int nd,int*missing,int depth,int trials){
 vector<E> lin,quad;for(int j=0;j<m;j++,data+=4){E e{data[0],data[1],data[2],data[3]};(e.b<0?lin:quad).push_back(e);}
 Span s{n}; for(int j=0;j<nd;j++){V v(n);v[D[j]]=1;s.add(v);}
 for(int r=0;r<trials&&s.cols.size()<n;r++){
 vector<V> W(depth+1,V(n*n)),X(depth+1,V(n));
 for(int i=0;i<n;i++)W[0][i*n+i]=1;
 for(int j=0;j<nd;j++)X[1][D[j]]=1+((D[j]+13)*(r+37)*7919LL+1123LL*D[j]*D[j]*(r+19))%(P-1);
 for(int q=1;q<=depth&&s.cols.size()<n;q++){
 long long den=inv(q);auto&x=X[q];auto&w=W[q];
 for(auto e:lin){
 x[e.h]+=e.w*X[q-1][e.a];
 for(int i=0;i<n;i++)w[n*e.a+i]-=e.w*W[q-1][n*e.h+i];}
 for(auto e:quad){
 for(int j=1;j<q;j++){
 auto y=X[j][e.a],z=X[j][e.b];if(!(y||z))continue;
 x[e.h]+=e.w*y*X[q-1-j][e.b];
 auto src=&W[q-1-j][n*e.h];auto a=&w[n*e.a];auto b=&w[n*e.b];
 if(z)for(int i=0;i<n;i++)a[i]-=(z*e.w)*src[i];
 if(y)for(int i=0;i<n;i++)b[i]-=(y*e.w)*src[i];
 }}
 for(auto &z:x)z=z%P*den%P;
 for(auto &z:w)z=z%P*den%P;
 for(int j=0;j<nd;j++)s.add(V(w.begin()+n*D[j],w.begin()+n*(D[j]+1)));
 }}
 int r=0;for(int i=0;i<n;i++)if(find(s.piv.begin(),s.piv.end(),i)==s.piv.end())missing[r++]=i;
 return r;
}
