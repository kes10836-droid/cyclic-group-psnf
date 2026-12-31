"""GLN.5: cyclic prime-power Smith profiles via normalization and finite conductor correction.
Predictor never constructs the input circulant. Independent reference does.
Python 3, SymPy, NumPy. Exact arithmetic; finite correction implementation restricted to p^a<=2^30.
"""
import math, random, json, time
from collections import Counter
from functools import lru_cache
from dataclasses import dataclass
from itertools import product
import numpy as np
import sympy as S
from sympy import QQ
from sympy.matrices.normalforms import smith_normal_form
from t01_reference import val,modhist,fmt
INF=math.inf

def vp(x,p):
    if not x:return INF
    return val(int(x.numerator),p)-val(int(x.denominator),p)
def qmod(x,q):
    return int(x.numerator)%q*pow(int(x.denominator)%q,-1,q)%q

class Cyclo:
    def __init__(self,p,i):
        self.p=p;self.i=i;self.e=1 if i==0 else (p-1)*p**(i-1)
        self.rational=self.e==1
        if self.rational:
            self.K=QQ;self.theta=QQ(0 if i==0 else -2)
        else:
            x=S.Symbol('t');b=p**(i-1)
            f=S.Poly(sum((1+x)**(b*j) for j in range(p)),x)
            self.K=QQ.alg_field_from_poly(f,alias='pi')
            self.theta=self.K.unit
        self.zeta=self.K.one+self.theta
    def elt(self,x):return self.K.convert(int(x))
    def coeff(self,x):
        if self.rational:return [x]
        return list(reversed(x.to_list()))
    def valuation(self,x):
        if not x:return INF
        return min(self.e*vp(a,self.p)+j for j,a in enumerate(self.coeff(x)) if a)
    def quo(self,x,y):return self.K.quo(x,y)
    def powp(self,h):return self.elt(self.p)**h

@lru_cache(None)
def field(p,i):return Cyclo(p,i)

@dataclass
class Branch:
    D:Cyclo
    vals:list
    piv:list
    V:list
    Ui:list

def diag(A,D):
    k=len(A);orig=[r[:] for r in A];A=[r[:] for r in A]
    V=[[D.elt(i==j) for j in range(k)] for i in range(k)]
    Ui=[r[:] for r in V];piv=[];vals=[]
    for t in range(k):
        b,i,j=min((D.valuation(A[i][j]),i,j) for i in range(t,k) for j in range(t,k))
        if b==INF:
            piv += [D.K.zero]*(k-t); vals += [INF]*(k-t);break
        A[t],A[i]=A[i],A[t]
        for r in Ui:r[t],r[i]=r[i],r[t]
        for r in A:r[t],r[j]=r[j],r[t]
        for r in V:r[t],r[j]=r[j],r[t]
        d=A[t][t];piv.append(d);vals.append(b)
        for i in range(t+1,k):
            if not A[i][t]:continue
            f=D.quo(A[i][t],d);assert D.valuation(f)>=0
            A[i]=[x-f*y for x,y in zip(A[i],A[t])]
            for r in Ui:r[t]+=f*r[i]
        for j in range(t+1,k):
            if not A[t][j]:continue
            f=D.quo(A[t][j],d);assert D.valuation(f)>=0
            for r in A:r[j]-=f*r[t]
            for r in V:r[j]-=f*r[t]
    assert vals==sorted(vals)
    # Exact A_original V = Ui diag(piv), validates orientation.
    for i in range(k):
        for j in range(k):
            assert sum((orig[i][t]*V[t][j] for t in range(k)),D.K.zero)==Ui[i][j]*piv[j]
    return Branch(D,vals,piv,V,Ui)

def evaluate(F,p,i):
    D=field(p,i);k=F[0].rows;order=p**i
    # fold exponents first, no dense circulant
    folded=[S.zeros(k) for _ in range(order)]
    for j,f in enumerate(F):folded[j%order]+=f
    ps=[D.zeta**j for j in range(order)]
    A=[[sum((D.elt(folded[j][r,c])*ps[j] for j in range(order)),D.K.zero) for c in range(k)] for r in range(k)]
    return diag(A,D)

def cval(p,a,i):
    return a if i==0 else field(p,i).e*(a-i)+p**(i-1)

def mulmat(D,x,q):
    e=D.e;M=np.zeros((e,e),dtype=np.int64)
    if not x:return M
    for j in range(e):
        z=x*D.theta**j if j else x
        for i,v in enumerate(D.coeff(z)):
            assert vp(v,D.p)>=0
            M[i,j]=qmod(v,q)
    return M

@lru_cache(None)
def H_scalar(p,a):
    """Triangular normalization quotient map; rows level i scaled p^i, mod p^a.
    Descending evaluation in theta=z-1 basis, discarding highest output block.
    """
    n=p**a;q=n;ds=[field(p,i) for i in range(a+1)]
    offsets=[0]
    for D in ds:offsets.append(offsets[-1]+D.e)
    assert offsets[-1]==n
    H=np.eye(n,dtype=np.int64)
    for j in range(a,0,-1):
        cj=slice(offsets[j],offsets[j+1])
        for i in range(j):
            ri=slice(offsets[i],offsets[i+1]);E=np.zeros((ds[i].e,ds[j].e),dtype=np.int64)
            for t in range(ds[j].e):
                z=ds[i].theta**t if t else ds[i].K.one
                for u,v in enumerate(ds[i].coeff(z)):E[u,t]=qmod(v,q)
            H[ri,:]=(H[ri,:]-E@H[cj,:])%q
    for i in range(a):
        H[offsets[i]:offsets[i+1],:]=H[offsets[i]:offsets[i+1],:]*p**i%q
    return H[:offsets[a],:],offsets

def ramanujan(p,i,d):
    if i==0:return 1
    b=p**(i-1)
    if d%(p*b)==0:return (p-1)*b
    if d%b==0:return -b
    return 0

@lru_cache(None)
def H_trace(p,a):
    n=p**a;cols=[]
    for i in range(a+1):
        for t in range(field(p,i).e):
            cols.append([sum((-1)**(t-j)*math.comb(t,j)*ramanujan(p,i,j-c) for j in range(t+1))%n for c in range(n)])
    return np.asarray(cols,dtype=np.int64).T

def image_len_mod(A,p,a):
    """Exact integer elementary elimination mod p^a, rectangular matrix.
    NumPy products safe for tested dimensions and q<=2^30 (outer products <=q^2).
    """
    if a==0:return 0
    q=p**a;assert q<=2**30
    X=np.array(A,dtype=np.int64,copy=True)%q;nr,nc=X.shape;L=0
    for t in range(min(nr,nc)):
        sub=X[t:,t:];ij=None
        for b in range(a):
            ix=np.argwhere(sub%(p**(b+1))!=0)
            if len(ix):
                ij=ix[0];break
        if ij is None:break
        i,j=(int(ij[0])+t,int(ij[1])+t)
        X[[t,i],:]=X[[i,t],:];X[:,[t,j]]=X[:,[j,t]]
        v=p**b;u=pow(int(X[t,t]//v),-1,q)
        X[t,t:]=X[t,t:]*u%q
        assert X[t,t]==v
        fac=X[t+1:,t]//v
        X[t+1:,t:]=(X[t+1:,t:]-fac[:,None]*X[t,t:][None,:])%q
        L+=a-b
    return L

def pair_mats(B,h,c,q):
    """Parametrize simultaneous (input, divided output), modulo conductor.
    Suppress multipliers in pi^c (annihilated by normalization quotient).
    """
    D=B.D;k=len(B.vals);e=D.e;T=h*e
    X=np.zeros((k*e,k*e),dtype=np.int64);Y=X.copy()
    for j,b in enumerate(B.vals):
        one=D.K.one;zero=D.K.zero
        if b==INF:s,t=one,zero
        elif b>=T:
            s=one;t=zero if b-T>=c else D.quo(B.piv[j],D.powp(h))
        else:
            t=one;s=zero if T-b>=c else D.quo(D.powp(h),B.piv[j])
        for i in range(k):
            if s:X[i*e:(i+1)*e,j*e:(j+1)*e]=mulmat(D,B.V[i][j]*s,q)
            if t:Y[i*e:(i+1)*e,j*e:(j+1)*e]=mulmat(D,B.Ui[i][j]*t,q)
    return X,Y

def defect(p,a,bs,h,trace=False):
    if a==0:return 0
    k=len(bs[0].vals);n=p**a;q=n
    H,off=H_scalar(p,a)
    if trace:H=H_trace(p,a)
    Hk=np.kron(np.eye(k,dtype=np.int64),H);xs=[];ys=[]
    assert k*n*q*q<2**62  # bound dense dot products in exact signed int64
    for i,B in enumerate(bs[:a+1]):
        ids=[j*n+u for j in range(k) for u in range(off[i],off[i+1])]
        H0=Hk[:,ids];X,Y=pair_mats(B,h,cval(p,a,i),q)
        xs.append((H0@X)%q);ys.append((H0@Y)%q)
    W=np.vstack((np.hstack(xs),np.hstack(ys)))
    rho=image_len_mod(W,p,a);d=k*(n-1)//(p-1)
    D=rho-d
    assert 0<=D<=d,(p,a,h,D,d)
    return D

def ambient(bs,a):
    H=Counter()
    for B in bs[:a+1]:
        e=B.D.e
        for b in B.vals:
            if b==INF:H[INF]+=e
            else:
                q,r=divmod(b,e);H[q]+=e-r
                if r:H[q+1]+=r
    return +H

def sparse(p,a,bs):
    H=ambient(bs,a);ts=set()
    for i,B in enumerate(bs[:a+1]):
        e=B.D.e;c=cval(p,a,i)
        for b in B.vals:
            if b==INF:continue
            lo=max(1,(b-c)//e+1);hi=(b+c+e-1)//e
            ts.update(range(lo,hi+1))
    cache={0:0}
    def f(h):
        if h not in cache:cache[h]=defect(p,a,bs,h)
        return cache[h]
    for t in sorted(ts):
        s=f(t)-f(t-1)
        H[t-1]+=s;H[t]-=s
    assert all(x>=0 for x in H.values()),(p,a,H)
    return +H,cache,ts

def circ(F):
    n=len(F)
    return S.Matrix.vstack(*[S.Matrix.hstack(*[F[(i-j)%n] for j in range(n)]) for i in range(n)])
def fold(F,n):
    k=F[0].rows;G=[S.zeros(k) for j in range(n)]
    for j,f in enumerate(F):G[j%n]+=f
    return G
def snf(A,p):
    D=smith_normal_form(A,domain=S.ZZ)
    return +Counter(val(D[i,i],p) for i in range(min(D.shape)))
def L(M,h):return sum(n*max(h-b,0) for b,n in M.items() if b!=INF)
def length(M):return sum(n*b for b,n in M.items() if b!=INF)

def rand_F(p,a,k,rng,mode):
    n=p**a;F=[S.Matrix(k,k,lambda i,j:rng.randint(-2,2)) for u in range(n)]
    if mode==1:return [p**3*x for x in F]
    if mode==2:return F[:-1]+[-sum(F[:-1],S.zeros(k))]
    if mode==3:return [F[0]]*n
    if mode==4:return [S.zeros(k)]*n
    if mode==5:return [x*S.diag(*([1]*(k-1)+[0])) for x in F]
    if mode==6:
        G=[S.zeros(k) for j in range(n)];n0=n//p
        # Phi_{p^a} times arbitrary polynomial from old branch
        for j in range(n0):
            for t in range(p):G[j+t*n0]=F[j]
        return G
    if mode==7:
        return [F[j]-F[(j-1)%n] for j in range(n)]
    return F

def direct_step_old_branch(p,a,F,Bnew,h):
    """Independent GLN5-A pair intersection: old explicit cyclic operator mod p;
    new DVR quotient O_a/(theta^n0); both mapped to F_p[t]/t^n0 coordinates.
    Verification only (not used by predictor).
    """
    n0=p**(a-1);k=F[0].rows;D=field(p,0);C=circ(fold(F,n0))
    old=diag([[D.elt(C[i,j]) for j in range(C.cols)] for i in range(C.rows)],D)
    X,Y=pair_mats(old,h,1,p)
    B0=np.zeros((n0*k,n0*k),dtype=np.int64)
    for c in range(n0):
        for t in range(c+1):
            for l in range(k):B0[l*n0+t,c*k+l]=math.comb(c,t)%p
    O=np.vstack(((B0@X)%p,(B0@Y)%p))
    E,F1=pair_mats(Bnew,h,n0,p);e=Bnew.D.e
    ids=[l*e+j for l in range(k) for j in range(n0)]
    N=np.vstack((E[ids,:],F1[ids,:]))
    assert image_len_mod(O,p,1)==image_len_mod(N,p,1)==n0*k
    return image_len_mod(np.hstack((O,N)),p,1)-n0*k

def main():
    start=time.time();rng=random.Random(20261231);counts=Counter();examples={};cases=[]
    for p,a,k,num in [(2,1,2,12),(2,2,1,25),(2,2,2,25),(2,3,1,20),(2,3,2,16),(2,4,1,12),(2,4,2,9),(2,5,1,5),(3,2,1,18),(3,2,2,14),(3,3,1,8),(3,3,2,4),(5,2,1,6),(5,2,2,3)]:
        for j in range(num):cases.append((p,a,rand_F(p,a,k,rng,j%8)))
    # scalar collisions and depth-sharp control, deep content
    p,a,k=2,3,2
    F=[S.zeros(k) for _ in range(p**a)]
    F[0]=S.Matrix([[1,2],[0,1]])*p**120;F[1]=S.Matrix([[0,1],[1,0]])*p**120
    cases.append((p,a,F))
    for p,a,k in [(2,2,2),(3,2,2),(2,4,1)]:
        F=[S.eye(k) if i%(p**(a-1))==0 else S.zeros(k) for i in range(p**a)]
        cases.append((p,a,F))
    # Scalar counterexamples with equal valuations, also equal p-content in the a=3 pair.
    scalar_pairs=[(2,3,[-1,-1,-1,1,1,1,1,1],[-1,-1,0,0,-1,1,0,0])]
    for p,a,t in [(2,2,1),(2,4,2),(3,2,1)]:
        n=p**a;d=p**t
        scalar_pairs.append((p,a,[1-d]+[1]*(n-1),[d]+[0]*(n-1)))
    for p,a,A,B in scalar_pairs:
        ps=[]
        for xs in (A,B):
            F=[S.Matrix([[x]]) for x in xs]
            bs=[evaluate(F,p,i) for i in range(a+1)]
            M,_,_=sparse(p,a,bs)
            assert M==snf(circ(F),p)
            ps.append({'F':xs,'content':min(val(x,p) for x in xs),'leaf_valuations':[str(b.vals[0]) for b in bs],'profile':fmt(M)})
        assert ps[0]['leaf_valuations']==ps[1]['leaf_valuations'] and ps[0]['profile']!=ps[1]['profile']
        examples[f'scalar_collision_{p}_{a}']=ps
        counts['scalar_counterexample_pairs']+=1
    seen={};collision=None
    for idx,(p,a,F) in enumerate(cases):
        k=F[0].rows;n=p**a;bs=[evaluate(F,p,i) for i in range(a+1)]
        M,cache,ts=sparse(p,a,bs);A=ambient(bs,a);N=n*k
        assert len(ts)<=k*(a*a+4*a+1)
        assert sum(M.values())==N and A[INF]==M[INF]
        C=circ(F)
        if N<=36:
            actual=snf(C,p);counts['exact_integer_snf']+=1
        else:
            h=max([b for b in M if b!=INF]+[0])+2
            actual=modhist(C,p,h)
            assert N-M[INF]==C.to_DM().convert_to(S.QQ).rank()
            counts['independent_mod_snf_plus_Qrank']+=1
        assert actual==M,(p,a,k,F,M,actual)
        counts['top_level_profiles']+=1
        if M[INF]:counts['singular_top']+=1
        if any(F[i]*F[j]!=F[j]*F[i] for i in range(n) for j in range(i)):counts['noncommuting_top']+=1
        # sparse checks and independent images at finite levels
        for h in [1,2,3,5]:
            direct=modhist(C,p,h)
            assert L(direct,h)==L(A,h)+defect(p,a,bs,h)
            counts['independent_finite_image']+=1
        # test every intermediate profile (projection of F), and verify incremental nonnegative defect.
        for lev in range(1,a):
            MM,cc,tt=sparse(p,lev,bs)
            assert MM==snf(circ(fold(F,p**lev)),p)
            counts['intermediate_profiles']+=1
        for h in [0,1,2,4,max([v for v in A if v!=INF]+[0])+a+1]:
            prev=0
            for lev in range(1,a+1):
                d=defect(p,lev,bs,h)
                assert 0<=d-prev<=k*p**(lev-1)
                prev=d;counts['recursive_defect_bounds']+=1
            assert L(M,h)==L(A,h)+prev
            counts['recursive_length_identity']+=1
        if idx%9==0 and 2<=a<=3 and k<=2:
            for h in [0,1,2,4]:
                assert direct_step_old_branch(p,a,F,bs[a],h)==defect(p,a,bs,h)-defect(p,a-1,bs,h)
                counts['direct_step_pair_intersection']+=1
        # Independent inverse DFT trace quotient (same kernel but different formula)
        if idx%4==0:
            for h in [0,1,2,4]:
                assert defect(p,a,bs,h,trace=True)==defect(p,a,bs,h)
                counts['trace_quotient_crosscheck']+=1
        # Check quotient map itself: length and annihilation of embedded arbitrary polynomial.
        if idx%7==0:
            H,off=H_scalar(p,a)
            assert image_len_mod(H,p,a)==(n-1)//(p-1)
            for j in range(n):
                z=[]
                for i in range(a+1):
                    D=field(p,i);cs=D.coeff(D.zeta**j)
                    z += [qmod(cs[t],n) if t<len(cs) else 0 for t in range(D.e)]
                assert not any((H@np.array(z,dtype=np.int64))%n)
                counts['normalization_basis_membership']+=1
        key=(p,a,k,tuple(tuple(b.vals) for b in bs))
        if k==1 and a>=2 and key in seen and seen[key][0]!=M and collision is None:
            oldM,oldF=seen[key];collision={'p':p,'a':a,'leaf_valuations':[str(x.vals[0]) for x in bs],'F_A':[int(f[0,0]) for f in oldF],'F_B':[int(f[0,0]) for f in F],'profile_A':fmt(oldM),'profile_B':fmt(M)}
        seen[key]=(M,F)
        if idx>=len(cases)-4:
            examples[f'control_{idx-(len(cases)-4)}']={'p':p,'a':a,'k':k,'ambient':fmt(A),'profile':fmt(M),'delta':{str(h):v for h,v in sorted(cache.items())},'transition_candidates':len(ts),'defect_evaluations':len(cache),'torsion_length':length(M)}
    if collision:examples['same_cyclotomic_valuations_different_snf']=collision
    # One-step bound sharp for Phi_{p^a}; direct algebraic example, no large matrices built.
    p=3;a=12;k=2;n=p**a
    examples['analytic_large_phi']={'p':p,'a':a,'k':k,'N':k*n,'rank':k*p**(a-1),'zero_factors':k*(n-p**(a-1)),'finite_exponents':{'0':k*p**(a-1)},'delta_a_for_h_ge_1':k*p**(a-1),'normalization_index_length':k*(n-1)//(p-1)}
    result={'status':'PASS','scope':'finite exact algebra; no GLN or Lean execution','counts':dict(counts),'examples':examples,'seconds':round(time.time()-start,3)}
    print(json.dumps(result,indent=2))
    with open('KFM_GLN_5_results.json','w') as out:json.dump(result,out,indent=2)
if __name__=='__main__':main()
