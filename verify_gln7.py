"""GLN.7: finite-precision cyclotomic Smith and sharp local precision theorem.
No exact number field operations in the predictor. Exact polynomial minor
certificates handle singular branches; GLN5/6 and integer SNF are reference only.
"""
from math import inf,comb,ceil
from dataclasses import dataclass
from collections import Counter
import random,time,json,sys
import sympy as S
import verify_gln5 as old
import verify_gln6 as gl
from t01_reference import fmt

def vp_int(n,p):
    if n==0:return inf
    v=0
    while n%p==0:n//=p;v+=1
    return v

def need(b,e,c,rank,k):
    if rank==0:return 0
    if rank<k:return b+c
    delta=min(b%e,(-b)%e)
    return b+max(1,c-delta)

class DVR:
    """Canonical power basis reps of O/pi^T. Exact integer ops only.
    Branch 0 uses a formal pi=p (not z-1); all other branches pi=zeta-1.
    """
    def __init__(self,p,i):
        self.p=p;self.i=i
        self.e=gl.e(p,i);e=self.e
        if i==0:self.f=[-p,1]
        else:self.f=[sum(comb(j*p**(i-1),l) for j in range(p) if j*p**(i-1)>=l) for l in range(e+1)]
        assert self.f[-1]==1 and abs(self.f[0])==p and all(x%p==0 for x in self.f[:-1])
        self.zero=(0,)*e
        self.one=(1,)+(0,)*(e-1)
    def red(self,A,T):
        p=self.p;e=self.e
        return tuple((A[j] if j<len(A) else 0)%p**max(0,(T-j+e-1)//e) for j in range(e))
    def integer(self,x,T):return self.red([x],T)
    def val(self,A):
        return min((self.e*vp_int(x,self.p)+j for j,x in enumerate(A) if x),default=inf)
    def add(self,A,B,T):return self.red([x+y for x,y in zip(A,B)],T)
    def sub(self,A,B,T):return self.red([x-y for x,y in zip(A,B)],T)
    def mul(self,A,B,T):
        e=self.e;f=self.f;q=self.p**((T+e-1)//e)
        P=[0]*(2*e-1)
        for i,x in enumerate(A):
            if x:
                for j,y in enumerate(B):
                    if y:P[i+j]=(P[i+j]+x*y)%q
        for d in range(2*e-2,e-1,-1):
            x=P[d]
            if x:
                for j in range(e):P[d-e+j]=(P[d-e+j]-x*f[j])%q
        return self.red(P,T)
    def mulpi(self,A,T):
        e=self.e;f=self.f
        return self.red([(A[j-1] if j else 0)-A[-1]*f[j] for j in range(e)],T)
    def pow(self,A,n,T):
        R=self.red(self.one,T)
        while n:
            if n&1:R=self.mul(R,A,T)
            n//=2
            if n:A=self.mul(A,A,T)
        return R
    def ppow(self,b,T):
        if b>=T:return self.zero
        return self.pow(self.mulpi(self.one,T),b,T)
    def divpi(self,A,T):
        """A known modulo pi^T with valuation >=1; quotient mod pi^(T-1)."""
        assert T>=1 and A[0]%self.p==0
        z=A[0]//self.f[0]
        return self.red([(A[j+1] if j+1<self.e else 0)-z*self.f[j+1] for j in range(self.e)],T-1)
    def divpow(self,A,b,T):
        assert b<=T
        # For e=1, divide by the uniformizer directly.
        if self.e==1:
            z=(-self.f[0])**b
            assert A[0]%z==0
            return self.red([A[0]//z],T-b)
        for j in range(b):A=self.divpi(A,T-j)
        return A
    def inv(self,A,T):
        assert T>=1 and self.val(A)==0
        v=self.integer(pow(A[0],-1,self.p),1)
        n=1
        while n<T:
            n=min(2*n,T)
            v=self.mul(v,self.sub(self.integer(2,n),self.mul(A,v,n),n),n)
        assert self.mul(A,v,T)==self.one
        return v
    def unitp(self,T):
        # pi^e = -p*sum(f_j/p*pi^j)
        return self.inv(self.red([-x//self.p for x in self.f[:-1]],T),T)
    def eval(self,F,T):
        k=F[0].rows
        A=[[self.zero for _ in range(k)] for _ in range(k)]
        for f in reversed(F):
            for r in range(k):
                for s in range(k):
                    z=A[r][s]
                    if self.i:z=self.add(z,self.mulpi(z,T),T)
                    A[r][s]=self.add(z,self.integer(int(f[r,s]),T),T)
        return A

@dataclass
class FinBranch:
    D:DVR
    vals:list
    piv:list
    V:list
    Ui:list
    T:int
    c:int
    rows:tuple=()
    cols:tuple=()

def diagonal(D,A,T,c):
    """Smith diagonalization modulo pi^T. Each division loses b digits,
    but its chosen lift clears the target to original precision T."""
    k=len(A);A=[r[:] for r in A];orig=[r[:] for r in A]
    V=[[D.one if i==j else D.zero for j in range(k)] for i in range(k)]
    Ui=[r[:] for r in V];vals=[];piv=[];rows=list(range(k));cols=list(range(k))
    for t in range(k):
        b,i,j=min((D.val(A[i][j]),i,j) for i in range(t,k) for j in range(t,k))
        if b==inf:
            vals += [inf]*(k-t);piv += [D.zero]*(k-t);break
        A[t],A[i]=A[i],A[t];rows[t],rows[i]=rows[i],rows[t];cols[t],cols[j]=cols[j],cols[t]
        for r in Ui:r[t],r[i]=r[i],r[t]
        for r in A:r[t],r[j]=r[j],r[t]
        for r in V:r[t],r[j]=r[j],r[t]
        d=A[t][t];vals.append(b);piv.append(d)
        uinv=D.inv(D.divpow(d,b,T),T-b)
        for i in range(t+1,k):
            if A[i][t]==D.zero:continue
            f=D.mul(D.divpow(A[i][t],b,T),uinv,T-b)
            A[i]=[D.sub(x,D.mul(f,y,T),T) for x,y in zip(A[i],A[t])]
            for r in Ui:r[t]=D.add(r[t],D.mul(f,r[i],T),T)
        for j in range(t+1,k):
            if A[t][j]==D.zero:continue
            f=D.mul(D.divpow(A[t][j],b,T),uinv,T-b)
            for r in A:r[j]=D.sub(r[j],D.mul(f,r[t],T),T)
            for r in V:r[j]=D.sub(r[j],D.mul(f,r[t],T),T)
    assert vals==sorted(vals)
    for i in range(k):
        for j in range(k):
            lhs=D.zero
            for t in range(k):lhs=D.add(lhs,D.mul(orig[i][t],V[t][j],T),T)
            assert lhs==D.mul(Ui[i][j],piv[j],T)
    return FinBranch(D,vals,piv,V,Ui,T,c,tuple(rows),tuple(cols))

class RankCertificate:
    """Exact polynomial determinant identities, not algebraic field SNF.
    Chosen r-minor nonzero and all bordered (r+1)-minors zero certify rank r.
    """
    def __init__(self,D,F):
        z=S.Symbol('z');self.z=z;k=F[0].rows
        self.phi=S.Poly(z-1 if D.i==0 else sum(z**(j*D.p**(D.i-1)) for j in range(D.p)),z,domain=S.ZZ)
        self.A=S.Matrix(k,k,[S.Poly.from_list([int(f[i,j]) for f in reversed(F)],z,domain=S.ZZ).rem(self.phi).as_expr() for i in range(k) for j in range(k)])
    def check(self,B):
        r=sum(b!=inf for b in B.vals);k=len(B.vals)
        I=list(B.rows[:r]);J=list(B.cols[:r])
        if r==0:return self.A==S.zeros(k)
        def nz(I,J):
            d=self.A.extract(I,J).det(method='domain-ge')
            return not S.Poly(d,self.z,domain=S.ZZ).rem(self.phi).is_zero
        if not nz(I,J):return False
        return all(not nz(I+[i],J+[j]) for i in B.rows[r:] for j in B.cols[r:])

def adaptive(D,F,c,rank=None,maxT=4096,certify=False):
    k=F[0].rows
    if rank==0:
        I=[[D.one if i==j else D.zero for j in range(k)] for i in range(k)]
        return FinBranch(D,[inf]*k,[D.zero]*k,I,I,0,c),[0]
    T=max(1,c);history=[];certificate=None
    while T<=maxT:
        history.append(T);B=diagonal(D,D.eval(F,T),T,c)
        bs=[b for b in B.vals if b!=inf];r=len(bs)
        if rank is not None and r>rank:raise ValueError("inconsistent rank certificate")
        if r<k and rank is None and certify:
            if certificate is None:certificate=RankCertificate(D,F)
            if certificate.check(B):rank=r
        if r==k or (rank is not None and r==rank):
            R=need(max(bs,default=0),D.e,c,r,k)
            if T>=R:return B,history
            T=R
        else:T*=2
    raise RuntimeError("insufficient precision or missing rank certificate")

def pair(B,h,j):
    D=B.D;c=B.c;b=B.vals[j];H=D.e*h;k=len(B.vals)
    x,y=D.one,D.zero
    if b!=inf:
        gap=abs(b-H)
        if gap>=c:
            if b<H:x,y=D.zero,D.one
        else:
            r=c-gap
            assert B.T-b>=r,(B.T,b,c,gap)
            unit=D.red(D.divpow(B.piv[j],b,B.T),r)
            pu=D.pow(D.unitp(r),h,r)
            if b>=H:
                y=D.mul(D.ppow(gap,c),D.mul(unit,D.inv(pu,r),r),c)
            else:
                x=D.mul(D.ppow(gap,c),D.mul(pu,D.inv(unit,r),r),c)
                y=D.one
    return [D.mul(B.V[i][j],x,c) for i in range(k)]+[D.mul(B.Ui[i][j],y,c) for i in range(k)]

def mod_pair_equality(B,cols1,cols2):
    # Image equality in (O/pi^c)^(2k) via rank of sum over finite DVR.
    D=B.D;c=B.c
    def leng(cols):
        m=len(cols[0]);A=[[cols[j][i] for j in range(len(cols))] for i in range(m)]
        # independent rectangular elimination for image length
        L=0
        for t in range(min(m,len(cols))):
            b,i,j=min((D.val(A[i][j]),i,j) for i in range(t,m) for j in range(t,len(cols)))
            if b==inf:break
            L+=c-b
            A[t],A[i]=A[i],A[t]
            for r in A:r[t],r[j]=r[j],r[t]
            u=D.inv(D.divpow(A[t][t],b,c),c-b)
            for i in range(t+1,m):
                f=D.mul(D.divpow(A[i][t],b,c),u,c-b)
                A[i]=[D.sub(x,D.mul(f,y,c),c) for x,y in zip(A[i],A[t])]
            for j in range(t+1,len(cols)):
                f=D.mul(D.divpow(A[t][j],b,c),u,c-b)
                for r in A:r[j]=D.sub(r[j],D.mul(f,r[t],c),c)
        return L
    x=leng(cols1);y=leng(cols2);z=leng(cols1+cols2)
    return x==y==z

def old_pair(B,h,j,D,c):
    # Reference exact cyclotomic arithmetic, independent from modular solver.
    K=B.D;b=B.vals[j];H=D.e*h;k=len(B.vals)
    if b==inf:x,y=K.K.one,K.K.zero
    elif b>=H:x,y=K.K.one,K.quo(B.piv[j],K.powp(h))
    else:x,y=K.quo(K.powp(h),B.piv[j]),K.K.one
    def red(z):
        q=D.p**((c+D.e-1)//D.e)
        return D.red([old.qmod(v,q) for v in K.coeff(z)],c)
    return [red(B.V[i][j]*x) for i in range(k)]+[red(B.Ui[i][j]*y) for i in range(k)]

def exact_branch_from_vec(D,A):
    K=old.field(D.p,D.i)
    M=[[sum((K.elt(x)*(K.theta**j) for j,x in enumerate(v)),K.K.zero) for v in row] for row in A]
    return old.diag(M,K)

def presentation(p,a,bs,h):
    # GLN6 presentation, but pair generators now from modular arithmetic.
    D=p**(a-1);q=p**a;k=len(bs[0].vals);m=2*k*(a+1);cols=[]
    def single(row,v):
        if v:
            z=[[] for _ in range(m)];z[row]=v;cols.append(z)
    for i in range(a+1):
        f=list(gl.phi_trunc(p,a,i));c=gl.c(p,a,i)
        for l in range(2*k):
            row=i*2*k+l;single(row,f)
            if i and c<D:single(row,[0]*c+[1])
    for l in range(2*k):
        z=[[] for _ in range(m)]
        for i in range(a+1):z[i*2*k+l]=[1]
        cols.append(z)
    for i,B in enumerate(bs):
        for j in range(k):
            z=[[] for _ in range(m)]
            z[2*k*i:2*k*(i+1)]=[gl.red(list(v),q,D) for v in pair(B,h,j)]
            cols.append(z)
    return [list(row) for row in zip(*cols)]

def defect(p,a,bs,h):
    if a==0:return 0
    k=len(bs[0].vals);d=k*(p**a-1)//(p-1)
    return d-gl.poly_length(presentation(p,a,bs,h),p,a,p**(a-1))

def profile(p,a,bs):
    H=old.ambient(bs,a);ts=set();cache={0:0}
    for i,B in enumerate(bs):
        e=B.D.e;c=B.c
        for b in B.vals:
            if b!=inf:ts.update(range(max(1,(b-c)//e+1),(b+c+e-1)//e+1))
    def f(h):
        if h not in cache:cache[h]=defect(p,a,bs,h)
        return cache[h]
    for t in sorted(ts):
        delta=f(t)-f(t-1);H[t-1]+=delta;H[t]-=delta
    assert all(x>=0 for x in H.values())
    return +H,cache

def main():
    rng=random.Random(20261231);counts=Counter();examples={};t0=time.perf_counter()
    # Arithmetic against exact QQ(zeta). Includes division and units.
    for p,i in [(2,0),(2,1),(2,2),(2,4),(3,1),(3,2),(5,1),(7,1)]:
        D=DVR(p,i);K=old.field(p,i);e=D.e
        def exact(A):return sum((K.elt(x)*K.theta**j for j,x in enumerate(A)),K.K.zero)
        def red(z,T):
            q=p**((T+e-1)//e)
            return D.red([old.qmod(x,q) for x in K.coeff(z)],T)
        for _ in range(20):
            T=rng.randrange(1,3*e+5);A=D.red([rng.randrange(-100,101) for j in range(e)],T);B=D.red([rng.randrange(-100,101) for j in range(e)],T)
            assert D.mul(A,B,T)==red(exact(A)*exact(B),T)
            if A!=D.zero:
                b=D.val(A);assert b==K.valuation(exact(A))
                theta=K.elt(p) if i==0 else K.theta
                if b:
                    assert D.divpow(A,b,T)==red(K.quo(exact(A),theta**b),T-b)
                else:assert D.inv(A,T)==red(K.quo(K.K.one,exact(A)),T)
            counts['ring_arithmetic']+=1
    print('ring arithmetic complete',file=sys.stderr,flush=True)
    # Sharpness at one digit below exact threshold, all h in a certified window.
    # For full rank scalar and coupled 2x2 perturbations. For rank-deficient,
    # use upper offdiagonal perturbation to rotate kernel.
    for p,i in [(2,0),(2,2),(2,3),(3,1),(3,2),(5,1),(7,1)]:
        D=DVR(p,i);e=D.e
        for c in [1,2,e+1,2*e+1]:
            for b in [0,1,e-1,e,e+1,2*e+e//2]:
                T=need(b,e,c,1,1);Q=max(T+2,b+c+2)
                z=D.ppow(b,Q);orig=diagonal(D,[[z]],Q,c)
                # equality at threshold (perturb pivot by pi^T)
                B=diagonal(D,[[D.add(z,D.ppow(T,Q),Q)]],Q,c)
                assert B.vals==orig.vals
                hs=range((b+c+e-1)//e+3)
                for h in hs:
                    assert mod_pair_equality(orig,[pair(orig,h,0)],[pair(B,h,0)])
                    counts['sharp_boundary_sufficient']+=1
                # below threshold: increase valuation by one while keeping full rank if T=b+1;
                # otherwise perturb by pi^(T-1) and find witness h
                A=[[D.ppow(b+1,Q) if T==b+1 else D.add(z,D.ppow(T-1,Q),Q)]]
                B=diagonal(D,A,Q,c)
                assert B.vals[0]!=inf and (B.vals!=orig.vals or any(not mod_pair_equality(orig,[pair(orig,h,0)],[pair(B,h,0)]) for h in hs))
                counts['sharp_full_rank_witnesses']+=1
                # singular rank 1; perturb kernel direction with pi^(b+c-1).
                T=b+c
                A=[[z,D.zero],[D.zero,D.zero]]
                B=[[z,D.ppow(T-1,Q)],[D.zero,D.zero]]
                X=diagonal(D,A,Q,c);Y=diagonal(D,B,Q,c)
                h=(b+c+e-1)//e+1
                assert X.vals==Y.vals
                assert not mod_pair_equality(X,[pair(X,h,j) for j in range(2)],[pair(Y,h,j) for j in range(2)])
                Z=diagonal(D,[[z,D.ppow(T,Q)],[D.zero,D.zero]],Q,c)
                assert mod_pair_equality(X,[pair(X,h,j) for j in range(2)],[pair(Z,h,j) for j in range(2)])
                counts['sharp_singular_witnesses']+=1
    print('sharpness tests complete',file=sys.stderr,flush=True)
    # Test arbitrary branch matrix perturbations at exact threshold; comparison
    # uses exact field Smith as independent baseline, not the finite algorithm.
    for p,i in [(2,0),(2,2),(3,1),(3,2),(5,1)]:
        D=DVR(p,i);e=D.e
        for _ in range(10):
            k=2;c=rng.randrange(1,2*e+3);Q=5*e+c+8
            A=[[D.red([rng.randrange(-5,6) for j in range(e)],Q) for s in range(k)] for r in range(k)]
            O=exact_branch_from_vec(D,A)
            if inf in O.vals:continue
            b=max(O.vals);T=need(b,e,c,k,k)
            A1=[[D.add(v,D.mul(D.ppow(T,Q),D.red([rng.randrange(-5,6) for _ in range(e)],Q),Q),Q) for v in row] for row in A]
            F=diagonal(D,[[D.red(v,T) for v in row] for row in A1],T,c)
            assert F.vals==O.vals
            for h in range((b+c+e-1)//e+3):
                assert mod_pair_equality(F,[pair(F,h,j) for j in range(k)],[old_pair(O,h,j,D,c) for j in range(k)])
                counts['matrix_pair_match']+=1
            counts['arbitrary_full_rank_perturbations']+=1
    print('general perturbations complete',file=sys.stderr,flush=True)
    # Global p-SNF: exact rank certificates computed from input polynomial minors.
    # No exact algebraic-field arithmetic in predictor.
    prec=[];cases=[]
    for p,a,k,n in [(2,1,2,12),(2,2,1,12),(2,2,2,12),(2,3,1,12),(2,3,2,12),(2,4,1,8),(2,4,2,6),(3,2,1,10),(3,2,2,8),(5,2,1,4)]:
        for j in range(n):cases.append((p,a,old.rand_F(p,a,k,rng,j%8)))
    F=[S.zeros(2) for _ in range(8)];F[0]=S.Matrix([[1,2],[0,1]])*2**120;F[1]=S.Matrix([[0,1],[1,0]])*2**120
    cases.append((2,3,F))
    for idx,(p,a,F) in enumerate(cases):
        if idx%20==0:print('global',idx,'of',len(cases),file=sys.stderr,flush=True)
        k=F[0].rows;ref=[old.evaluate(F,p,i) for i in range(a+1)];bs=[];meta=[]
        for i,O in enumerate(ref):
            D=DVR(p,i);c=gl.c(p,a,i);r=sum(b!=inf for b in O.vals)
            B,hist=adaptive(D,F,c,certify=True)
            assert B.vals==O.vals
            for h in sorted(set([0,1,2,4]+[max(0,b//D.e+d) for b in O.vals if b!=inf for d in [-1,0,1,2]])):
                assert mod_pair_equality(B,[pair(B,h,j) for j in range(k)],[old_pair(O,h,j,D,c) for j in range(k)])
                counts['global_local_pair_match']+=1
            bs.append(B);meta.append({'i':i,'e':D.e,'c':c,'rank':r,'b':max([b for b in O.vals if b!=inf],default=None),'T_acquired':B.T,'T_min':need(max([b for b in O.vals if b!=inf],default=0),D.e,c,r,k),'history':hist})
            counts['finite_branch_profiles']+=1
            if r<k:counts['rank_certificate_branches']+=1
            else:counts['full_rank_branches']+=1
        H,cache=profile(p,a,bs);H0=old.snf(old.circ(F),p)
        assert H==H0,(p,a,k,H,H0)
        for h,z in cache.items():assert z==old.defect(p,a,ref,h);counts['global_defect_match']+=1
        counts['global_snf_match']+=1
        if idx==len(cases)-1:examples['high_valuation']={'p':p,'a':a,'k':k,'profile':fmt(H),'branches':meta}
    # Deliberately no rank certificate: zero matrix cannot be distinguished.
    try:adaptive(DVR(2,2),[S.zeros(1)],2,maxT=8)
    except RuntimeError:counts['inconclusive_without_rank']=1
    else:raise AssertionError('should be inconclusive')
    result={'status':'PASS','counts':dict(counts),'examples':examples,'seconds':time.perf_counter()-t0,
            'scope':'finite-precision branch predictor; exact rank certificates from polynomial minors; no Lean proof, no general end-to-end performance claim'}
    print(json.dumps(result,indent=2))
    with open('KFM_GLN_7_results.json','w') as f:json.dump(result,f,indent=2)
if __name__=='__main__':main()
