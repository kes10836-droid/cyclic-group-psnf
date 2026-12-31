"""KFM-GLN.6: polynomial presentation and p-colon layer elimination.
Predictor uses branch Smith data, never global correction H*P or input circulant.
Reference GLN5 dense correction and direct Smith used only for verification.
Python 3 / SymPy / NumPy for reference; new polynomial arithmetic uses Python big integers.
"""
from collections import Counter
from math import inf
from functools import lru_cache
from dataclasses import dataclass
import random,time,json,sys
import sympy as S
from sympy import QQ
import numpy as np
import verify_gln5 as old
from t01_reference import fmt,modhist

def trim(a):
    i=len(a)
    while i and not a[i-1]:i-=1
    return a[:i]
def red(a,q,D):return trim([int(x)%q for x in a[:D]])
def add(a,b,q,D):
    n=min(D,max(len(a),len(b)))
    return trim([((a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0))%q for i in range(n)])
def sub(a,b,q,D):
    n=min(D,max(len(a),len(b)))
    return trim([((a[i] if i<len(a) else 0)-(b[i] if i<len(b) else 0))%q for i in range(n)])
def mul(a,b,q,D):
    """Exact truncated product via nonoverlapping binary blocks (Kronecker).
    Inputs canonical; packing width exceeds maximum unreduced coefficient."""
    if not a or not b or not D:return []
    a=a[:D];b=b[:D]
    if len(a)==1:return trim([a[0]*x%q for x in b])
    if len(b)==1:return trim([b[0]*x%q for x in a])
    n=min(D,len(a)+len(b)-1)
    # Small products avoid overhead.
    if len(a)*len(b)<=100:
        out=[0]*n
        for i,x in enumerate(a):
            if x:
                for j,y in enumerate(b[:n-i]):out[i+j]+=x*y
        return trim([x%q for x in out])
    width=max(1,(min(len(a),len(b))*(q-1)**2).bit_length()+7)//8
    width=max(width,1)
    u=int.from_bytes(b''.join(x.to_bytes(width,'little') for x in a),'little')
    v=int.from_bytes(b''.join(x.to_bytes(width,'little') for x in b),'little')
    w=(u*v)&((1<<(8*width*n))-1)
    z=w.to_bytes(width*n,'little')
    return trim([int.from_bytes(z[i*width:(i+1)*width],'little')%q for i in range(n)])
def powpoly(a,n,q,D):
    b=[1]
    while n:
        if n&1:b=mul(b,a,q,D)
        n//=2
        if n:a=mul(a,a,q,D)
    return b
def geom(a,n,q,D):
    """(a^n, 1+...+a^(n-1)) using doubling."""
    if n==0:return [1],[]
    P,G=geom(a,n//2,q,D)
    H=add(G,mul(P,G,q,D),q,D);Q=mul(P,P,q,D)
    if n%2:return mul(Q,a,q,D),add(H,Q,q,D)
    return Q,H
def inv_unit(a,p,D):
    assert a and a[0]%p
    v=[pow(a[0],-1,p)];n=1
    if len(a)==1:return v
    while n<D:
        n=min(2*n,D)
        v=mul(v,sub([2%p],mul(a[:n],v,p,n),p,n),p,n)
    assert mul(a,v,p,D)==[1]
    return v
def order(a,p,D):
    return next((j for j,x in enumerate(a) if x%p),D)
def shift(a,s,D):return ([0]*s+a[:D-s]) if a and s<D else []
def divp(a,p,qnext):
    assert all(x%p==0 for x in a)
    return trim([(x//p)%qnext for x in a])

def poly_length(G,p,depth,D,stats=None):
    """length of coker G over (Z/p^depth)[t]/t^D, exact p-layer colon recursion.
    Polynomial row count fixed, column growth <= rows per layer.
    G row-major, each entry trimmed list; never expands to a scalar matrix.
    """
    m=len(G);l=len(G[0]) if m else 0
    if not m:return 0
    q=p**depth;G=[[red(v,q,D) for v in row] for row in G];L=0;l0=l
    if stats is None:stats={}
    stats.setdefault('layers',0);stats.setdefault('max_columns',0);stats.setdefault('max_coeff_capacity',0);stats.setdefault('max_live_coeffs',0)
    stats.setdefault('max_rows',m)
    for d in range(depth,0,-1):
        q=p**d;l=len(G[0]);assert l<=l0+(depth-d)*m
        stats['layers']+=1
        stats['max_columns']=max(stats['max_columns'],l)
        stats['max_coeff_capacity']=max(stats['max_coeff_capacity'],m*l*D)
        stats['max_live_coeffs']=max(stats['max_live_coeffs'],sum(len(v) for row in G for v in row))
        piv=[]
        # Diagonalize reduction mod p over F_p[t]/t^D.
        # All operations are lifted as invertible operations over the full current ring.
        for j in range(min(m,l)):
            s,ii,jj=D,j,j
            for i in range(j,m):
                for b in range(j,l):
                    v=order(G[i][b],p,D)
                    if v<s:s,ii,jj=v,i,b
                    if s==0:break
                if s==0:break
            if s==D:break
            G[j],G[ii]=G[ii],G[j]
            for row in G:row[j],row[jj]=row[jj],row[j]
            inv=inv_unit(red(G[j][j][s:],p,D),p,D)
            G[j]=[mul(x,inv,q,D) for x in G[j]]
            assert red(G[j][j],p,D)==[0]*s+[1]
            for i in range(j+1,m):
                f=red(G[i][j][s:],p,D)
                assert order(G[i][j],p,D)>=s
                if f:G[i]=[sub(x,mul(y,f,q,D),q,D) for x,y in zip(G[i],G[j])]
            for b in range(j+1,l):
                f=red(G[j][b][s:],p,D)
                assert order(G[j][b],p,D)>=s
                if f:
                    for row in G:row[b]=sub(row[b],mul(row[j],f,q,D),q,D)
            piv.append(s)
        r=len(piv)
        assert all(red(G[i][j],p,D)==([0]*piv[i]+[1] if i==j and i<r else []) for i in range(m) for j in range(l))
        L+=sum(piv)+(m-r)*D
        if d==1:break
        qnext=q//p
        # Colon generators: original nonzero pivot columns, t^(D-s) times
        # them divided by p for s>0, and zero-mod-p columns divided by p.
        Z=[[] for _ in range(m)]
        for j in range(l):
            if j<r:
                for i in range(m):Z[i].append(red(G[i][j],qnext,D))
                if piv[j]>0:
                    for i in range(m):Z[i].append(divp(shift(G[i][j],D-piv[j],D),p,qnext))
            else:
                for i in range(m):Z[i].append(divp(G[i][j],p,qnext))
        # Remove all-zero columns only; correctness and bound do not rely on this.
        keep=[j for j in range(len(Z[0])) if any(Z[i][j] for i in range(m))]
        G=[[row[j] for j in keep] for row in Z]
        assert len(G[0])<=l+r
    return L

@lru_cache(None)
def phi_trunc(p,a,i):
    D=p**(a-1);q=p**a
    if i==0:return tuple(red([0,1],q,D))
    A=powpoly(red([1,1],q,D),p**(i-1),q,D)
    return tuple(geom(A,p,q,D)[1])
def e(p,i):return 1 if i==0 else (p-1)*p**(i-1)
def c(p,a,i):return a if i==0 else e(p,i)*(a-i)+p**(i-1)
def coeffmod(B,x,q,D):
    z=B.D.coeff(x)
    return trim([old.qmod(v,q) for v in z[:D]])
def pair_column(B,h,j,C,q,D):
    # Full Smith parameterization in GLN5, but output polynomial coefficients
    # directly, no scalar multiplication matrices.
    DD=B.D;b=B.vals[j];T=DD.e*h;one=DD.K.one;zero=DD.K.zero
    if b==inf:s,t=one,zero
    elif b>=T:s=one;t=zero if b-T>=C else DD.quo(B.piv[j],DD.powp(h))
    else:t=one;s=zero if T-b>=C else DD.quo(DD.powp(h),B.piv[j])
    k=len(B.vals)
    return [coeffmod(B,B.V[i][j]*s,q,D) for i in range(k)]+[coeffmod(B,B.Ui[i][j]*t,q,D) for i in range(k)]
def presentation(p,a,bs,h):
    D=p**(a-1);q=p**a;k=len(bs[0].vals);m=2*k*(a+1)
    # row index branch, input/output, internal coordinate
    cols=[]
    def single(row,v):
        if v:
            z=[[] for _ in range(m)];z[row]=v;cols.append(z)
    for i in range(a+1):
        f=list(phi_trunc(p,a,i))
        C=c(p,a,i)
        assert i==0 or C<=D
        for l in range(2*k):
            row=i*2*k+l
            single(row,f)
            if i and C<D:single(row,[0]*C+[1])
    # L^2/J^2 is generated by diagonal unit vectors over S.
    for l in range(2*k):
        z=[[] for _ in range(m)]
        for i in range(a+1):z[i*2*k+l]=[1]
        cols.append(z)
    # Pair image: k generators per branch, O_i/J_i is a cyclic S-module.
    for i,B in enumerate(bs[:a+1]):
        C=c(p,a,i)
        for j in range(k):
            pair=pair_column(B,h,j,C,q,D)
            z=[[] for _ in range(m)]
            z[i*2*k:(i+1)*2*k]=pair
            cols.append(z)
    assert len(cols)<=5*k*(a+1)+2*k
    return [list(row) for row in zip(*cols)]

def defect(p,a,bs,h,stats=None):
    if a==0:return 0
    k=len(bs[0].vals);d=k*(p**a-1)//(p-1)
    G=presentation(p,a,bs,h)
    l=poly_length(G,p,a,p**(a-1),stats)
    z=d-l
    assert 0<=z<=d,(p,a,h,z,d)
    return z
def sparse(p,a,bs,stats=None):
    H=old.ambient(bs,a);ts=set()
    for i,B in enumerate(bs[:a+1]):
        ei=B.D.e;C=c(p,a,i)
        for b in B.vals:
            if b==inf:continue
            ts.update(range(max(1,(b-C)//ei+1),(b+C+ei-1)//ei+1))
    cache={0:0}
    def f(h):
        if h not in cache:cache[h]=defect(p,a,bs,h,stats)
        return cache[h]
    for t in sorted(ts):
        delta=f(t)-f(t-1);H[t-1]+=delta;H[t]-=delta
    assert all(x>=0 for x in H.values()) and sum(H.values())==len(bs[0].vals)*p**a
    return +H,cache

def expand(G,D,q):
    # Reference only: multiplication by t-polynomials on free coefficient vectors.
    m=len(G);l=len(G[0]);A=np.zeros((m*D,l*D),dtype=np.int64)
    for i in range(m):
        for j in range(l):
            for s,x in enumerate(G[i][j][:D]):
                for t in range(D-s):A[i*D+t+s,j*D+t]=x%q
    return A

class RationalSubfield:
    """Rational entries in a cyclotomic branch of known absolute ramification;
    permits structured analytic tests at large a without constructing large number fields."""
    K=QQ
    def __init__(self,p,i):self.p=p;self.e=e(p,i)
    def coeff(self,x):return [x]
    def quo(self,x,y):return QQ.quo(x,y)
    def powp(self,h):return QQ(self.p)**h
def rational_branches(p,a,values):
    bs=[]
    for i,x in enumerate(values):
        D=RationalSubfield(p,i)
        d=QQ(x)
        b=inf if not x else D.e*old.vp(d,p)
        bs.append(old.Branch(D,[b],[d],[[QQ.one]],[[QQ.one]]))
    return bs

def main():
    rng=random.Random(20261231);start=time.time();counts=Counter();examples={}
    # Exact packed products vs direct convolution, including high coefficients.
    for n,q in [(8,4),(40,81),(80,2**40),(127,3**20)]:
        for _ in range(25):
            A=[rng.randrange(q) for _ in range(n)];B=[rng.randrange(q) for _ in range(n)]
            ref=[sum(A[j]*B[i-j] for j in range(i+1))%q for i in range(n)]
            assert mul(A,B,q,n)==trim(ref)
            counts['packed_product_checks']+=1
    # Independent general polynomial modules, not just the cyclic family.
    for p,a,D,m,l,num in [(2,1,5,3,4,20),(2,2,5,3,4,30),(2,3,7,3,4,30),(3,2,5,3,5,30),(3,3,6,2,4,20),(5,2,4,4,3,20)]:
        q=p**a
        for n in range(num):
            G=[[[rng.randrange(q) for _ in range(D)] for j in range(l)] for i in range(m)]
            if n%4==0:G=[[red([p*x for x in f],q,D) for f in row] for row in G]
            if n%5==0:
                for row in G:row[-1]=[]
            if n%7==0:G=[[[] for j in range(l)] for i in range(m)]
            z=poly_length(G,p,a,D)
            actual=a*m*D-old.image_len_mod(expand(G,D,q),p,a)
            assert z==actual,(p,a,D,m,l,z,actual)
            counts['generic_polynomial_modules']+=1
    print("Generic checks complete",dict(counts),file=sys.stderr,flush=True)
    cases=[]
    for p,a,k,num in [(2,1,2,12),(2,2,1,20),(2,2,2,18),(2,3,1,20),(2,3,2,16),(2,4,1,12),(2,4,2,8),(2,5,1,5),(3,2,1,14),(3,2,2,10),(3,3,1,6),(5,2,1,5)]:
        for n in range(num):cases.append((p,a,old.rand_F(p,a,k,rng,n%8)))
    # Previous primitive scalar counterexample, deep valuation, noncommuting.
    for f in [[-1,-1,-1,1,1,1,1,1],[-1,-1,0,0,-1,1,0,0]]:
        cases.append((2,3,[S.Matrix([[x]]) for x in f]))
    F=[S.zeros(2) for _ in range(8)]
    F[0]=S.Matrix([[1,2],[0,1]])*2**120;F[1]=S.Matrix([[0,1],[1,0]])*2**120
    cases.append((2,3,F))
    for idx,(p,a,F) in enumerate(cases):
        if idx%10==0:print("Cyclic case",idx,"of",len(cases),file=sys.stderr,flush=True)
        k=F[0].rows;bs=[old.evaluate(F,p,i) for i in range(a+1)]
        stats={};M,cache=sparse(p,a,bs,stats)
        prev,oldcache,_=old.sparse(p,a,bs)
        assert M==prev,(p,a,k,M,prev)
        counts['top_profile_match']+=1
        for h,z in cache.items():
            assert z==old.defect(p,a,bs,h)
            counts['exact_defect_match']+=1
        C=old.circ(F)
        if C.rows<=36:
            assert M==old.snf(C,p);counts['direct_integer_snf']+=1
        else:
            h=max([b for b in M if b!=inf]+[0])+2
            assert M==modhist(C,p,h)
            assert C.to_DM().convert_to(S.QQ).rank()==C.rows-M[inf]
            counts['direct_mod_snf_Qrank']+=1
        if M[inf]:counts['singular_top']+=1
        if any(F[i]*F[j]!=F[j]*F[i] for i in range(len(F)) for j in range(i)):
            counts['noncommuting_top']+=1
        for h in [1,2,4]:
            z=defect(p,a,bs,h)
            assert old.L(old.ambient(bs,a),h)+z==old.L(modhist(C,p,h),h)
            counts['finite_image_verification']+=1
        if idx%5==0:
            for j in range(1,a):
                H,_=sparse(p,j,bs)
                assert H==old.snf(old.circ(old.fold(F,p**j)),p)
                counts['recursive_prefix_profiles']+=1
        if idx>=len(cases)-3:
            examples[f'control_{idx-(len(cases)-3)}']={'p':p,'a':a,'k':k,'profile':fmt(M),'defects':{str(h):z for h,z in sorted(cache.items())},'poly_stats':stats}
    # Real evaluation of arbitrary-h glue on analytically known rational branch spectra.
    # F=Norm - p^s, all Smith branches scalar and exact, expected closed-law SNF.
    for p,a,s in [(2,6,2),(2,7,2),(3,4,2),(2,8,3)]:
        print("Large case",p,a,s,file=sys.stderr,flush=True)
        n=p**a;d=p**s;bs=rational_branches(p,a,[n-d]+[-d]*a)
        stats={};t0=time.perf_counter();M,cache=sparse(p,a,bs,stats);sec=time.perf_counter()-t0
        assert M==Counter({0:1,s:n-2,2*s:1})
        for h,z in cache.items():assert z==max(0,min(h,2*s-h))
        counts['large_analytic_families']+=1
        examples[f'large_{p}_{a}']={'p':p,'a':a,'k':1,'N':n,'profile':fmt(M),'seconds':sec,'defects':len(cache),'dense_glue_cells':2*(p**(a-1))*n,'poly_stats':stats,'polynomial_degree_bound':p**(a-1)}
    result={'status':'PASS','scope':'new exact polynomial solver; no Lean/GLN execution','counts':dict(counts),'examples':examples,'seconds':time.time()-start}
    print(json.dumps(result,indent=2))
    with open('KFM_GLN_6_results.json','w') as f:json.dump(result,f,indent=2)
if __name__=='__main__':main()
