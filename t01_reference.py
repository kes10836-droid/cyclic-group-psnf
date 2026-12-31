"""Reference evaluator from the KFM-GLN.0 checkpoint; no execution of GLN."""
from collections import Counter
from itertools import product
from math import comb,inf
import sympy as S
from sympy.matrices.normalforms import smith_normal_form

def val(x,p):
    x=abs(int(x))
    if x==0:return inf
    v=0
    while x%p==0:x//=p;v+=1
    return v

def rank_fp(B,p):
    B=[list(map(lambda x:int(x)%p,row)) for row in B]
    if not B:return 0
    r=0
    for j in range(len(B[0])):
        i=next((i for i in range(r,len(B)) if B[i][j]),None)
        if i is None:continue
        B[r],B[i]=B[i],B[r]
        d=pow(B[r][j],-1,p)
        B[r]=[(x*d)%p for x in B[r]]
        for i in range(r+1,len(B)):
            a=B[i][j]
            if a:B[i]=[(x-a*y)%p for x,y in zip(B[i],B[r])]
        r+=1
    return r

def scalars(f,p):
    assert len(f)==p and len(set(f))>1
    d=int(min(val(x,p) for x in f))
    g=[x//p**d for x in f]
    s=val(sum(g),p)
    coeff=[sum(g[c]*comb(c,k) for c in range(k,p)) for k in range(p)]
    a=[coeff[k]-coeff[-1]*comb(p,k+1) for k in range(p-1)]
    t=min((p-1)*val(x,p)+k for k,x in enumerate(a) if x)
    return d,s,int(t)

def t01(p,m,r,f):
    d,s,t=scalars(f,p); e=p-1
    H=Counter({0:1})
    for _ in range(r):
        Q=Counter()
        for w,c in H.items():
            for j in range(p):Q[w+j]+=c
        H=Q
    def addE(k,n=1):
        assert k>=0
        a,u=divmod(k,e)
        M[a]+=n*(e-u)
        if u:M[a+1]+=n*u
    M=Counter()
    if s==inf:M[inf]+=1;addE(t-1)
    elif s==0:
        assert t==0;M[0]+=p
    elif t<=e*s:M[int(s)+1]+=1;addE(t-1)
    else:
        assert s==1;M[0]+=1;addE(t+1)
    for w,n in H.items():
        if w:
            M[inf]+=n;addE(t+w-1,n)
    M[inf]+=p**(m+1)-p**(r+1)
    M=Counter({x if x==inf else x+d:n for x,n in M.items() if n})
    assert sum(M.values())==p**(m+1)
    return M

def loclen_closed(p,m,r,f):
    d,s,t=scalars(f,p)
    R=p**r*(p-1)+(s!=inf)
    # r*p^r*(p-1) always even.
    L=d*R+p**r*(t-1)+r*p**r*(p-1)//2+(0 if s==inf else int(s)+1)
    return R,L

def Tmatrix(p,m,B,f):
    words=list(product(range(p),repeat=m))
    P=[(a,c) for a in words for c in range(p)]
    C=[]
    for a,c in P:
        row=[]
        for b,d in P:
            dot=sum(a[i]*B[i][j]*b[j] for i in range(m) for j in range(m))
            row.append(f[(c-d-dot)%p])
        C.append(row)
    return S.Matrix(C)

def snfhist(A,p):
    D=smith_normal_form(A,domain=S.ZZ)
    h=Counter(val(D[i,i],p) for i in range(min(D.rows,D.cols)))
    if D.rows>D.cols:h[inf]+=D.rows-D.cols
    return +h

def modhist(A,p,h=12):
    P=p**h
    rows,cols=A.shape
    X=[[int(x)%P for x in row] for row in A.tolist()]
    hist=Counter()
    for k in range(min(rows,cols)):
        best=h;ij=None
        for i in range(k,rows):
            for j in range(k,cols):
                v=val(X[i][j],p)
                if v<best:best=v;ij=(i,j)
                if best==0:break
            if best==0:break
        if ij is None:break
        i,j=ij;X[k],X[i]=X[i],X[k]
        for row in X:row[k],row[j]=row[j],row[k]
        q=p**best
        u=pow(X[k][k]//q,-1,P)
        for j in range(k,cols):X[k][j]=(X[k][j]*u)%P
        assert X[k][k]==q
        for i in range(k+1,rows):
            assert X[i][k]%q==0
            a=X[i][k]//q
            if a:
                for j in range(k+1,cols):X[i][j]=(X[i][j]-a*X[k][j])%P
            X[i][k]=0
        hist[best]+=1
    hist[inf]+=rows-sum(hist.values())
    return +hist

def tail(H,a):
    a=max(0,a)
    return sum(n for v,n in H.items() if v>a)
def rank(H):
    return sum(H.values())-H[inf]
def loclen(H):
    return sum(v*n for v,n in H.items() if v!=inf)
def kerexp(H,h):
    return sum(min(v,h)*n for v,n in H.items())
def lento(H,h):
    return sum(max(0,h-v)*n for v,n in H.items() if v!=inf)

def fmt(h):
    return {str(k):v for k,v in sorted(h.items())}
