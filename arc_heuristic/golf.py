# fmt: off
# ruff: noqa: E401,E402,E701,E702,E731,E741,F402
Bk='checker'
Bj='empty_rows'
Bi='points'
Bh='exception'
Bg='plus_width'
Bf='double'
Be='nonzero'
Bd='halves'
Bc='frequency'
Bb='marker'
Ba='minority'
BZ='stable'
Aw='largest'
Av='framed'
Au='reverse'
At='solid'
Ad='square'
Ac='area'
Ab='pixels'
Aa='symmetric'
AZ='mono'
AY=dict
AX=isinstance
AQ='frame'
AP='self'
AK=slice
AJ=iter
AH=any
AG=map
AB='diagonal'
AA=next
A1='color'
A0=bool
v=enumerate
o=abs
d=list
e=all
a=sorted
Z=int
W=False
U=set
T=tuple
S=True
R=zip
N=None
M=range
E=min
D=max
A=len
import numpy as L
from functools import partial as O,lru_cache as Bl
from collections import Counter as A2
from itertools import product as A7,permutations as Bm,combinations as Ax
from numpy.lib.stride_tricks import sliding_window_view as s
X=L.nonzero
l=L.zeros
K=L.where
B=L.shape
P=L.unique
AL=L.full
AC=L.r_
Ae=L.argsort
m=L.bincount
b=L.zeros_like
A8=L.pad
k=L.sum
C=L.copy
A9=L.concatenate
AI=L.kron
x=L.indices
J=L.max
F=L.any
f=L.array
Q=L.flatnonzero
Af=L.vsplit
Ag=L.hstack
Ah=L.vstack
i=L.argmax
G=L.all
I=L.argwhere
H=L.min
u=L.sign
A3=L.argmin
Ai=L.full_like
AM=L.fill_diagonal
V=L.count_nonzero
j=L.arange
AR=L.abs
A4=L.asarray
AD=L.ix_
h=L.ravel
AS=L.broadcast_to
Aj=L.split
c=L.array_equal
Ak=L.minimum
AN=L.sqrt
AO=L.tile
Al=L.diff
t=L.rot90
AE=L.maximum
p=L.ptp
y=L.isin
def q(g):
	A,B=X(g)
	if not A.size:return
	return g[H(A):J(A)+1,H(B):J(B)+1]
def Bn(g):A=l(B(g),dtype=A0);C=g[:,1:]==g[:,:-1];D=g[1:]==g[:-1];A[:,1:]|=C;A[:,:-1]|=C;A[1:]|=D;A[:-1]|=D;return K(A,g,0)
def AT(g):
	A={}
	for(B,C)in R(*X(g)):A.setdefault(g[B,C],[]).append((B,C))
	return A.values()
def Y(g,monochrome):
	J,K=B(g);A=g.tolist()
	for G in M(J):
		for H in M(K):
			L=A[G][H]
			if not L:continue
			A[G][H]=0;I=[(G,H)]
			for(C,D)in I:
				for(E,F)in((C-1,D),(C+1,D),(C,D-1),(C,D+1)):
					if 0<=E<J and 0<=F<K:
						N=A[E][F]
						if N and(not monochrome or N==L):I.append((E,F));A[E][F]=0
			yield I
def Ay(g,groups,select):
	D=select(groups,key=A,default=N)
	if not D:return
	B,C=A4(D).T;E=l((p(B)+1,p(C)+1),dtype=g.dtype);E[B-H(B),C-H(C)]=g[B,C];return E
def Bo(g):
	if E(B(g))<3:return
	return g[1:-1,1:-1]
def Bp(g,foreground=W):
	B=P(g[g!=0]if foreground else g)
	if A(B)!=2:return
	C,D=B;return K(g==C,D,K(g==D,C,g))
def Am(g,extreme,shape=(1,1)):
	D,B=P(g,return_counts=S);C=D[B==extreme(B)]
	if A(C)!=1:return
	return AL(shape,C[0],dtype=g.dtype)
def Az(g):A=AC[S,F(g[1:]!=g[:-1],1)];B=AC[S,F(g[:,1:]!=g[:,:-1],0)];return g[AD(A,B)]
def A_(g,axis,toward_end):A=g!=0 if toward_end else g==0;B=Ae(A,axis,kind=BZ);return L.take_along_axis(g,B,axis=axis)
def Bq(g):A=m(h(g),minlength=10);A[0]=0;B=1+k(A[:,N]>A,0);B[0]=0;return B[g]
def Br(g):
	B=b(g)
	for C in Y(g,monochrome=S):D,E=R(*C);B[D,E]=A(C)
	return B
def B0(g,diagonal):
	B=A8(g!=0,1);A=s(B,(3,3))
	if diagonal:return k(A,(-1,-2))-(g!=0)
	return k(A[...,[0,1,1,2],[1,0,2,1]],-1)
def Bs(g,feature,mapping):
	B=feature(g);A=C(g)
	for(D,E)in mapping.items():A[B==D]=E
	return A
def Bt(d,feature):
	B=A9([h(feature(A))for(A,B)in d]);G=A9([h(A)for(A,B)in d]);C=A9([h(A)for(B,A)in d]);D={}
	for E in P(B[G!=C]):
		A=C[B==E]
		if F(A!=A[0]):return
		D[Z(E)]=Z(A[0])
	return D
def B1(empty):
	A=empty;E,F=B(A);C=b(A)
	for D in Y(A,W):
		if e(0<A<E-1 and 0<B<F-1 for(A,B)in D):C[T(R(*D))]=S
	return C
def B2(g,axis,gap,count):
	D=count;A=axis;C,E=divmod(B(g)[A]-gap*(D-1),D)
	if E or C<=0:return
	return[g.take(M(B,B+C),A)for B in M(0,B(g)[A],C+gap)]
def B3(panels):return sum((B!=0).astype(Z)<<A for(A,B)in v(panels))
def Bu(g,axis,gap,count,mode):
	B=mode;A=B2(g,axis,gap,count)
	if A is N:return
	if AX(B,L.ndarray):return B[B3(A)]
	if B=='last':A.reverse()
	return L.select([A!=0 for A in A],A,0)
def Bv(examples,count):
	B=examples;C=l(2**count,dtype=Z);D=A9([h(B3(A))for(A,B)in B]);F=A9([h(A)for(B,A)in B])
	for E in P(D):
		A=F[D==E]
		if not G(A==A[0]):return
		C[E]=A[0]
	return C
def Bw(g,dy,dx):F,G=B(g);A,C=X(g);D=(A+dy>=0)&(A+dy<F)&(C+dx>=0)&(C+dx<G);E=b(g);E[A[D]+dy,C[D]+dx]=g[A[D],C[D]];return E
def Bx(g,grouping):
	C=grouping;I=AT(g)if C==A1 else Y(g,C==AZ)
	for K in I:A,B=A4(K).T;D,E=H(A),H(B);F=g[D:J(A)+1,E:J(B)+1];G=b(F);G[A-D,B-E]=g[A,B];yield(G,F)
def AF(g,grouping):
	B=grouping
	if B==A1:return d(AT(g))
	if B=='empty':return d(Y(g==0,S))
	if B==AZ:return d(Y(g,S))
	if B==Ba:J=i(m(h(g)));return d(Y(K(g==J,0,g+1),S))
	A=U(R(*X(g)));G=[]
	for C in a(A):
		if C not in A:continue
		F=[C];A.remove(C)
		for(H,I)in F:
			for D in M(H-1,H+2):
				for E in M(I-1,I+2):
					if(D,E)in A and g[D,E]==g[C]:A.remove((D,E));F.append((D,E))
		G.append(F)
	return G
def B4(g,cells):
	D=cells;P,Q=A4(D).T;M,N,T,V=H(P),H(Q),J(P),J(Q);C=l((T-M+1,V-N+1),dtype=A0);C[P-M,Q-N]=S;h=B(C),C.tobytes();W,O=B(C);d=0
	if E(W,O)>=3 and not G(C):
		for i in Y(~C,S):
			if e(0<A<W-1 and 0<B<O-1 for(A,B)in i):d+=1
	j=U(D);X,a=[],U()
	for(F,I)in D:
		b=[]
		for(K,L)in((F-1,I),(F+1,I),(F,I-1),(F,I+1)):
			if(K,L)in j:b.append((F-K,I-L))
			elif 0<=K<A(g)and 0<=L<B(g)[1]and g[K,L]:a.add(Z(g[K,L]))
		if A(b)==1:X.append(b[0])
	f=M==0 or N==0 or T+1==A(g)or V+1==B(g)[1];k={'all':1,'singleton':Z(A(D)==1),'edge':Z(f),'holes':d,At:Z(G(C)),'enclosed_square':Z(not f and W==O and G(C)),Aa:Z(c(C,C[::-1])or c(C,C[:,::-1])),'parity':O%2,'tips':sum(A*B for(A,B)in R(*X))if A(X)==2 else 2,'touch':10*Z(g[D[0]])+AA(AJ(a))if A(a)==1 else-1,A1:Z(g[D[0]])};return(M,N,T,V),h,k
def B5(g,grouping,action):
	K=action;J=AF(g,grouping);M=[B4(g,A)for A in J];L=a(U(AG(A,J)),reverse=S);V=A2(B for(A,B,A)in M);W=A2(AG(A,J))
	for(N,(Y,b,O))in R(J,M):
		F,C,H,G=Y;I=A(N);O.update(unique=Z(V[b]==1),frequency=W[I],extreme=Z(I==L[0])-Z(I==L[-1]),rank=L.index(I)+1,height=H-F+1,width=G-C+1,area=I)
		if K==Ab:P=T(R(*N))
		else:
			if K=='halo':F,C=D(0,F-1),D(0,C-1);H,G=E(A(g)-1,H+1),E(B(g)[1]-1,G+1)
			elif K=='floor':F=H=A(g)-1;C=G=(C+G)//2
			Q,c=X(g[F:H+1,C:G+1]==0)
			if not A(Q):continue
			P=Q+F,c+C
		yield(P,O)
def By(g,grouping,action,feature,mapping):
	B=C(g)
	for(E,D)in B5(g,grouping,action):
		A=mapping.get(D[feature])
		if A is not N:B[E]=D[A1]if A==AP else A
	return B
def Bz(d,grouping,action):
	I=action;H=grouping;B=[]
	for(J,P)in d:
		Q=J!=P
		for(K,R)in B5(J,H,I):
			D=P[K]
			if not G(D==D[0]):return
			B.append((R,Z(D[0]),F(J[K]!=D)));Q[K]=W
		if F(Q):return
	if not B:return
	for E in B[0][0]:
		L={A[E]for(A,C,B)in B if B}
		if not L or A(L)>6:continue
		C={}
		for M in a(L):
			N=[(A[A1],B)for(A,B,C)in B if A[E]==M]
			if e(A==B for(A,B)in N):C[M]=AP
			elif A({A for(B,A)in N})==1:C[M]=N[0][1]
			else:break
		else:S='_'.join(f"{A}to{B}"for(A,B)in C.items());T=O(By,grouping=H,action=I,feature=E,mapping=C);yield(A(C),f"synthobj_{H}_{I}_{E}_{S}",T)
def B_(g,source,erase):
	F=source;B=d(Y(g,S))
	if not B:return C(g)
	G=C(g)
	if F==Au:
		O=a(B,key=A)
		for(V,H)in R(O,reversed(O)):G[T(R(*V))]=g[H[0]]
		return G
	I=[B4(g,A)for A in B];J=[A for(A,B,B)in I]
	if F in(Av,AQ):P={B:A for(B,(C,D,E,G))in v(J)for(A,(H,K,L,M))in v(J)if B!=A and H<=C and K<=D and L>=E and M>=G and(F==AQ or I[A][2]['holes'])};L=U(P)
	else:W=1 if F==Bb else D(AG(A,B));L={B for(B,C)in v(B)if A(C)==W}
	for(M,X)in v(B):
		Q=T(R(*X))
		if M in L:
			if erase:G[Q]=0
			continue
		Z,b,c,e=J[M];K={}
		for N in a(L):
			if F in(Av,AQ)and I[N][1]!=I[M][1]:continue
			f,h,i,j=J[N];K[N]=D(f-c,Z-i,0)+D(h-e,b-j,0)
		if K:
			H=E(K,key=K.get)
			if F==AQ:H=P[H]
			G[Q]=g[B[H][0]]
	return G
def C0(d):
	if not d or AH(B(A)!=B(C)for(A,C)in d):return{}
	J=AH(F((A!=0)&(A!=B))for(A,B)in d);D=AH(F((A==0)&(A!=B))for(A,B)in d)
	if not(J or D):return{}
	A=[]
	if not D:A.extend((A,Ab)for A in(AZ,AB,A1))
	if not J:
		A.append(('empty',Ab))
		for E in('gaps','halo','floor'):A.extend((A,E)for A in(AZ,A1,AB))
	if e(i(m(h(A)))!=0 for(A,B)in d):A.append((Ba,Ab))
	H={}
	if not D and e(G(y(A[A!=0],B))for(B,A)in d):
		for I in(Bb,Aw,Av,AQ,Au):
			for K in(W,S)if I!=Au else(W,):
				C=O(B_,source=I,erase=K)
				if e(c(C(A),B)for(A,B)in d):N='erase'if K else'keep';H[f"synthobj_transfer_{I}_{N}"]=C;break
	L=[]
	for(P,E)in A:
		M=a(Bz(d,P,E),key=lambda p:p[0])
		if M:L.append(M[0])
	for(R,Q,C)in a(L,key=lambda p:p[0]):H[Q]=C
	return H
def AU(g):B=A8(g,((1,0),(0,0)));C=K(B,j(A(B))[:,N],0);return L.take_along_axis(B,AE.accumulate(C[:-1],axis=0),axis=0)
def AV(g):
	B=b(g)
	for C in M(1,A(g)):D=g[C-1,:-1];B[C,1:]=K(D,D,B[C-1,:-1])
	return B
def B6(g):
	q='above';p='left';o='smallest';n='border';W,X=B(g);C={AP:g};r=A8(g,1);a={'n':(0,1),'w':(1,0),'s':(2,1),'e':(1,2),'nw':(0,0),'sw':(2,0),'se':(2,2),'ne':(0,2)}
	for(s,(b,c))in a.items():C[s]=r[b:b+W,c:c+X]
	C.update(above=AU(g),below=AU(g[::-1])[::-1],left=AU(g.T).T,right=AU(g[:,::-1].T).T[:,::-1],ray_nw=AV(g),ray_sw=AV(g[::-1])[::-1],ray_ne=AV(g[:,::-1])[:,::-1],ray_se=AV(g[::-1,::-1])[::-1,::-1],flip_h=g[:,::-1],flip_v=g[::-1],turn=g[::-1,::-1]);O=m(h(g),minlength=10);M=Q(O[1:])+1
	for(t,u)in(('common',J),('rare',H)):d=M[O[M]==u(O[M])]if M.size else M;C[t]=Ai(g,d[0]if d.size==1 else 0)
	P=L.stack([C[A]for A in a]);G={'edges':V(P[:4],0),'corners':V(P[4:],0),'around':V(P,0),'like':k(P[:4]==g,0),'bend':(C['n']|C['s']!=0)&(C['w']|C['e']!=0),'row':AS(V(g,1)[:,N],B(g)),'col':AS(V(g,0),B(g)),Bc:O[g],'between_h':(C[p]==C['right'])&(C[p]!=0),'between_v':(C[q]==C['below'])&(C[q]!=0),Ac:l(B(g),Z),n:l(B(g),A0),Ad:l(B(g),A0),At:l(B(g),A0),Aa:l(B(g),A0),Aw:l(B(g),A0),o:l(B(g),A0)}
	for K in Y(g+1,S):I,F=R(*K);f,i=D(I)-E(I)+1,D(F)-E(F)+1;G[Ac][I,F]=A(K);G[n][I,F]=E(I)==0 or D(I)==W-1 or E(F)==0 or D(F)==X-1;G[Ad][I,F]=f==i;G[At][I,F]=f*i==A(K);K=U(K);v=E(F)+D(F);G[Aa][I,F]=e((A,v-B)in K for(A,B)in K)
	if M.size:T=G[Ac];j=T[g!=0];G[Aw]=(g!=0)&(T==J(j));G[o]=(g!=0)&(T==H(j))
	return C,G
def B7(mask):A='little';return Z.from_bytes(L.packbits(mask,bitorder=A),A)
def C1(colors,tests,target):
	G=target;E=colors;H=(1<<G.size)-1;I={AP:E[AP]};I.update({str(A):A for A in P(G)});I.update(E);F={}
	for(Q,B)in I.items():
		A=B7(G==B)
		if A:F.setdefault(A,Q)
	J={}
	for(L,K)in{**E,**tests}.items():
		for B in P(K):
			if B>9:continue
			M='le'if L in(Ac,Bc,'row','col')else'eq';A=B7(K<=B if M=='le'else K==B)
			if A and A!=H and H^A not in J:J.setdefault(A,(L,M,Z(B)))
	@Bl(maxsize=128)
	def C(group,depth):
		G=depth;B=group
		for(Q,R)in F.items():
			if B&Q==B:return 0,R
		if not G:return
		E={}
		for(S,P)in J.items():
			A=S&B;H=B^A
			if not A or not H or A in E or H in E:continue
			K=D((A&B).bit_count()for B in F);K+=D((H&A).bit_count()for A in F)
			if K==B.bit_count():return 1,(P,C(A,0)[1],C(H,0)[1])
			E[A]=K,P
		if G==1:return
		I=N
		for A in a(E,key=lambda k:-E[k][0])[:3]:
			L=C(A,G-1)
			if L is not N:
				M=C(B^A,G-1)
				if M is not N:
					O=1+L[0]+M[0]
					if I is N or O<I[0]:I=O,(E[A][1],L[1],M[1])
					if O==2:break
		return I
	O=C(H,4);C.cache_clear();return N if O is N else O[1]
def An(tree):
	A=tree
	if AX(A,str):return A
	(B,C,D),E,F=A;return f"{B}_{C}{D}({An(E)}:{An(F)})"
def C2(g,tree):
	E,A=B6(g);F={**E,**A}
	def D(node):
		A=node
		if AX(A,str):return Z(A)if A.isdigit()else E[A]
		(B,G,C),H,I=A;J=F[B]<=C if G=='le'else F[B]==C;return K(J,D(H),D(I))
	return C(AS(D(tree),B(g)))
def C3(d):
	if not d or AH(B(A)!=B(C)for(A,C)in d):return{}
	C=[B6(A)for(A,B)in d];D,E=({B:A9([h(C[A][B])for C in C])for B in C[0][A]}for A in(0,1));A=C1(D,E,A9([h(A)for(B,A)in d]))
	if A is N:return{}
	return{'induce_'+An(A):O(C2,tree=A)}
def C4(grid,mask,mode):
	F=mask;C=grid
	if F==Bd:
		if D(B(C))!=E(B(C))*2:return
		H,I=Aj(C,2,i(B(C)));J,K=a((H,I),key=lambda g:A(P(g)));return AI(K,J!=0)
	if F==Be:G=C!=0
	elif F=='mode':G=C==i(m(h(C)))
	else:G=C==F
	if D(B(C))**2>30:return
	if mode=='copy':return AI(G,C)
	return AI(C,G)
def C5(g):
	C,B=P(g[g!=0],return_counts=S)
	if not A(C)or D(B)>30:return
	E=Ae(-B,kind=BZ);F=j(D(B))[:,N];return K(F<B[E],C[E],0)
def C6(g):
	A=g[g!=0]
	if 0<A.size<=30:return A[N,:]
def Ao(g,axis,mode):
	L=axis;A=g.swapaxes(0,L);C,H=B(A);I={Ad:H,Bf:2*C,Bg:C+H}[mode]
	if not C<I<=30:return
	for E in M(1,C):
		N,O=A[:-E],A[E:]
		if c(N,O):return A[j(I)%E].swapaxes(0,L)
		S,J=X(N);T,P=X(O)
		if not J.size or not c(S,T):continue
		K=P[0]-J[0]
		if not G(P-J==K)or not c(N[S,J],O[T,P]):continue
		F=l((I,H),dtype=A.dtype);F[:C]=A
		for R in M(C,I):D=Q(F[R-E]);D=D[(D+K>=0)&(D+K<H)];F[R,D+K]=F[R-E,D]
		return F.swapaxes(0,L)
def C7(g,axis):
	A=B(g)[axis]
	if A<2 or 4*(A-1)+1>30:return
	C=j(4*(A-1)+1)%(2*(A-1));return g.take(Ak(C,2*(A-1)-C),axis)
def C8(g):
	if B(g)[0]!=1 or B(g)[1]<2 or not g[0,0]:return
	A=B(g)[1];C,D=x((A//2,A));return K(D<V(g)+C,g[0,0],0)
def C9(g):
	if D(B(g))>28:return
	A=A8(g,1,mode='edge');A[AD([0,-1],[0,-1])]=0;return A
def CA(g):
	C,D=B(g);A=g.diagonal();A=A[A!=0]
	if C!=D or C>15 or not A.size:return
	E,F=x((2*C,2*D));return A[AE(E,F)%A.size]
def CB(g):
	A,C=B(g)
	if A%2 or C%2 or D(A,C)>15:return
	E=g.reshape(A//2,2,C//2,2);G=J(E,(1,3))
	if F((E!=0)&(E!=G[:,N,:,N])):return
	return G.repeat(4,0).repeat(4,1)
def B8(g,strip=W):
	K=strip;G,H=B(g)
	if K:
		C=H*V(g)
		if G!=1 or not 0<C<=30:return
		L=C,C
	else:
		if D(G,H)>15:return
		L=2*G,2*H
	J=l(L,dtype=g.dtype)
	for(I,A)in R(*X(g)):
		if K:F=j(C-A);J[C-1-F,A+F]=g[I,A]
		else:F=j(E(2*G-I,2*H-A));J[I+F,A+F]=g[I,A]
	return J
def CC(g,ink):
	C=A(U(g.flat)-{0})
	if not C or D(B(g))*C>30:return
	E=g.repeat(C,0).repeat(C,1);I,K=X(E[:-C,:-C])
	if not I.size:return
	N,O=B(E)
	for(P,L)in((H(I),-1),(J(I),1)):
		for(Q,M)in((H(K),-1),(J(K),1)):
			F,G=P+L,Q+M
			while 0<=F<N and 0<=G<O and not E[F,G]:E[F,G]=ink;F,G=F+L,G+M
	return E
def CD(g):
	C,a=B(g)
	if C!=a or C*C>30:return
	L,N=P(g[g!=0],return_counts=S)
	if A(L)!=2 or E(N)!=1:return
	F,T=X(g);D=Z(AN(A(F)))
	if D<2 or D**2!=A(F)or p(F)!=p(T)or p(F)!=D-1:return
	O=f([H(F),H(T)]);U=I(g==L[A3(N)])[0]
	if not G(y(U-O,[0,D-1])):return
	Q=2*(U-O)//(D-1)-1
	if not c(O,K(Q>0,0,C-D)):return
	R,J=C*C,C*C//2;V=l((R,R),dtype=g.dtype)
	for b in M(2):W,Y=K(Q>0,0,R-J)+b*J*Q;V[W:W+J,Y:Y+J]=L[i(N)]
	return V
def B9(g,first,second):A=first(g);return N if A is N else second(A)
def CE(g):
	if D(B(g))<=15:return AO(g,(2,2))
def A5(lines):A=Q(Al(AC[W,~lines,W]));return[AK(A,B)for(A,B)in A.reshape(-1,2)]
def BA(mask):return[A.stop-A.start for B in(*mask,*mask.T)for A in A5(~B)]
def BB(g,divider,mode,ink=N):
	D=mode;C=divider;F=A5(G(g==C,1));H=A5(G(g==C,0))
	if E(A(F),A(H))<2:return
	I=l((A(F),A(H)),Z);J=[]
	for(K,O)in v(F):
		for(L,Q)in v(H):
			B=g[O,Q]
			if D==A1:
				M=P(B[B!=C])
				if A(M)!=1:return
				I[K,L]=M[0]
			elif D=='count':
				if V(B)==2:I[K,L]=ink
			elif P(B).size>1:J.append(B)
	if D==Bh:return J[0]if A(J)==1 else N
	return I
def BC(g,mode=A1):
	for B in P(g):
		A=BB(g,B,mode)
		if A is not N:return A
def CF(g):
	for B in(g,g.T):
		C=d(AY.fromkeys(B[0]))
		if A(C)>1 and e(d(AY.fromkeys(A))==C for A in B):D=f([C]);return D if B is g else D.T
def CG(g):
	if B(g)[0]%B(g)[1]:return
	D=Af(g,B(g)[0]//B(g)[1]);C=[A for A in D if not c(A,A.T)];return C[0]if A(C)==1 else N
def CH(g):
	for(C,D)in v(B(g)):
		if D%2==0:
			A,E=Aj(g,2,C)
			if c(A,E):return A
def CI(g,order):
	E,F=B(g)
	if E%2 or F%2:return
	A=[B for A in Af(g,2)for B in L.hsplit(A,2)];C=b(A[0])
	for D in order:C=K(A[D],A[D],C)
	return C
def CJ(g):
	A,C=B(g)
	if not(A%2 and C%2 and A>1 and C>1):return
	F=g[A//2,C//2];D=K(g[:A//2,:C//2],F,0);E=Ag((D,D[:,::-1]));return Ah((E,E[::-1]))
def BD(g,corners=W):
	if corners:
		if E(B(g))<5:return
		C=g[::B(g)[0]-1,::B(g)[1]-1];D=g[2:-2,2:-2]
	else:
		I=Q(G(g==g[:,:1],1));J=Q(G(g==g[:1],0))
		if A(I)!=1 or A(J)!=1:return
		L=A5(j(A(g))==I[0]);M=A5(j(B(g)[1])==J[0])
		if A(L)!=2 or A(M)!=2:return
		N=a((g[A,B]for A in L for B in M),key=lambda a:a.size);C,D=N[0],N[-1]
	F,H=B(D);O,P=B(C)
	if not E(F,H)or F%O or H%P:return
	return K(D,C.repeat(F//O,0).repeat(H//P,1),0)
def CK(g):
	A=g[AD(G(g,1),G(g,0))]
	if E(B(A))<2:return
	F=i(m(h(A)));D=s(A,(2,2));C=D[:,:,0,0];H=G(D==C[:,:,N,N],(2,3));return q(K(H&(C!=F),C,0))
def CL(g):
	E,F=(Q(G(g,A))for A in(1,0))
	if A(E)!=2 or A(F)!=2:return
	B=C(g[E[0]:E[1]+1,F[0]:F[1]+1])
	for I in(B,B[::-1],B.T,B.T[::-1]):
		for D in I.T[1:-1]:
			H=Q(D[1:-1]==D[0])
			if H.size:D[1:H[-1]+1]=D[0]
	return B
def BE(g,marker,fill):
	I=marker;F=g==I;J=d(R(*X(F)))
	for(L,N)in J:
		for G in M(D(L-1,0),E(L+2,B(g)[0])):
			for H in M(D(N-1,0),E(N+2,B(g)[1])):
				if g[G,H]and not F[G,H]:F[G,H]=S;J.append((G,H))
	C=K(F,g,0);O=P(C[(C!=I)&(C!=0)])
	if A(O)==1:C[C==I]=O[0]if fill else 0;return q(C)
def CM(g,marker):
	E=A8(g,1);A=l((3,3),Z)
	for(B,C)in I(g==marker):D=E[B:B+3,C:C+3];A=K(D,D,A)
	return A
def CN(g,marker):
	I=marker;C=[];D=N
	for Q in A5(~F(g,0)):
		B=g[:,Q];E=a(R(*X(B==I)),key=lambda p:p[1]);M=P(B[(B!=I)&(B!=0)])
		if not E or A(M)!=1:return
		G=0 if D is N else D-E[0][0];D=E[-1][0]+G;O=X(B)[0]+G
		if H(O)<0 or J(O)>=A(g):return
		C.append(L.roll(K(B,M[0],0),G,axis=0))
	if C:return Ag(C)
def CO(g):
	E=P(g[g!=0]);C=Z(AN(V(g)))
	if A(E)!=2 or C**2!=V(g):return
	D,I=[q(g==A)for A in E]
	for G in M(C-B(D)[0]+1):
		for H in M(C-B(D)[1]+1):
			F=l((C,C),A0);F[G:G+B(D)[0],H:H+B(D)[1]]=D
			if c(q(~F),I):return K(F,*E)
def CP(g):
	K=i(m(h(g)));C=[]
	for L in P(g[g!=K]):
		G=q(g==L);F=D(BA(G));J=D(B(G))
		if B(G)[0]!=B(G)[1]:J=D(J,2*F+1)
		C.append((J,F,L))
	if not C:return
	H=A(C)*2+(-1 if E(C)[0]==1 else 1);M=AL((H,H),K)
	for(I,(R,F,N))in v(a(C,reverse=S)):
		O=M[I:H-I,I:H-I]
		for Q in(O,O.T):Q[[0,-1],:F]=N;Q[[0,-1],-F:]=N
	return M
def CQ(g):
	H=P(g[g!=0])
	if A(H)!=2:return
	for I in H:
		C=q(K(g==I,g,0));D,F=f(B(C))-2
		if E(D,F)<1 or not(G(C[[0,-1]])and G(C[:,[0,-1]])):continue
		J=q(K(g!=I,g,0));L,M=B(J)
		if D%L==0 and F%M==0:C[1:-1,1:-1]=J.repeat(D//L,0).repeat(F//M,1);return C
def BF(g,noisy):
	if noisy:
		G=P(g[g!=0])
		if A(G)!=2:return
		for(X,Z)in(G,G[::-1]):
			F=q(g==Z);H=L.gcd.reduce(BA(F))
			if H>1:return K(F[::H,::H],X,0)
	else:
		for M in Y(g,W):
			if A({g[A]for A in M})==1:continue
			I,J=R(*M);O=g[E(I):D(I)+1,E(J):D(J)+1];Q=C(g);Q[I,J]=0;F=q(Q)
			if F is N:return
			S,T=B(F);U,V=B(O)
			if S%U==0 and T%V==0:return K(F[::S//U,::T//V],O,0)
def CR(g,color,length):
	A=color
	if E(B(g))<2:return
	C=s(g==A,(2,2));return K(j(length)[N,:]<k(G(C,(2,3))),A,0)
def CS(g,color):A=color;B=sum(AH(g[B]==A for B in B)for B in Y(g,W));C=g[(g!=0)&(g!=A)];return f([[J(C,initial=0)if B==1 else 0]])
def BG(g):return D(AG(A,Y(g,W)),default=0)
def CT(g,labels):
	A=labels;B=BG(g)
	if B in A:return f([[A[B]]])
def CU(g,color):
	B,C=X(g==color)
	if B.size and H(B)>0 and J(B)<A(g)-1:return g[H(B)-1:J(B)+2,H(C):J(C)+1]
def CV(d):
	H=U.intersection(*(U(A.flat)for(A,B)in d))-{0};G=U.union(*(U(A.flat)for(B,A)in d))-{0};D,F=d[0]
	if e(B(A)==(1,1)for(C,A)in d):
		for C in a(H):yield O(CS,color=C)
		I={BG(A):Z(B.item())for(A,B)in d}
		if A(I)<A(d):yield O(CT,labels=I)
		return
	yield BC;yield O(BC,mode=Bh);yield CF;yield CG;yield CH;yield CJ;yield CK;yield CL;yield CP;yield CO;yield CQ;yield O(BF,noisy=W);yield O(BF,noisy=S)
	if E(B(D))>4:yield BD;yield O(BD,corners=S)
	if B(D)==T(2*A for A in B(F)):
		for J in Bm(M(4)):yield O(CI,order=J)
	if E(B(D))>1 and A(F)==1 and A(G)==1:C=AA(AJ(G));yield O(CR,color=C,length=F.size)
	if A(G)==1:
		K=AA(AJ(G))
		for C in P(D):yield O(BB,divider=C,mode='count',ink=K)
	for C in a(H):
		yield O(CU,color=C);yield O(BE,marker=C,fill=W);yield O(BE,marker=C,fill=S)
		if B(F)==(3,3):yield O(CM,marker=C)
		if A(D)==A(F):yield O(CN,marker=C)
def r(mask):
	A,B=X(mask)
	if A.size:return L.s_[H(A):J(A)+1,H(B):J(B)+1]
def w(g):return i(m(h(g)))
def AW(g,bg=0):
	for C in Y(g!=bg,S):A,B=R(*C);yield g[E(A):D(A)+1,E(B):D(B)+1]
def CW(g):
	B=w(g);A=r(g!=B)
	if A:return K(g[A]==B,0,g[A])
def CX(g,color):return D(AW(g),key=lambda b:V(b==color),default=N)
def BH(g,skip):
	B=A2(g[g!=0])
	if A(B)>skip:return f([A for(A,B)in B.most_common()[skip:]])[:,N]
def CY(g):
	A=A2(g[g!=0])
	if A:
		B=D(A.values())
		if B>30:return
		C=[C for C in h(g.T)if A[C]==B];return AO(d(AY.fromkeys(C)),(B,1))
def CZ(g):
	for D in P(g[g!=0]):
		C=g[r(g==D)]
		if A(C)<2 or B(C)[0]!=B(C)[1]or not G(C==D):continue
		for F in(g,g.T):
			H=[P(A[(A!=0)&(A!=D)])for A in F];E=[B[0]for B in H if A(B)==1]
			if A(E)==A(C)and e(A(B)<=1 for B in H):I=AO(E,(A(E),1));return I.T if F is g else I
def BI(g,odd):
	A,C=B(g)
	if A%2 and C%2 and E(A,C)>=3:
		D=[B for A in(g[:A//2],g[A//2+1:])for B in(A[:,:C//2],A[:,C//2+1:])]
		if odd:F=A2(A.tobytes()for A in D);return AA((A for A in D if F[A.tobytes()]==1),N)
		return L.choose(i(L.stack(D)!=0,0),D)
def Ca(g,n):
	if 1<n<=E(B(g)):A=[B for A in(g[:n],g[-n:])for B in(A[:,:n],A[:,-n:])];return AE.reduce(A)
def Cb(g):
	A=B(g)[1]//2
	if A and B(g)[1]%2:C,D=g[:,:A],g[:,:A:-1];return K(C!=0,C,D)
def Cc(g):
	B=Q(G(g==g[:,:1],1));C=Q(G(g==g[:1],0))
	if A(B)and A(C):return g[::B[0]+1,::C[0]+1][:,::-1]
def Cd(g):
	C=w(g);A={A:g[r(g==A)]==A for A in P(g)if A!=C}
	if not A:return
	D,E=J([B(A)for A in A.values()],0);F=AL((D,E),C)
	for(M,G)in A.items():H,I=B(G);K,L=(D-H)//2,(E-I)//2;F[K:K+H,L:L+I][G]=M
	return F
def Ce(g):
	B=A(d(Y(g,W)))
	if 1<=B<=30:return L.eye(B,dtype=Z)*w(g[g!=0])
def BJ(g,n,color,mode):
	G=color;E=mode
	if E==Bi:D=g.T[g.T!=0]
	elif E==Bj:
		H=r(g)
		if not H:return
		D=[G]*V(F(g[H]==0,1))
	else:D=[G]*A(d(Y(g,W)))
	if A(D)<=n*n:
		I=l((n,n),dtype=Z);C=j(n*n).reshape(n,n)
		if E==Bk:C=C[k(x(B(C)),0)%2==0]
		else:C[1::2]=C[1::2,::-1]
		if A(D)<=C.size:I.flat[h(C)[:A(D)]]=D;return I
def Cf(g):
	if E(B(g))>=3:
		C=s(g,(3,3)).reshape(-1,9)
		for A in C:
			if A[0]and A[4]!=A[0]and V(A==A[0])==8:return A[4:5].reshape(1,1)
def Cg(g):
	B={}
	for A in P(g[g!=0]):
		F=g==A;C=g[r(F)]
		if G(C[0]==A)and G(C[-1]==A)and G(C[:,(0,-1)]==A):
			E=V(C!=A)
			if E:B[A]=E
	if B:return f([[D(B,key=B.get)]])
def Ch(g):
	F=[]
	for I in Y(g,S):
		J,L=R(*I);A=g[E(J):D(J)+1,E(L):D(L)+1];C=g[I[0]]
		if E(B(A))>=3 and G(A[[0,-1]]==C)and G(A[:,(0,-1)]==C):
			H=A[(A!=C)&(A!=0)]
			if H.size:F.append((H.size,K(A==C,w(H),A)))
	if F:return D(F,key=lambda p:p[0])[1]
def Ci(g):
	E=r(g)
	if E:
		D=g[E];C=Z(AN(A(D)))
		if B(D)==(C*C,C*C):F=D[::C,::C];return AI(F!=0,F)
def Cj(g,bg):
	F=d(AW(g))
	if bg:
		if not F:return
		I=E(E(B(A))for A in F);F=[];N=g!=0
		for(C,H)in R(*X(g)):
			if N[C,H]:
				K=g[C:C+I,H:H+I]
				if B(K)!=(I,I)or not G(N[C:C+I,H:H+I]):return
				N[C:C+I,H:H+I]=W;F.append(K)
	J=Z(AN(A(F)))
	if J<2 or A(F)!=J*J or A({B(A)for A in F})!=1:return
	L,M=B(F[0])
	if J*D(L,M)>30:return
	O=AL((J*L,J*M),bg)
	for K in F:
		C,H=X(K!=bg)
		if C.size:P=round(C.mean()*(J-1)/D(1,L-1));Q=round(H.mean()*(J-1)/D(1,M-1));O[P*L:(P+1)*L,Q*M:(Q+1)*M]=K
	return O
def Ck(g):
	for B in P(g):
		D=r(g==B)
		if not G(g[D]==B):continue
		A=C(g)
		for E in(g[::-1],g[:,::-1],g[::-1,::-1]):H=(A==B)&(E!=B);A[H]=E[H]
		if not F(A==B)and c(A,A[::-1])and c(A,A[:,::-1]):return A[D]
def Cl(g):
	E=r(g==0)
	if not E or not G(g[E]==0):return
	for B in(g,g.T):
		for F in M(1,A(B)):
			D=C(B)
			for H in M(F):D[H::F]=J(B[H::F],0)
			if G(D!=0)and c(D[B!=0],B[B!=0]):return(D if B is g else D.T)[E]
def Cm(g,table):
	D=table;B=P(g[g!=0])
	if A(B)==1 and B[0]in D:E,G,H,F=D[B[0]];C=l((E,E),dtype=Z);C[G],C[:,H]=F,F;return C
def BK(g):
	A,D=B(g)
	if(D+1)%(A+1)or A<2:return[]
	C=[]
	for E in M(0,D,A+1):
		I=g[:,E:E+A];F=r(I==0)
		if F:G,H=F;C.append((G.start,H.start,G.stop,H.stop))
		else:C.append(())
	return C
def Cn(g,table):
	C=table;B=BK(g)
	if B and e(A in C for A in B):return L.repeat([[C[A]]for A in B],A(B),1)
def Co(d):
	D,E={},{}
	for(F,C)in d:
		G=A(C)
		if B(C)!=(G,G):return
		H=P(F[F!=0])
		if A(H)==1:I,J=(i(V(C,A))for A in(1,0));D[H[0]]=G,I,J,C[I,J]
		for(K,L)in R(BK(F),C[:,0]):E[K]=L
	if D:yield O(Cm,table=D)
	if E:yield O(Cn,table=E)
def Cp(g):
	for I in P(g[g!=0]):
		R=r(g==I);D=g[R];K,L=B(D)
		if E(K,L)<3 or k(g==I)!=4 or not G(D[::K-1,::L-1]==I):continue
		O=C(g);O[R]=0;S=r(O)
		if not S:continue
		J=O[S]
		if not F(D[1:-1,1:-1])and B(J)==(K-2,L-2):H=C(D);W=J[:,0];H[1:-1,1:-1]=J if D[1,0]in W else J[:,::-1];return H
		Q=(D!=I)&(D!=0)
		if not F(Q):continue
		for T in M(2,E(K//A(J),L//B(J)[1])+1):
			N=J.repeat(T,0).repeat(T,1)
			for U in M(K-A(N)+1):
				for V in M(L-B(N)[1]+1):
					H=b(D);H[U:U+A(N),V:V+B(N)[1]]=N
					if c(H[Q],D[Q])and not F(H[D==I]):H[D==I]=I;return H
def Cq(g):
	for G in P(g[g!=0]):
		J=g[r(g==G)];K=r((g!=0)&(g!=G))
		if not K:continue
		A=C(g[K])
		if not c(L.add(B(J),2),B(A)):continue
		A[1:-1,1:-1]=J;M,N=B(A)
		for(D,F)in I(A==G):
			H=[D,M-1-D,F,N-1-F];O=[A[0,F],A[-1,F],A[D,0],A[D,-1]]
			if H.count(E(H))==1:A[D,F]=O[A3(H)]
		return A
def Cr(g):
	G=w(g);I=d(Y(g==G,S))
	if not I:return
	J,K=R(*D(I,key=A));F=g[E(J):D(J)+1,E(K):D(K)+1];F=F[AD(k(F==G,1)*2>B(F)[1],k(F==G,0)*2>A(F))]
	if E(B(F))<3 or A(P(F))!=2:return
	L,M=X(F!=G);H=C(F);H[L]=H[:,M]=F[L[0],M[0]];return H
def Cs(g):
	L=d(AW(g))
	if A(L)<2:return
	K=D(L,key=lambda b:b.size);H=C(K);N=w(K)
	if not N or not F(K==0):return
	for J in L:
		if J is K or E(B(J))<2 or not G(J)or not F(J==N):continue
		for U in M(4):
			O=t(J,U);P,Q=B(O)
			if P>A(H)or Q>B(H)[1]:continue
			V=s(H,(P,Q));R=G((V==0)==(O==N),(-1,-2))
			if F(R):S,T=I(R)[0];H[S:S+P,T:T+Q]=O;break
	if G(H):return H
def Ct(g):
	O=w(g);C=[(A,g[r(g==A)])for A in P(g)if A!=O]
	if not 2<=A(C)<=5:return
	K,H=D(C,key=lambda pair:pair[1].size);Q,R=B(H)
	for(L,I)in C:
		if L==K or E(B(I))<2:continue
		for N in M(2,5):
			J=(I==L).repeat(N,0).repeat(N,1)
			if A(J)<Q or B(J)[1]<R:continue
			S=s(J,B(H))
			if F(G(S==(H==K),(-1,-2))):return I
def Cu(g):
	for S in(0,1):
		if B(g)[S]%2:continue
		T=Aj(g,2,S)
		for(M,A)in(T,T[::-1]):
			N,H=w(M),w(A);E=P(A[A!=H])
			if not E.size or not G(y(E,M))or N==H:continue
			O=C(A);U=C(A);V=a(AW(M,N),key=lambda b:-k(y(b,E)))
			for D in V:
				Q,R=B(D)
				if not F(y(D,E))or F(D==N):continue
				W=s(U,(Q,R));X=K(y(D,E),D,H)
				for(J,L)in I(G(W==X,(-1,-2))):O[J:J+Q,L:L+R]=D;U[J:J+Q,L:L+R]=H
			if not c(O,A):return O
def Cv(d):
	yield Ck;yield Cl;yield Cf;yield Cg;yield Ch;yield CW;yield CY;yield CZ;yield Ce;yield O(BH,skip=0);yield O(BH,skip=1);yield Cb;yield Cc;yield O(BI,odd=S);yield O(BI,odd=W);yield Cd;yield Ci
	for D in P(d[0][1]):
		if D:yield O(CX,color=D)
		yield O(Cj,bg=D)
	C=A(d[0][1])
	if e(B(A)==(C,C)for(D,A)in d):
		yield O(Ca,n=C);yield O(BJ,n=C,color=N,mode=Bi);E=P(d[0][1])
		if A(E)==2 and not E[0]:
			for F in(Bj,Bk):yield O(BJ,n=C,mode=F,color=E[1])
	yield from Co(d);yield Cp;yield Cq;yield Cr;yield Cs;yield Ct;yield Cu
def Cw(g):
	if not F(g==0)or not F(g):return
	K,L=B(g);C,D=X(g);N=A(U(g.flat)-{0});O=(C+D)%N;I=l(N,Z);I[O]=g[C,D]
	if G(I)and c(I[O],g[C,D]):return I[k(x(B(g)),0)%N]
	for E in M(1,K+1):
		for H in M(1,L+1):
			if E*H>A(C):break
			J=l((E,H),Z);J[C%E,D%H]=g[C,D]
			if G(J)and c(J[C%E,D%H],g[C,D]):return AO(J,(K//E+1,L//H+1))[:K,:L]
def Cx(g):
	B=C(g);I={A[0]for A in g if G(A==A[0])}
	for E in U(g.flat)-{0}-I:
		for(J,K)in((g,B),(g.T,B.T)):
			for(F,L)in R(J,K):
				D=Q(F==E)
				if A(D)>=2:H=AK(D[0],D[-1]+1);L[H][F[H]==0]=E
	return B
def Cy(g):
	D,F=B(g)
	if(D+1)%3 or(F+1)%3 or E(D,F)<5:return
	G,H=(D+1)//3,(F+1)//3;I=[(AK(A,A+G-1),AK(B,B+H-1))for A in M(0,D,G)for B in M(0,F,H)]
	if G!=4 or H!=4:return
	for L in a(U(g.flat)-{0}):
		J=[A for A in I if L not in g[A]]
		if A(J)==1:
			K=C(g)
			for(N,O)in R(I,g[J[0]].flat):K[N]=O
			return K
def Cz(g):
	D=I(g==2);H=I(g==8)
	if not A(D)or not A(H):return
	for E in(0,1):
		if not U(D[:,1-E])&U(H[:,1-E]):continue
		J=u(H[0,E]-D[0,E])
		if not J:continue
		G=C(g);G[g==2]=0
		for K in M(B(g)[E]):
			D[:,E]+=J
			if F(D<0)or F(D>=B(g)):break
			if F(G[T(D.T)]==8):D[:,E]-=J;G[T(D.T)]=2;return G
def C_(g):
	H=I(g)
	if A(H)!=2:return
	E=i(B(g));F=g if E==0 else g.T;C,D=a(H[:,E])
	if C==D:return
	G=b(F)
	for J in M(C,A(F),D-C):K=F[C if(J-C)//(D-C)%2==0 else D];G[J]=K[K!=0][0]
	return G if E==0 else G.T
def D0(g):
	for A in(g,g.T):
		E={A[0]:B for(B,A)in v(A)if A[0]and G(A==A[0])}
		if not E:continue
		B=b(A)
		for(C,D)in E.items():B[D]=C;F,H=K(A==C);B[D+u(F-D),H]=C
		return B if A is g else B.T
def D1(g):
	B=C(g)
	for A in(2,1,3):
		D,E=K(g==A)
		if A==2:B[:,E]=A
		else:B[D,:]=A
	return B
def D2(g):
	D=I(g)
	if A(D)!=2:return
	B=C(g)
	for(F,(E,G))in R(L.array_split(B,2),D):B[E]=F[:,[0,-1]]=g[E,G]
	B[0]=B[0,0];B[-1]=B[-1,0];return B
def D3(g):
	D=C(g)
	for(J,L,N)in((1,7,W),(2,4,S)):
		O,P=K(g==J)
		for(G,H)in A7(M(-1,2),repeat=2):
			if o(G)+o(H)==1+N:E,F=O+G,P+H;I=(E>=0)&(F>=0)&(E<A(g))&(F<B(g)[1]);D[E[I],F[I]]=L
	D[g!=0]=g[g!=0];return D
def D4(g):
	L=C(g)
	for(D,F)in I(g):
		if E(D,F)<1 or D+1>=A(g)or F+1>=B(g)[1]:continue
		H=g[[D-1,D+1,D,D],[F,F,F-1,F+1]]
		if not H[0]or not G(H==H[0])or H[0]==g[D,F]:continue
		for(J,K)in A7(M(-2,3),repeat=2):
			if 0<=D+J<A(g)and 0<=F+K<B(g)[1]:
				if o(J)==o(K):L[D+J,F+K]=g[D,F]
				elif not J*K:L[D+J,F+K]=H[0]
	return L
def D5(g):
	E=q(g)
	if E is N or B(E)[0]!=B(E)[1]:return
	D=C(E)
	for O in M(1,4):
		G=t(E,O)
		if F((D!=0)&(G!=0)&(D!=G)):return
		D=AE(D,G)
	J=C(g);K,L=H(I(g),0);J[K:K+A(D),L:L+A(D)]=D;return J
def D6(g):
	if U(g.flat)!={0,1}:return
	A=I(g);G=H(A[:,0])+J(A[:,0]);F=[]
	for K in M(J(A[:,1]),B(g)[1]+H(A[:,1])):L=(G,K)-A;D=C(g);D[T(L.T)]=2;D[g!=0]=1;F.append((V(D==2),D))
	return E(F,key=lambda x:x[0])[1]
def D7(g):
	if not F(g)or A(U(g.flat)-{0})!=1 or V(g)>80:return
	D=C(g);H=[(8,((0,0),(0,1),(1,0),(1,1))),(2,((0,0),(0,1),(0,2))),(2,((0,0),(1,0),(2,0)))]
	def G(left):
		A=left
		if not A:return S
		C,F=E(A)
		for(I,J)in H:
			B={(C+A,F+B)for(A,B)in J}
			if B<=A and G(A-B):D[T(R(*B))]=I;return S
		return W
	if G(U(R(*X(g)))):return D
def D8(g):
	E=U(g.flat)-{0}
	if A(E)<2:return
	N=D(E,key=lambda col:V(g==col));K=I(g==N);O,Q=H(K,0),J(K,0);a=Q-O+2;R=C(g)
	for S in E-{N}:
		W=I(g==S);b=(W>Q).astype(Z)-(W<O)
		for X in P(b,axis=0):
			if not F(X):return
			for c in M(1,D(B(g))):
				L=K+c*a*X;Y=L[G((L>=0)&(L<B(g)),1)]
				if not A(Y):break
				R[T(Y.T)]=S
	return R
def D9(g):
	H=[B for B in Y(g,W)if A(B)>3]
	if not H or A(H)>5:return
	E=C(g)
	for G in H:E[T(R(*G))]=0
	for G in H:
		D=g[T(R(*G))];J=[A for A in U(D)if k(D==A)==1]
		if A(J)<2:return
		O=f(G)-f(G[D.tolist().index(J[0])]);M=N
		for P in I(E==J[0]):
			for(Q,V,X)in A7((1,-1),(1,-1),(W,S)):
				L=P+(Q,V)*(O[:,::-1]if X else O)
				if F((L<0)|(L>=B(g))):continue
				Z=E[T(L.T)]
				if c(Z,K(y(D,J),D,0)):M=L
		if M is N:return
		E[T(M.T)]=D
	return E
DA=Cw,Cx,Cy,Cz,C_,D0,D1,D2,D3,D4,D5,D6,D7,D8,D9
def DB(g):
	if 1 not in g:return
	F=H(K(g==1)[0]);B=b(g)
	for C in U(g.flat)-{0}:
		D,G=K(g==C);E=D-H(D)+F
		if J(E)>=A(g):return
		B[E,G]=C
	return B
def BL(g,vote):
	I=Q(G(g==g[:,:1],1)&(g[:,0]!=0))
	if B(g)[0]!=B(g)[1]or not A(I):return
	E=I[0]+1
	if E<2 or(A(g)+1)%E or not G(g[:,I]==g[I[0],0]):return
	L=C(g);K=[L[B:B+E-1,C:C+E-1]for B in M(0,A(g),E)for C in M(0,A(g),E)]
	if vote:
		N=D(AG(V,K))
		for H in K:H[:]=J(H)if V(H)==N else 0
	else:
		O=F(K,0)
		for H in K:H[(H==0)&O]=g[I[0],0]
	return L
def DC(g):
	E=I(g)
	if A(E)!=4 or not G(p(E,axis=0)==1)or 2 not in g:return
	J=C(g);K=g[(g!=0)&(g!=2)]
	if not K.size:return
	for L in I(g==2):
		N=2*(L-H(E,0))-1
		for O in M(D(B(g))):F=E+O*N;P=G((F>=0)&(F<B(g)),1);J[T(F[P].T)]=K[0]
	return J
def BM(g,inner):
	P=inner
	if P:F,B=0,8
	else:J=m(h(g));F=i(J);J[F]=0;B=i(J)
	if B==F or B not in g:return
	K=C(g)
	for(G,H)in I((g!=F)&(g!=B)):
		for(R,L,M)in((g,G,H),(g.T,H,G)):
			N=Q(R[L]==B)
			if A(N):
				S=K if R is g else K.T;O=N[A3(o(N-M))]
				if P:S[L,O]=g[G,H]
				else:S[L,E(O,M)+1:D(O,M)]=g[G,H]
	return K
def DD(g):
	D=C(g)
	for E in U(g.flat)-{0}:
		B=I(g==E)
		if A(B)!=2 or p(B[:,0])!=p(B[:,1]):return
		F=B[0]+j(A(g))[:B[1,0]-B[0,0]+1,N]*u(B[1]-B[0]);D[T(F.T)]=E
	return D
def DE(g):
	if U(g.flat)!={0,3}:return
	E=C(g);F=[f(A)for A in Y(g,S)]
	for D in F:
		for L in F:
			I=H(L,0)-H(D,0)
			if G(o(I)==p(D,axis=0)+1):
				M=D+I*(-1,2)
				for(J,K)in M:
					if 0<=J<A(g)and 0<=K<B(g)[1]:E[J,K]=8
	return E
def DF(g):A=C(g);A[AD(g[:,-1]!=0,g[0]!=0)]=2;return A
def DG(g):
	if 5 not in g:return
	D=C(g)
	def H(cells):A=cells;B=E(A);return T(a((A-B[0],C-B[1])for(A,C)in A))
	I={H(A):A for A in Y(K(g==5,0,g),S)}
	for F in Y(g==0,W):
		if AH(C in(0,A(g)-1)or D in(0,B(g)[1]-1)for(C,D)in F):continue
		G=I.get(H(F))
		if G is N:continue
		D[T(R(*F))]=g[G[0]];D[T(R(*G))]=0
	return D
def DH(g):
	B=C(g)
	if V(g)>15:return
	for(A,D)in I(g):B[A,:]=B[:,D]=g[A,D]
	for(A,D)in I(g):
		for(F,E)in I(g):
			if g[A,D]!=g[F,E]:B[A,E]=2
	return B
def DI(g):
	K=m(h(g));H=I((g!=0)&(K[g]==1))
	if A(H)!=1:return
	G=H[0];L=u(k(I(g),0)-G*V(g));J=C(g)
	for N in M(D(B(g))):
		E=G+N*L
		if F(E<0)or F(E>=B(g)):break
		if not g[T(E)]:J[T(E)]=g[T(G)]
	return J
def DJ(g):
	if F(g)or B(g)[0]!=B(g)[1]:return
	G=C(g);D,E=0,-1
	for(H,(I,J))in R([A(g)]+[A for A in M(A(g)-1,0,-2)for B in M(2)],[(0,1),(1,0),(0,-1),(-1,0)]*A(g)):
		for K in M(H):D,E=D+I,E+J;G[D,E]=3
	return G
def DK(g):
	E=C(g);D=B(g)[1]//2
	for A in E:
		if A[0]and A[-1]:A[:D],A[D],A[D+1:]=A[0],5,A[-1]
	return E
def DL(g):
	H=I(g==2);D=I((g!=0)&(g!=2))
	if not A(H)or not A(D):return
	E=A3(p(H,axis=0));K=H[0,E];G=C(D);G[:,E]=2*K+u(D[0,E]-K)-D[:,E]
	if F((G<0)|(G>=B(g))):return
	J=Ai(g,3);J[T(D.T)]=J[T(G.T)]=g[T(D.T)];return J
def BN(g):
	J,P=I(g==3),I(g==2)
	if A(J)!=2 or A(P)!=2:return
	if J[0,1]==J[1,1]:Q=BN(g.T);return Q.T if Q is not N else N
	K,L=J[0];M,R=P[0]
	for O in(1,-1):
		G=L
		while 0<=G+O<B(g)[1]and g[K,G+O]in(0,3):G+=O
		H=C(g);H[K,E(G,L):D(G,L)+1]=3;H[E(M,K):D(M,K)+1,G]=3;H[M,E(R,G):D(R,G)+1]=3
		if not F((H!=g)&(g==8)):H[g==2]=2;return H
def DM(g):
	if A(U(g.flat))<4 or E(B(g))<12:return
	Q=g[0,0];K=d(Y(g!=Q,W))
	if not K:return
	F=E(K,key=A);L=f(F);N=(H(L,0)+J(L,0))//2
	if T(N)not in F:return
	O=C(g);O[T(L.T)]=Q
	for P in K:
		if P is F:continue
		R,S=f(P).T
		for(V,X)in P:
			if g[V,X]!=g[T(N)]:continue
			for(Z,a)in F:
				G,I=(Z,a)-N
				for b in M(1,D(B(g))if o(G)+o(I)==2 and not G*I else 2):
					c,e=V+G+(b-1)*u(G),X+I+(b-1)*u(I)
					if not(H(R)<=c<=J(R)and H(S)<=e<=J(S)):break
					O[c,e]=g[Z,a]
	return O
BO={A.__name__:A for A in(DB,DC,DD,DE,DF,DG,DH,DI,DJ,DK,DL,BN,DM)}
BO.update(_vote=lambda g:BL(g,S),_union=lambda g:BL(g,W),_inside=lambda g:BM(g,S),_outside=lambda g:BM(g,W))
def A6(points):A,B=f(points).T;return L.s_[H(A):J(A)+1,H(B):J(B)+1]
def DN(g):
	C=AF(g,AB)
	if not C:return
	E={}
	for B in C:F=T(a(AG(T,f(B)-H(B,0))));E.setdefault((g[B[0]],F),[]).append(B)
	B=D(E.values(),key=A)[0];return g[A6(B)]
def DO(g):
	G=m(h(g));F=I(G[g]==1)
	if A(F)!=1:return
	B,C=F[0];E=b(g);E[D(B-1,0):B+2,D(C-1,0):C+2]=2;E[B,C]=g[B,C];return E
def DP(g):
	A=q(K(g==8,0,g))
	if A is N:return
	C=b(g)
	for E in Y(g==8,W):
		D=A6(E)
		if B(g[D])!=B(A):return
		C[D]=A
	return C
def DQ(g):
	if 8 not in g:return
	A=C(g);B=A[A6(I(g==8))];B[B!=8]=3;return A
def DR(g):
	for K in a(U(g.flat)-{0}):
		L=A6(I(g==K))
		if not G(g[L]==K):continue
		D=C(g);D[L]=0;E=I(D)
		if not A(E):continue
		for P in M(J(E[:,1]),B(g)[1]+H(E[:,1])):
			F=C(E);F[:,1]=P-F[:,1];N=D[T(E.T)];O=g[T(F.T)]
			if G((O==K)|(O==N)):D[T(F.T)]=N;return D
def DS(g):
	if B(g)[0]!=B(g)[1]or 9 not in g:return
	H=C(g)
	for(F,G)in I(g==9):
		for(D,E)in A7((F,A(g)+1-F),(G,A(g)+1-G)):
			if D<A(g)and E<A(g):
				if g[D,E]!=9:H[F,G]=g[D,E]
				elif g[E,D]!=9:H[F,G]=g[E,D]
	return H
def DT(g):
	if B(g)[1]<4 or not G(g[:,3]==5):return
	F=C(g)
	for(D,E)in I(g==1):
		if D<1 or E<4 or D+1>=A(g)or E+1>=B(g)[1]:return
		F[D-1:D+2,E-1:E+2]=g[:3,:3]
	return F
def DU(g):
	if not{1,2,3,4}<=U(g.flat):return
	G=AF((g!=0).astype(Z),AB)
	if A(G)<2:return
	N=D(G,key=A);O=g[A6(N)];P=C(g)
	for Q in G:
		if Q is N:continue
		H=f(Q);J=g[T(H.T)]
		if 2 not in J:return
		X=H[J.tolist().index(2)]
		for(Y,a)in A7(M(4),(W,S)):
			E=t(O if not a else O.T,Y);R=I(E==2)
			if A(R)!=1:return
			V=X-R[0];K=I(E)+V
			if F((K<0)|(K>=B(g))):continue
			L=H-V
			if F((L<0)|(L>=B(E))):continue
			if c(E[T(L.T)],J):P[T(K.T)]=E[E!=0];break
	return P
def DV(g):
	F=C(g);B=U(R(*K(g==2)))
	if A(B)>60:return
	while B:
		E=[B.pop()]
		for(I,J)in E:G={A for A in B if D(o(I-A[0]),o(J-A[1]))<=2};E.extend(G);B-=G
		H=F[A6(E)];H[H!=2]=4
	return F
def DW(g):
	K=Q(G(g==g[:,:1],1))
	if not A(K)or K[0]<1:return
	E=K[0]+1;J=g[::E,::E];F=D(Y(J,W),key=A,default=N)
	if F is N or A(F)<3:return
	P=H(F,0)+1
	if T(P)not in F:return
	L=J[A6(F)]
	if B(L)!=(3,3):return
	R=C(g)
	for(V,X)in I(J==J[T(P)]):
		for(S,U)in I(L):
			M,O=(V+S-1)*E,(X+U-1)*E
			if M>=0 and O>=0:R[M:M+E-1,O:O+E-1]=L[S,U]
	return R
def DX(g):
	if F(g[1:]):return
	A=C(g);A[::2]=g[0]
	for B in Q(g[0]):A[1::2,D(0,B-1):B+2:2]=g[0,B]
	return A
def DY(g):
	if A(g)!=B(g)[1]:return
	D=C(g);D[-1,1:]=4;AM(D[:-1,1:][:,::-1],2);return D
def DZ(g):
	E=C(g)
	for F in Y(g,S):
		D=E[A6(F)]
		if B(D)[1]==3:D=D.T
		if A(D)!=3:return
		D[1,1::2]=0
	return E
def Da(g):
	G=C(g)
	for N in Y(g,W):
		M=A6(N);F=g[M]
		if E(B(F))<3 or B(F)[0]!=B(F)[1]:return
		J,K=H(N,0);I=A(F);L=I-2;G[D(0,J-L):J+I+L,K:K+I]=F[0,0];G[J:J+I,D(0,K-L):K+I+L]=F[0,0];G[M]=F[1,1];G[M][1:-1,1:-1]=F[0,0]
	return G
def Db(g):
	H=C(g)
	for E in(2,3):
		J=I(g==E)
		if A(J)<2:continue
		for D in AF((g!=0).astype(Z),AB):
			if A(D)<2 or sum(g[A]==E for A in D)!=1:continue
			K=AA(A for A in D if g[A]==E);L=f(D)-K
			if E==2:L[:,1]*=-1
			for M in J:
				if T(M)!=K:
					G=M+L
					if F((G<0)|(G>=B(g))):return
					H[T(G.T)]=g[T(R(*D))]
	return H
def Dc(g):
	if E(B(g))>8:return
	J=0;F=C(g)
	for D in M(A(g)):
		K=g[D]==0
		for G in M(D+1,A(g)):
			K&=g[G]==0;N=Q(Al(AC[W,K,W]))
			for(H,I)in N.reshape(-1,2):
				L=(G-D+1)*(I-H)
				if I-H>=2 and L>J:J=L;F=C(g);F[D:G+1,H:I]=6
	return F
Dd=DO,DP,DQ,DR,DS,DT,DU,DV,DW,DX,DY,DZ,Da,Db,Dc
def n(mask):
	for A in Y(mask,W):B,C=A4(A).T;yield(H(B),H(C),J(B)+1,J(C)+1,A)
def BP(g,color):g[[0,-1],:]=g[:,[0,-1]]=color
def De(g):A=C(g);BP(A,8);return A
def Df(g):
	A=C(g)
	for(B,D,E,F,G)in n(g==1):A[(B+E)//2,:]=A[:,(D+F)//2]=6
	A[g==1]=1;return A
def Dg(g):
	D=C(g)
	for(E,G,I,H,J)in n(g==1):
		B=D[E:I,G:H];F=P(B[B>1])
		if not E or A(F)!=1:return
		B[B==0]=F[0];D[E-1,G:H]=F[0]
	return D
def Dh(g):
	H=C(g)
	for(D,F,E,G,I)in n(g==0):
		if D and F and E<A(g)and G<B(g)[1]:
			if E-D==G-F and A(I)==(E-D)**2:H[D:E,F:G]=2
	return H
def Di(g):
	if E(B(g))<3:return
	H=s(g,(3,3));G=C(g)
	for(A,D)in I(~F(H,(2,3))):
		if not F(G[A:A+3,D:D+3]):G[A:A+3,D:D+3]=1
	return G
def Dj(g):
	B,D=X(g)
	if not B.size:return
	E=C(g);A=E[H(B):J(B)+1,H(D):J(D)+1];F=V(A,1)>3;G=V(A,0)>3;A[(F[:,N]|G[N,:])&(A==0)]=2;return E
def Dk(g):
	D=C(g)
	for(E,F,G,H,J)in n(g==6):
		if not E or not F or G==A(g)or H==B(g)[1]:return
		BP(D[E-1:G+1,F-1:H+1],3);I=D[E:G,F:H];I[I!=6]=4
	return D
def Dl(g):
	A=C(g)
	for F in AF(g,AB):B,D=A4(F).T;E=A[H(B):J(B)+1,H(D):J(D)+1];E[E==0]=7
	return A
def Dm(g):
	B=a(n(g!=0),key=lambda b:A(b[-1]));D=C(g)
	if A(B)!=2:return
	for(E,(F,G,H,I,J))in v(B,1):D[F+1:H-1,G+1:I-1]=E
	return D
def Dn(g):
	C=I(g)
	if A(C)!=3:return
	D=C[1];E=o(D[0]-C[0,0])
	if not E or not c(2*D,C[0]+C[2]):return
	F,G=x(B(g));H=AE(o(F-D[0]),o(G-D[1]))%E==0;return K(H,g[T(D)],0)
def Do(g):
	E=C(g)
	for A in Q(G(g,1)):
		for B in Q(G(g,0)):E[D(A-1,0):A+2,D(B-1,0):B+2]=4;E[A,B]=g[A,B]
	return E
def Dp(g):
	B=b(g);D,G=P(g[g!=0],return_counts=S)
	if not A(D):return
	E=D[A3(G)]
	for(C,H)in((g,B),(g.T,B.T)):
		for F in Q((C[:,0]==E)&(C[:,-1]==E)):H[F]=C[F,0]
	return B
def Dq(g):
	A=b(g);B=P(g).size
	if B==1:A[0]=5
	elif B in(2,3):AM(A if B==2 else A[:,::-1],5)
	return A
def Dr(g):
	A=C(g)
	for(B,D,E,F,H)in n(g!=5):
		G=J(g[B:E,D:F])
		if G>4:return
		A[B:E,D:F]=G+5
	return A
def Ds(g):
	G=I(g==4)
	if A(G)!=1:return
	H,J=G[0];F=d(n(g!=5));L=K(g==5,5,0)
	for(B,C,D,E,R)in F:
		if B<=H<D and C<=J<E:
			M=E-C
			if A(F)!=(D-B)*M:return
			N,O,P,Q,R=F[(H-B)*M+J-C]
			if(P-N,Q-O)==(D-B,E-C):L[N:P,O:Q]=g[B:D,C:E];return L
def Ap(g,color):
	for B in(0,1):
		C=g.swapaxes(0,B);A=Q(G(C==color,1))
		if A.size:return C,B,A[0],A[-1]+1
def Dt(g):
	C=Ap(g,5)
	if not C:return
	B,G,D,E=C;H=V(B[:D],0);I=V(B[E:],0);F=j(A(B))[:,N];return K((D-H<=F)&(F<E+I),5,0).swapaxes(0,G)
def Du(g):
	F=Ap(g,2)
	if not F:return
	C,I,D,L=F;B,M=K(C==3)
	if not B.size:return
	E=K(C==2,2,0);N=D-1-J(B)if J(B)<D else L-H(B);B=B+N;G=H(B)-1 if J(B)<D else J(B)+1
	if not 0<=G<A(C)or H(B)<0 or J(B)>=A(C):return
	E[B,M]=3;E[G]=8;return E.swapaxes(0,I)
def Dv(g):
	C=b(g)
	for(A,D,B,E,F)in n(g!=0):
		if A<B-A:return
		C[2*A-B:A,D:E]=g[A:B,D:E]
	return C
def Dw(g):
	E=K(g==2,0,g);C,D=X(g==2)
	if not C.size:return
	G=p(K(g==3)[1])if F(g==3)else 0
	if G:D+=2
	else:C+=2
	if J(C)>=A(g)or J(D)>=B(g)[1]:return
	E[C,D]=2;return E
def Dx(g):
	D=d(n(g==2))
	if A(D)!=2:return
	G=Z(D[0][0]==D[1][0]);C=g.swapaxes(0,G);E=X(C==2)[0];B,L=X(C==5);B=2*K(B<H(E),H(E),J(E))-B
	if F((B<0)|(B>=A(C))):return
	I=K(C==5,0,C);I[B,L]=5;return I.swapaxes(0,G)
def Dy(g):
	I=K(g==5,0,g);L=X(g==2)[0];E=d(n(g==5))
	if not L.size or not E:return
	F=I[:J(L)+1]
	for(O,P,G,G,Q)in n(F==0):
		for M in E:
			S,G,G,G,T=M;C,D=A4(T).T;C=C-S+O;D=D-H(D[C<A(F)])+P
			if J(C)>=A(g)or H(D)<0 or J(D)>=B(g)[1]:continue
			if U(R(C[C<A(F)],D[C<A(F)]))==U(Q):I[C,D]=1;E.remove(M);break
		else:return
	return I if not E else N
def Dz(g):
	F=C(g);G=d(n(g==2))
	if A(G)!=2:return
	K=G[1][0]-G[0][0]
	for(B,H)in I(g==8):
		J=Q(g[B]==2)
		if A(J)!=1:return
		F[B,E(J[0],H)+1:D(J[0],H)]=8;F[B,H]=4
		if B+K>=A(g):return
		L=F[B+K];L[L==0]=8
	return F
def D_(g):
	Q=C(g)
	for R in P(g[g!=0]):
		I=g==R;D,G=X(I);K=I[H(D):J(D)+1,H(G):J(G)+1]
		if E(B(K))<2 or not c(K,K[::-1,::-1]):continue
		L,M=X((g!=0)&~I)
		for(N,O)in A7((L,H(D)+J(D)-L),(M,H(G)+J(G)-M)):
			if F((N<0)|(O<0)|(N>=A(g))|(O>=B(g)[1])):break
			Q[N,O]=g[L,M]
		else:return Q
def E0(g):
	K=Ap(g,2)
	if not K:return
	D,M,N,N=K;F,G=X(D==8)
	if A(F)<2 or p(G)!=p(F):return
	if G[0]in(0,B(D)[1]-1):F,G=F[::-1],G[::-1]
	E,H=F[0],G[0];I,J=u(E-F[1]),u(H-G[1])
	if not I or not J:return
	L=C(D)
	while 0<=H+J<B(D)[1]and 0<=E+I<A(D):
		if D[E+I,H+J]==2:I=-I
		E,H=E+I,H+J
		if not 0<=E<A(D):break
		L[E,H]=3
	return L.swapaxes(0,M)
def E1(g):
	I=C(g)
	for(K,F)in((1,-1),(2,1)):
		G,L=X(g==K)
		if not G.size:return
		D,E=(H(G),H(L))if F<0 else(J(G),J(L))
		while 0<=D<A(g)and 0<=E<B(g)[1]:I[D,E]=K;D,E=D+F,E+F
	return I
def E2(g):
	H=C(g)
	for(F,G,J,K,L)in n(g!=0):
		if J-F!=2 or K-G!=2 or A(L)!=3:return
		D,E=I(g[F:J,G:K]==0)[0];M,N=2*D-1,2*E-1;D,E=F+D+M,G+E+N
		while 0<=D<A(g)and 0<=E<B(g)[1]:H[D,E]=g[L[0]];D,E=D+M,E+N
	return H
def E3(g):
	E=C(g)
	for(L,F,N,G,H)in n(g!=0):
		if A(H)<4 or G-F<=2:continue
		K=g[H[0]]
		for B in M(F,G):
			I=Q(g[:,B]==K)
			if not A(I):continue
			D=I[-1]+1;J=Q(g[D:,B])
			if A(J):E[D:,B]=g[D+J[0],B]
		return E
def E4(g):
	if V(g==2)<3 or not F(g==5):return
	J=N
	for P in(2,3):
		Q=C(g);K=g==2;M=j(-P,P+1);S=b(M);Z,c=AC[M,S],AC[S,M];T=[]
		for(d,f)in I(g!=0):
			D,E=d+Z,f+c;X=(0<=D)&(D<A(g))&(0<=E)&(E<B(g)[1]);D,E=D[X],E[X]
			if G(g[D,E]):
				L=U(R(D.tolist(),E.tolist()));H={A for A in L if K[A]}
				if A(H)>=3:T.append((A(H),L,H))
		for(h,L,H)in a(T,key=lambda item:-item[0]):
			if not e(K[A]for A in H):continue
			for O in L:
				if g[O]==5:Q[O]=8
				K[O]=W
		Y=k(K)
		if J is N or Y<J[0]:J=Y,Q
	return J[1]
def E5(g):
	S=i(m(h(g)));Y=d(n(g!=S));T=[B for B in Y if A({g[A]for A in B[-1]})>=2]
	if not T:return
	E,F=A4([B for A in T for B in A[-1]]).T;Z=g[H(E):J(E)+1,H(F):J(F)+1];O=[A for A in Y if A not in T]
	if not O or A(O)>20:return
	c={g[A[-1][0]]for A in O};L=U(Z.flat)-c-{S}
	if A(L)!=1:return
	L=L.pop();a=C(g)
	for(V,W,f,j,k)in O:
		D=f-V
		if j-W!=D or A(k)!=D**2:return
		l=g[V,W]
		for o in M(4):
			N=t(Z,o)
			for(p,q)in I(N==l):
				r,s=X((N!=S)&(N!=L));P,Q=V-p*D,W-q*D
				if not e(0<=P+C*D<A(g)and 0<=Q+E*D<B(g)[1]and G(g[P+C*D:P+(C+1)*D,Q+E*D:Q+(E+1)*D]==N[C,E])for(C,E)in R(r,s)):continue
				u=N.repeat(D,0).repeat(D,1);E,F=K(u==L);E,F=E+P,F+Q;b=(E>=0)&(F>=0)&(E<A(g))&(F<B(g)[1]);a[E[b],F[b]]=L;break
			else:continue
			break
		else:return
	return a
def E6(g):
	R=d(n(g!=0))
	if not 2<=A(R)<=12:return
	a=[B for B in R if A(B[-1])<(B[2]-B[0])*(B[3]-B[1])]
	if A(a)!=1:return
	m,o,p,q,r=a[0];U=g[m:p,o:q];V,W=P(U[U!=0],return_counts=S)
	if A(V)!=2 or H(W)!=1:return
	K,b=V[A3(W)],V[i(W)];c=C(g)
	for(e,h,s,v,w)in R:
		if w==r:continue
		J=g[e:s,h:v];O=E(B(J))
		if D(B(J))!=O*2 or not F(J==K):return
		j=J[J!=K]
		if not A(j):return
		x=u(I(J!=K).mean(0)-I(J==K).mean(0))
		for y in M(4):
			Q=t(U,y);k=I(Q==K)[0];Y=k+x.astype(Z)
			if not G((Y>=0)&(Y<B(Q)))or Q[T(Y)]!=b:continue
			L,N=X(Q.repeat(O,0).repeat(O,1)==b);l=f([e,h])+H(I(J==K),0)-k*O;L,N=L+l[0],N+l[1]
			if F((L<0)|(N<0)|(L>=A(g))|(N>=B(g)[1])):continue
			c[L,N]=j[0];break
		else:return
	return c
E7=De,Df,Dg,Dh,Di,Dj,Dk,Dl,Dm,Dn,Do,Dp,Dq,Dr,Ds,Dt,Du,Dv,Dw,Dx,Dy,Dz,D_,E0,E1,E2,E3,E4,E5,E6
def z(mask):A,B=X(mask);return H(A),H(B),J(A),J(B)
def BQ(g,a,b,c,d,color):A=color;g[[a,c],b:d+1]=A;g[a:c+1,[b,d]]=A
def E8(g):
	K=C(g)
	if E(B(g))<3:return
	H=s(g,(3,3));L=V(H,(2,3))
	for(O,Q)in I((L>=3)&(g[1:-1,1:-1]!=0)):
		D=C(H[O,Q]);J=D[1,1];D[1,1]=0
		if F(D==J):continue
		if A(P(D[D!=0]))!=1:continue
		R=G(H==D,(2,3));S=(L==1)&(g[1:-1,1:-1]==J);D[1,1]=J
		for(M,N)in I(R|S):K[M:M+3,N:N+3]=D
	return K
def E9(g):
	if B(g)[0]!=B(g)[1]or not F(g.diagonal()):return
	A=K(g,g,g.T);AM(A,i(m(g.diagonal()[g.diagonal()!=0])));A[A==0]=i(m(g[g!=0]));return A
def EA(g,ink):
	B=a(Y(g==0,W),key=lambda p:E(A for(B,A)in p));A=C(g)
	for D in B[::3]:A[T(R(*D))]=ink
	return A
def EB(g):
	E,F=B(g)
	if E%2 or F%3:return
	J,K=Af(g,2);D=F//3;G=Q(K[0])
	if A(G)!=1:return
	H=0 if G[0]==D else 2*D;I=C(g);I[:E//2,H:H+D]=J[:,D:2*D][:,::-1];return I
def EC(g,ink):
	C=b(g);D=V(g);C[0,:D]=ink
	if D>B(g)[1]and A(g)>1:C[1,B(g)[1]//2]=ink
	return C
def ED(g):
	if E(B(g))<2:return
	K=I(G(s(g,(2,2)),(2,3)))
	if A(K)!=1:return
	M,N=K[0];L=C(g)
	for H in(-1,1):
		for J in(-1,1):
			D,F=M+(H>0)+H,N+(J>0)+J
			if 0<=D<A(g)and 0<=F<B(g)[1]and g[D,F]:
				O=g[D,F]
				while 0<=D<A(g)and 0<=F<B(g)[1]:L[D,F]=O;D,F=D+H,F+J
	return L
def EE(g,ink):
	H=ink
	if not F(g==H):return
	Y,Z,a,b=z(g==H);P=g[Y:a+1,Z:b+1]
	if not G(P)or G(P==H):return
	U=C(g)
	for d in M(4):
		J=t(P,d);e,f=B(J);W,X=I(J!=H)[0]
		for(L,N)in I(g==J[W,X])-(W,X):
			Q,R=D(0,L),D(0,N);S,T=E(A(g),L+e),E(B(g)[1],N+f);O=J[Q-L:S-L,R-N:T-N]
			if V(O!=H)!=V(J!=H):continue
			if c(g[Q:S,R:T],K(O==H,0,O)):U[Q:S,R:T]=O
	return U
def EF(g,noise):
	B=noise;C=P(g[(g!=B)&(g!=0)])
	if A(C)!=1:return
	D=A8(g!=0,1);E=G(s(D,(2,2)),(2,3));H=F(s(E,(2,2)),(2,3));return K(g==B,K(H,C[0],0),g)
def BR(g,even,odd=N):
	H=C(g)
	for K in Y(g,S):
		I,J=R(*K);F=H[E(I):D(I)+1,E(J):D(J)+1]
		if E(B(F))<3 or not(G(F[[0,-1]])and G(F[:,[0,-1]])):continue
		if odd is N:H[I,J]=even
		else:F[1:-1,1:-1]=odd if A(F)%2 else even
	return H
def EG(g):
	E=g[G(g,1)]
	if A(E)!=1:return
	H=C(g);D=E[0]
	for B in H:
		if F(B):
			for I in P(D):
				J=B[(D==I)&(B!=0)]
				if not J.size:return
				B[D==I]=J[0]
	return H
def EH(g,ink,mode):
	E=ink
	if V(g)!=1:return
	D,B=I(g)[0];C=b(g)
	if mode=='trail'and D+1<A(g):C[:D+1,B%2::2]=E;C[D+1,B]=g[D,B]
	elif mode=='snake':C[:,B::2]=g[D,B];C[0,B+1::4]=E;C[-1,B+3::4]=E
	else:return
	return C
def EI(g):
	for B in(g,g.T):
		E=[P(A[A!=0])for A in B]
		if e(A(B)==1 for B in E):
			G=A9(E);D=C(B)
			for I in P(G):H=G==I;D[AD(H,F(B[H]==0,0))]=0
			return D if B is g else D.T
def EJ(g,marker):
	G=marker;H=I(g==G)
	if A(H)!=1:return
	D=q(K(g==G,0,g))
	if D is N:return
	E,F=H[0]-f(B(D))//2;J,L=B(D)
	if E>=0 and F>=0 and E+J<=A(g)and F+L<=B(g)[1]:M=C(g);M[E:E+J,F:F+L]=D;return M
def EK(g):
	J=C(g)
	for H in P(g[g!=0]):
		Q,R,S,T=z(g==H);D=g[Q:S+1,R:T+1]
		if E(B(D))<3 or F(D[1:-1,1:-1]):continue
		if not(G(D[[0,-1]]==H)and G(D[:,[0,-1]]==H)):continue
		for K in(B(D),B(D.T)):
			L,M=K
			if L>A(g)or M>B(g)[1]:continue
			U=s(g,K)
			for(N,O)in I(~F(U[:,:,1:-1,1:-1],(2,3))):BQ(J,N,O,N+L-1,O+M-1,H)
	return J
def EL(g,toward):
	H=toward;J=Q(G(g,1))
	if A(J)!=1:return
	K=J[0];F=C(g)
	for B in(F[:K],F[K+1:][::-1]):
		for(D,E)in I(B):
			if B[D,E]==H:B[D:,E]=H
			else:B[:D+1,E]=B[D,E]
	return F
def EM(g):
	A,G=B(g)
	if G!=3*A+2:return
	D=C(g)
	for E in(1,2):F=E*(A+1);D[:,F:F+A]=t(g[:,:A],-E)
	return D
def EN(g):
	B=Q(F(g,1))
	if B.size:return g[B[(j(A(g))-B[0])%A(B)]]
def EO(g):
	C,E=B(g);D=Z(AN(C))
	if C!=E or D**2!=C:return
	A=q(g)
	if A is not N and B(A)==(D,D):return AI(A!=0,A)
def EP(g,ink):
	H=A5(~F(g,1))
	if A(H)<2:return
	D=g[H[0]]!=0;I=C(g)
	def J(a):C=Q(F(a!=a[:,:1],0));return C[0]if A(C)else B(a)[1]
	N=J(D)
	for G in H[1:]:
		K=g[G];O=Q(F(K,0))[-1]+1
		if G.start+A(D)>A(g):return
		P=N-J(K);R=I[G.start:G.start+A(D)]
		for L in M(O,B(g)[1]):R[:,L]=D[:,E(L+P,B(g)[1]-1)]*ink
	return I
def EQ(g,marker):
	B=marker
	if not F(g==B):return
	D,G,H,I=z(g==B);J=P(g[(g!=B)&(g!=0)])
	if A(J)==1 and E(H-D,I-G)>2:K=C(g);BQ(K,D+1,G+1,H-1,I-1,J[0]);return K
def BS(g,move):
	if not F(g):return
	M,N,O,P=z(g);J=C(g)
	if move and E(O-M,P-N)<3:return
	for(K,L)in((1,1),(-1,1),(1,-1),(-1,-1)):
		A=J[::K,::L];B,G,H,I=z(g[::K,::L])
		if move:
			if not B or not G:return
			A[B-1,G-1]=A[H-1,I-1];A[H-1,I-1]=0
		else:A[D(B-2,0):B,D(G-2,0):G]=A[H,I]
	return J
def ER(g):
	B,D=A5(G(g,1)),A5(G(g,0))
	if E(A(B),A(D))<3:return
	F=C(g)
	for(H,(I,J))in v(((0,0),(A(B)//2,A(D)//2),(-1,-1)),1):F[B[I],D[J]]=H
	return F
def BT(g,ink=N):
	if F(V(g,1)>1):return
	B=C(g)
	for(A,D)in I(g):
		B[A,D:]=g[A,D]
		if ink is N:B[A:,-1]=g[A,D]
		else:B[A,D+1::2]=ink
	return B
def ES(g):
	E=P(g[g!=0])
	if A(E)!=2:return
	for(C,L)in(E,E[::-1]):
		if not G(q(g==C)):continue
		B=K(g==C,C,0)
		for(M,O)in((g,B),(g[::-1],B[::-1]),(g.T,B.T),(g.T[::-1],B.T[::-1])):
			I=J(X(M==C)[0])+1;D=M==L
			if H(X(D)[0])!=I:continue
			N=Q(k(D,1)==k(F(D,0)))
			if N.size:O[I:I+A(N),F(D,0)]=L;return B
def ET(g):
	if B(g)[0]!=B(g)[1]:return
	D=C(g)
	for H in(g,g.T,g[::-1],g.T[::-1]):
		for I in(H,H[:,::-1]):D=K(I,I,D)
	for(J,G)in v(D):
		F=Q(G)
		if A(F)>=4 and F[0]==E(J,A(g)-1-J):G[F[1]:F[-1]:2]=G[F[1]]
	return K(D,D,D.T)
def EU(g,ink):
	A=ink;B=C(g)
	for D in Y((g==A)|(g==0),W):
		if AH(g[B]==A for B in D):B[T(R(*D))]=A
	return B
def EV(d):
	yield E9;yield EB;yield ED;yield EG;yield EI;yield EK;yield EM;yield EN;yield EO;yield O(BS,move=W);yield O(BS,move=S);yield ER;yield BT;yield ES;yield ET;E=U.intersection(*(U(A.flat)for(A,B)in d))-{0};B=U.union(*(U(A[B!=A])for(B,A)in d));I=U.intersection(*(U(A[A!=B])for(A,B)in d))-{0}
	for D in a(E):yield O(EL,toward=D);yield O(EQ,marker=D)
	for D in a(I):yield O(EJ,marker=D)
	if A(B-{0})==1:C=AA(AJ(B-{0}));yield O(EC,ink=C)
	for C in a(B-{0}-E):yield O(BT,ink=C)
	if A(B)==1:
		C=AA(AJ(B))
		for J in(EA,EE,EP,EU):yield O(J,ink=C)
		yield O(BR,even=C)
	if A(B-{0})==2:
		G,H=a(B-{0})
		for(K,L)in((G,H),(H,G)):yield O(BR,even=K,odd=L)
	if e(V(A)==1 for(A,B)in d):
		for C in a(B-{0}):
			for M in('snake','trail'):yield O(EH,ink=C,mode=M)
	if e(A(P(B))==3 for(B,C)in d):yield EW
	if e(not F(A[A!=B])and U(B.flat)<=U(A.flat)for(A,B)in d):yield E8
def EW(g):
	B=m(h(g))
	if A(B)>1:C=Q(B[1:])+1;return EF(g,C[A3(B[C])])
def EX(g):
	for A in P(g[g!=0]):
		H=r(g==A);I=g[H];D,F=B(I)
		if E(D,F)<3 or k(g==A)!=4 or not G(I[::D-1,::F-1]==A):continue
		J=(g!=0)&(g!=A);C=r(J)
		if C and B(g[C])==(D-2,F-2):L=K(g==A,g,0);L[H][1:-1,1:-1]=K(J[C],g[C],0);return L
def EY(g,color,start):
	J=color;B=I(g)
	if A(B)!=2:return
	if g[T(B[0])]!=start:B=B[::-1]
	(G,K),(L,H)=B;F=C(g);F[G,E(K,H):D(K,H)+1]=J;F[E(L,G):D(L,G)+1,H]=J;F[g!=0]=g[g!=0];return F
def EZ(g):
	D=B(g)[1]-1
	if not D or V(g)!=1 or not g[-1,0]:return
	E=C(g);F=j(A(g));G=D-AR(F%(2*D)-D);E[-F-1,G]=g[-1,0];return E
def Ea(g):
	B=d(Y(g,S))
	if not B:return
	J=D(B,key=A);K,M=R(*J);F=C(g)
	for G in B:
		if G is J:continue
		if A(G)!=1:return
		H,I=G[0];N=L.clip(H,E(K)-1,D(K)+1);O=L.clip(I,E(M)-1,D(M)+1);F[H,I]=0;F[N,O]=g[H,I]
	return F
def Eb(g,color):
	D=C(g)
	for(A,B)in R(*X(g)):
		if A and B and D[A-1,B-1]==g[A,B]:D[A,B]=color
	return D
def Ec(g,largest,smallest):
	A=V(g,0)
	if F(A):B=b(g);B[:,A==D(A)]=largest;B[:,A==E(A[A>0])]=smallest;return K(g,B,0)
def Ed(g,upper,lower):
	C,E=X(g)
	if A(C)and H(C)==J(C):D,F=x(B(g));G=K(D<C[0],upper,lower);return K((D!=C[0])&(D+F<=C[0]+J(E)),G,g)
def Ee(g,color):A=C(g);B=(g[:,:-2]==g[:,2:])&(g[:,:-2]!=0)&(g[:,1:-1]==0);A[:,1:-1][B]=color;return A
def Ef(g,wedge):
	I=P(g[(g!=0)&(g!=wedge)])
	if A(I)!=1:return
	D=I[0];E,M=X(g==D)
	if not A(E)or A(U(M-E))!=1:return
	N=L.subtract.outer(j(B(g)[1]),j(A(g))).T;F=M[0]-E[0];C=N[(g!=0)&(g!=D)]
	if C.size:
		G=[F]
		if H(C)<F:G.append(H(C)-2)
		if J(C)>F:G.append(J(C)+2)
		return K(y(N,G),D,0)
def Eg(g,color):
	G=C(g)
	for D in M(A(g)-1):
		for E in M(B(g)[1]-1):
			if not F(G[D:D+2,E:E+2]):
				H,I=2,2
				while D+H<A(g)and not F(G[D+H,E:E+I]):H+=1
				while E+I<B(g)[1]and not F(G[D:D+H,E+I]):I+=1
				G[D:D+H,E:E+I]=color
	return G
def Eh(g):
	B=A2(g[g!=0])
	if A(B)==2:
		D,C=B.most_common()
		if C[1]==1:return K(g==D[0],C[0],0)
def Ei(g,color):
	K=color
	if not F(g):return
	for N in M(4):
		E=t(g,N);D,H=r(E);I=E[D,H];L=Q(I[0]==0)
		if not A(L)or not G(I[-1])or not G(I[:,(0,-1)]):continue
		J=C(E);J[D,H][I==0]=K;O,P=H.start+L[0],H.start+L[-1];J[:D.start,O:P+1]=K
		for R in M(D.start):
			S=D.start-R
			for T in(O-S,P+S):
				if 0<=T<B(E)[1]:J[R,T]=K
		return t(J,-N)
def Ej(g):
	G=[A for(A,B)in A2(g[g!=0]).items()if B==1];D=b(g);H=I(y(g,G))
	for(B,C)in H:D[B,C]=g[B,C]
	for(E,F)in I((g!=0)&~y(g,G)):
		J=[(A,B)for(A,B)in H if A==E or B==F]
		if A(J)!=1:return
		B,C=J[0];D[B+u(E-B),C+u(F-C)]=g[E,F]
	return D
def Ek(g,color):
	B=C(g)
	if V(g)>50:return
	for(A,D)in Ax(Q(F(g,1)),2):
		for(E,G)in Ax(Q((g[A]!=0)&(g[A]==g[D])),2):B[A+1:D,E+1:G]=color
	return B
def El(g,unique,repeated):
	D=AF(g,AB);A=[]
	for B in D:E,F=A4(B).T;A.append(T(a(R(E-H(E),F-H(F)))))
	I=A2(A);G=C(g)
	for(B,J)in R(D,A):G[T(R(*B))]=unique if I[J]==1 else repeated
	return G
def Em(g,color):
	B=C(g)
	for E in Y(g,S):
		if A(E)==2:
			for(F,G)in E:B[D(F-1,0):F+2,D(G-1,0):G+2]=color
	return K(g,g,B)
def En(g,color):
	I=w(g);G=C(g)
	for J in Y(K(g!=I,g+1,0),S):
		D,E=A4(J).T;F=L.ones((p(D)+1,p(E)+1),dtype=A0);F[D-H(D),E-H(E)]=W
		for M in Y(F,S):
			if e(0<C<A(F)-1 and 0<D<B(F)[1]-1 for(C,D)in M):G[D,E]=color;break
	return G
def Eo(g):
	K=C(g)
	for V in Y(g,W):
		J,H=R(*V);F=g[E(J):D(J)+1,E(H):D(H)+1]
		if not G(F)or E(B(F))<2:return
		Q=w(F);S=I(F!=Q)
		if A(S)!=1:return
		L,M=S[0];O=K if A(F)>B(F)[1]else K.T
		if O is not K:F,L,M,J,H=F.T,M,L,H,J
		T=B(F)[1]-1;U=AK(N,E(H))if M==0 else AK(D(H)+1,N);P=E(J)+L;O[D(0,P-T):P+T+1,U]=Q;O[P,U]=F[L,M]
	return K
def Ep(g):
	G=d(Y(g,W))
	if A(G)==2:
		L,M=a(G,key=A,reverse=S)
		if A(M)!=1:return
		H,I=R(*L);C=g[E(H):D(H)+1,E(I):D(I)+1]
		if E(B(C))<3:return
		F=b(g);J,K=r(g);F[J,K]=C[0,0];F[J,K][1:-1,1:-1]=C[1,1];return F
def Eq(g):
	for H in(g,g.T):
		F,L=X(H)
		if A(F)==2 and L[0]==L[1]and 2<=L[0]<B(H)[1]-2:
			I=C(H);G=L[0];J=sum(F)//2
			if F[0]>J-1 or F[1]<J+2:return
			for(M,K)in((F[0],J-1),(F[1],J+2)):N=H[M,G];I[E(M,K):D(M,K)+1,G]=N;I[K,G-2:G+3]=N;I[K+u(J-K),[G-2,G+2]]=N
			return I if H is g else I.T
def Er(g,color):
	P=color;T=[]
	for J in M(4):
		N=t(g,J);U,L=B(N);V=K(F(N,1),i(N!=0,1),L);W=Al(AC[0,V>=L//2,0])
		for(D,I)in R(Q(W==1),Q(W==-1)):
			if I-D>=3:A=H(V[D:I]);T.append(((I-D)*A,J,D,I,A))
	X=C(g)
	for(d,J,D,I,A)in a(T,reverse=S):
		O=t(X,J);U,L=B(O);Y,b=D+Z(D>0),I-Z(I<U)
		if A<L:c=Q(G(O[Y:b]==P,0));A=E(A-1,c[0])if c.size else A-1
		O[Y:b,:A]=P
	return X
def Es(g):
	J=C(g)
	if E(B(g))<2:return
	W={B:A for A in AF(g,AB)for B in A}
	for(D,F)in L.ndindex(A(g)-1,B(g)[1]-1):
		G=g[D:D+2,F:F+2];H=G[G!=0]
		if A(H)<3 or A(U(H))!=A(H):continue
		K=I(G!=0)
		for(M,N)in K:
			O=W[D+M,F+N]
			if A(O)==1:continue
			for(P,Q)in O:
				for(R,S)in K:
					T=P if R==M else 2*D+1-P;V=Q if S==N else 2*F+1-Q
					if 0<=T<A(g)and 0<=V<B(g)[1]:J[T,V]=G[R,S]
	return J
def Et(g):
	F=A2(g[g!=0])
	if A(F)!=3:return
	L,B,G=(A for(A,B)in F.most_common());H=C(g)
	for I in Y(g!=L,S):
		for(D,E)in I:
			if g[D,E]:
				M=[B,G]if g[D,E]==B else[G,B]
				for(J,K)in I:H[J,K]=M[(J+K-D-E)%2]
				break
	return H
def Eu(g,marker):
	E=marker;A=C(g)
	for D in(g[::-1],g[:,::-1],g[::-1,::-1],g.T,g.T[::-1],g.T[:,::-1],g.T[::-1,::-1]):
		if B(D)==B(g):F=(A==E)&(D!=E);A[F]=D[F]
	return A
def Ev(g):
	D=C(g)
	if not G(g[-1])or A(g)<2:return
	E=g[-1,B(g)[1]//2];F=Q(g[-1]==E)
	for I in M(2,A(g)):
		K=I-1
		for L in(H(F)-K,J(F)+K):
			if 0<=L<B(g)[1]:D[-I-1,L]=E
	return D
def Ew(g):
	D=Q(G(g,1));E=Q(G(g,0))
	if 0<A(D)<A(g)and 0<A(E)<B(g)[1]:F=C(g);I=g[D[0],Q(~G(g,0))[0]];H=g[Q(~G(g,1))[0],E[0]];F[AD(D,E)]=I if g[D[0],E[0]]==H else H;return F
def Ex(g):
	B=C(g)
	if A(g)>2:B[2:]=L.resize(g[0],A(g)-2)[:,N]
	return B
def Ey(g):
	if A(g)==B(g)[1]:C,D=x(B(g));E=Ak.reduce([C,D,A(g)-1-C,A(g)-1-D]);F=g.diagonal()[:J(E)+1];G=A(U(F));return F[(E-1)%G]
def Ez(g,color):
	E=C(g);B=Q(V(g,1)>=2);D=Q(V(g,0)>=2)
	if A(B)==A(D)==1:E[B]=w(g[B][g[B]!=0]);E[:,D]=w(g[:,D][g[:,D]!=0]);E[B,D]=color;return E
def E_(g):
	D=[A[A!=0]for A in g if F(A)];B=b(g)
	for(E,C)in v(a(D,key=A,reverse=S)):B[-E-1,-A(C):]=C
	return B
def F0(g,mapping):
	if G(V(g,1)==1):return f([AL(A(B),mapping.get(i(B!=0),0))for B in g])
def F1(g,color,period):A=C(g);B=A[:,::period];B[B!=0]=color;return A
def F2(d):
	yield from(EX,EZ,Ea,Eh,Ej,Eo,Ep,Eq,Et,Ev,Ew,Ex,Ey,E_,Es);C,F=d[0];I={i(C!=0):D[0]for(A,B)in d for(C,D)in R(A,B)};yield O(F0,mapping=I)
	for D in P(C[C!=0]):yield O(Ef,wedge=D)
	for D in P(C[C!=F]):yield O(Eu,marker=D)
	E=P(F[(C!=F)&(F!=0)])
	if A(E)==2:
		for(G,H)in(E,E[::-1]):yield O(Ec,largest=G,smallest=H);yield O(Ed,upper=G,lower=H);yield O(El,unique=G,repeated=H)
	for D in L.setdiff1d(E,C):yield O(Ez,color=D)
	if A(E)==1:
		D=E[0]
		for J in(Eb,Ee,Eg,Ei,Ek,Em,En,Er):yield O(J,color=D)
		for K in P(C[C!=0]):yield O(EY,start=K,color=D)
		for N in M(2,B(C)[1]):yield O(F1,period=N,color=D)
def F3(g):
	G=C(g);D=d(n(g!=4));E=[g[A:C,B:D]for(A,B,C,D,E)in D if F(g[A:C,B:D])]
	if A(E)!=1 or A(D)<2:return
	for(H,I,J,K,L)in D:
		if B(E[0])!=(J-H,K-I):return
		G[H:J,I:K]=E[0]
	return G
def F4(g):return K(g==5,g[:,:1],g)
def Aq(pattern,axis):
	C=axis;A=pattern
	for D in M(1,B(A)[C]):
		if c(A,A.take(j(B(A)[C])%D,C)):return D
def F5(g):
	H=g!=g[-1,-1];C,E=X(H)
	if not C.size or J(C)==A(g)-1 or J(E)==B(g)[1]-1:return
	D=g[:J(C)+1,:J(E)+1];F,G=Aq(D,0),Aq(D,1)
	if not F or not G:return
	I,K=x(B(g));return D[I%F,(K+1)%G]
def F6(g):
	A=X(g)[1]
	if not A.size:return
	C=g[:,:J(A)+1];D=Aq(C,1)
	if D:return C[:,j(B(g)[1])%D]
def F7(g):
	B=C(g)
	for(G,O)in((g,B),(g.T,B.T)):
		I=Q(~F(G,0))
		if not A(I):return
		D=I[0]+1
		for K in M(D-1):
			for(E,S)in R(G[:,K::D],O[:,K::D]):
				for L in P(E[E>1]):N=Q(E==L);S[H(N):J(N)+1]=L
	return B
def F8(g):
	D=C(g)
	for E in M(B(g)[1]):F=Q(g[:,E]);D[F[(A(F)+1)//2:],E]=8
	return D
def F9(g):
	F=I(g)
	if A(F)!=1:return
	G=C(g)
	for H in(-1,1):
		D,E=F[0]
		for J in M(g.size):
			if J%4<2:D+=H
			else:E-=H
			if not 0<=D<A(g)or not 0<=E<B(g)[1]:break
			G[D,E]=5
	return G
def FA(g):
	O=m(h(g),minlength=10);H=Ae(-O)[:2];K=~y(g,H);L=I(K)
	if not 1<=A(L)<=10:return
	P,Q=x(B(g));M=b(K);J={}
	for(E,F)in L:R=g[D(0,E-1):E+2,D(0,F-1):F+2];G=i(m(h(R)));J[G]=g[E,F];M|=AR(P-E)==AR(Q-F)
	if not e(A in J for A in H):return
	N=C(g)
	for G in H:N[M&(g==G)]=J[G]
	return N
def FB(g):
	C=I(g)
	if not 1<=A(C)<=4:return
	D=AR(x(B(g))[N,:,:,:]-C[:,:,N,N]);E=k(D,1);F=E==H(E,0);G=J(D,1)%2==0;L=g[g!=0][:,N,N];return K(k(F,0)==1,k(L*F*G,0),0)
def FC(g):A=b(g);C=B(g)[1]//2;A[:,C]=g[:,C];return A
def FD(g):
	C=b(g)
	for(B,B,B,B,D)in n(g!=0):C[T(R(*D))]=2 if A(D)==6 else 1
	return C
def FE(g):A=C(g);B=A[:,::-2];B[B!=0]=3;return A
def FF(g):
	G,H=K(g==3)
	if not G.size:return
	J=C(g)
	for(A,B)in I((g!=0)&(g!=3)):
		if A in G:F=H[A3(o(H-B))];J[A,E(B,F)+1:D(B,F)]=g[A,B]
		elif B in H:F=G[A3(o(G-A))];J[E(A,F)+1:D(A,F),B]=g[A,B]
	return J
def FG(g):
	H,J=I(g==8),I(g==2)
	if A(H)!=1 or A(J)!=1:return
	(K,F),(G,L)=H[0],J[0];B=C(g);B[E(K,G):D(K,G)+1,F]=4;B[G,E(F,L):D(F,L)+1]=4;B[g!=0]=g[g!=0];return B
def FH(g):
	K,L=X(g)
	if not K.size:return
	B,D,E,F=H(K),H(L),J(K),J(L);A=C(g);A[B:E+1,D:F+1]=8
	for G in M(D,F+1):
		if not g[B,G]:A[:B,G]=8
		if not g[E,G]:A[E+1:,G]=8
	for I in M(B,E+1):
		if not g[I,D]:A[I,:D]=8
		if not g[I,F]:A[I,F+1:]=8
	A[g!=0]=g[g!=0];return A
def FI(g):return K(B1(g==0),3,0)
def FJ(g):
	if E(B(g))<3:return
	A=C(g);A[1:-1,1:-1]=0
	for(D,F)in I(g[1:-1,1:-1])+1:
		G=g[D,F]
		for(H,J,K,L)in((D,0,0,1),(D,-1,0,-1),(0,F,1,0),(-1,F,-1,0)):
			if g[H,J]==G:A[H+K,J+L]=G;break
	return A
def FK(g):
	for B in(g,g.T):
		H=d(n(B!=0))
		if A(H)!=2:return
		(F,M,I,N,F),(J,O,F,P,F)=H;K,L=D(M,O)+1,E(N,P)-1
		if I<J and K<L:G=C(B);G[I:J,K:L]=8;return G if B is g else G.T
def FL(g):
	B,C=K(g==8)
	if A(B)!=4 or p(B)!=1 or p(C)!=1:return
	D=b(g)
	for(E,F)in I((g!=0)&(g!=8)):D[H(B)+(E>H(B)),H(C)+(F>H(C))]=g[E,F]
	return D
def FM(g):
	F=C(g)
	for D in Q(g[-1]==2):
		for E in M(A(g)-1,-1,-1):
			F[E,D]=2
			if E and g[E-1,D]==5:
				D+=1
				if D>=B(g)[1]:return
				F[E,D]=2
	return F
def FN(g):
	A,C=X(g)
	if not A.size or p(C):return
	E,F=x(B(g));D=o(F-C[0]);return K(D<=J(A)-E,K(D%2,8,7),0)
def FO(g):
	A=C(g);H=d(n(g==9))
	for(I,B,G,E,J)in H:A[G:,B:E]=1
	for(I,B,G,E,J)in H:F=(E-B)//2;A[D(0,I-F):G+F,D(0,B-F):E+F]=3
	A[g==9]=9;return A
def FP(g):
	B,E=I(g==3),I(g==4)
	if A(B)!=1 or A(E)!=1:return
	D=C(g);D[T(B[0])]=0;D[T(B[0]+u(E[0]-B[0]))]=3;return D
FQ=F3,F4,F5,F6,F7,F8,F9,FA,FB,FC,FD,FE,FF,FG,FH,FI,FJ,FK,FL,FM,FN,FO,FP
def FR(g,ink):
	A,C=B(g)
	if C<2 or V(g)!=1:return
	D=Ai(g,ink);E=j(A)%(2*C-2);D[A-1-j(A),Ak(E,2*C-2-E)]=J(g);return D
def FS(g):
	E=C(g)
	for F in(E,E.T):
		B=F[i(V(F,1))];D=Q(B)
		if A(D)<2:return
		B[:]=B[D][(j(A(B))-D[0])%A(D)]
	return E
def FT(g):
	def A(g):A=[i(m(A))for A in g];return AS(f(A)[:,N],B(g))
	return E((A(g),A(g.T).T),key=lambda x:V(x!=g))
def FU(g):
	for K in M(E(B(g)),1,-1):
		L=I(G(s(g!=0,(K,K)),(2,3)))
		if A(L)==1:
			N,O=2*L[0]+K-1;D,F=X(g);P=C(g)
			for Q in M(3):
				D,F=F+(N-O)//2,(N+O)//2-D
				if H(D)<0 or H(F)<0 or J(D)>=A(g)or J(F)>=B(g)[1]:return
				P[D,F]=g[g!=0]
			return P
def FV(g):
	B,C=(Q(G(g,A))for A in(1,0))
	if A(B)!=1 or A(C)!=1:return
	E=g[B[0],C[0]];F=V((g!=0)&(g!=E));H,I=B[0]+F,C[0]-F
	if H<A(g)and I>=0:D=b(g);D[H,:]=D[:,I]=E;return D
def FW(g,ink):
	J=ink;A=q(g==J)
	if A is N:return
	K=C(g);X,Z,a,a=z(g==J);M,O=B(A);T=s(K,B(A));U=b(A)
	for c in Y(~A,W):
		P,Q=R(*c)
		if E(P)and E(Q)and D(P)<M-1 and D(Q)<O-1:U[P,Q]=S
	for(H,I)in L.ndindex(B(T)[:2]):
		if M==1 and H!=X or O==1 and I!=Z:continue
		V=T[H,I]
		if not F(V[A])and G(V[U]):K[H:H+M,I:I+O][A]=J
	return K
def FX(g,ink):
	J=C(g)
	for K in Y(g==0,W):
		G,H=R(*K);I=0 in G,0 in H,A(g)-1 in G,B(g)[1]-1 in H;M=A(K)==(D(G)-E(G)+1)*(D(H)-E(H)+1)
		if not M or I[0]or I[2]or sum(I)>1:continue
		if I[1]or I[3]:
			L=D(H)+2 if I[1]else E(H)-2
			if 0<=L<B(g)[1]and F(g[[E(G)-1,D(G)+1],L]):continue
		J[G,H]=ink
	return J
def FY(g,marker):
	F=marker;A=q(K(g==F,0,g))
	if A is N:return
	G=C(g)
	for L in Y(g==F,W):
		H,I=R(*L);J=G[E(H):D(H)+1,E(I):D(I)+1]
		if B(J)!=B(A):return
		J[:]=A
	return G
def FZ(g):
	P=m(h(g));H=Q(P==1)
	if A(H)!=1 or not F(g==0):return
	J=H[0];R=I(g==J)[0];K=I(g==0)
	for D in a(R-K,key=lambda v:o(v[0])):
		if not D[0]or o(D[0])!=o(D[1]):continue
		E=K+D;L=C(g)
		while S:
			M=G((E>=0)&(E<B(g)),1)
			if not F(M):return L
			N,O=E[M].T
			if F(g[N,O]==0):break
			L[N,O]=J;E=E+D
def Fa(g,ink):
	G=I(g)
	if A(G)!=2:return
	D,E=k(G,0)//2
	if D and E and D<A(g)-1 and E<B(g)[1]-1:F=C(g);F[D-1:D+2,E]=F[D,E-1:E+2]=ink;return F
def Fb(g):A=C(g);A[:,1::2]=g[::-1,1::2];return A
def Fc(g):A=C(g);AM(A,0);AM(A[:,::-1],0);return A
def Fd(g):
	F=P(g[g!=0])
	if A(F)!=2:return
	M,G=a(F,key=lambda k:q(g==k).size);H=C(g);N,O,Q,R=z(g==G)
	for(I,J)in((N,-1),(Q,1)):
		for(K,L)in((O,-1),(R,1)):
			if g[I,K]!=G:continue
			D,E=I+J,K+L
			while 0<=D<A(g)and 0<=E<B(g)[1]:H[D,E]=M;D,E=D+J,E+L
	return H
def Fe(g):
	for A in(g,g.T):
		H=Q(G(A,1))
		if not H.size:continue
		D=C(A)
		for(E,B)in I(A):
			if E in H:continue
			for J in(-1,1):
				K=H[J*(H-E)>0]
				if not K.size:continue
				F=K[0]if J>0 else K[-1];D[E:F:J,B]=A[E,B];D[F-1:F+2,B-1:B+2]=A[F,B];D[F,B]=A[E,B]
		return D if A is g else D.T
def Ff(g,ink):
	B=C(g)
	for D in B[1:-1]:
		A=Q(D)
		if A.size:E=D[A[0]:A[-1]];E[E==0]=ink
	return B
def Fg(g,marker):
	H=marker
	for J in M(4):
		B=t(g,J);D=I((B!=0)&(B!=H))
		if not A(D)or F(D[:,0]):continue
		K=C(B);E=C(D[:,1])
		for G in K:E+=Z(G[0]==H)-Z(G[-1]==H);L=(E>=0)&(E<A(G));G[E[L]]=B[0,D[L,1]]
		return t(K,-J)
def Fh(g):
	if not F(g):return
	L,M,P,R=z(g);B=g[L,M];D=(g!=0)&(g!=B)
	if not B or not F(D):return
	E=C(g)
	for(H,N,I)in((D,E,g),(D.T,E.T,g.T)):
		A=k(H,1);O=i(m(A[A>0]))
		for J in Q((A>0)&(A<O)):
			for G in Q(H[J]):N[:,G]=K(I[:,G],B,I[J,G])
	return E
def Fi(g,ink):
	if V(g)!=4:return
	J,G,K,H=z(g)
	if E(J,G)==0 or K+1==A(g)or H+1==B(g)[1]:return
	I=C(g)
	for D in(J,K):
		for F in(G,H):I[D-1:D+2,F-1:F+2]=g[D,H+G-F];I[D,F]=g[D,F]
		for F in M(G+2,H-1):
			if E(F-G,H-F)%2==0:I[D,F]=ink
	for D in M(J+2,K-1):
		if E(D-J,K-D)%2==0:I[D,[G,H]]=ink
	return I
def Fj(g,marker):
	C=marker
	if not F(g==C):return
	for B in(g,g.T):
		E,N,J,O=z(B==C)
		if not G(B[E,N:O+1]==C):continue
		H=K(B==C,C,0)
		for(D,L)in I((B!=C)&(B!=0)):
			M=2*(E if D-E<J-D else J)-D
			if 0<=M<A(B):H[M,L]=B[D,L]
		return H if B is g else H.T
def Fk(g,ink):
	H=[]
	for S in Y(g,W):Q,C=R(*S);H.append(f([E(Q),E(C),D(Q),D(C)]))
	if A(H)<2:return
	H.sort(key=lambda v:v[2]-v[0]+(v[3]-v[1]));G=H[1]-H[0]
	if not F(G)or F(G[:2]>0)or F(G[2:]<0):return
	O=K(g,g,ink);P=J(g);I,L,C,N=H[-1]+G
	for T in M(D(B(g))):
		if G[0]and I>=0:O[I,D(L,0):N+1]=P
		if G[1]and L>=0:O[D(I,0):C+1,L]=P
		if G[2]and C<A(g):O[C,D(L,0):N+1]=P
		if G[3]and N<B(g)[1]:O[D(I,0):C+1,N]=P
		I,L,C,N=f([I,L,C,N])+G
	return O
def Fl(g,ink):
	B=C(g)
	for F in Y(g,W):G,H=R(*F);I=A({g[A]for A in F});B[D(G)+1:D(G)+1+I,E(H):D(H)+1]=ink
	return B
def Fm(d):
	yield FS;yield FT;yield FU;yield FV;yield FZ;yield Fb;yield Fc;yield Fd;yield Fe;yield Fh;D=U.intersection(*(U(A.flat)for(A,B)in d))-{0};C=U.union(*(U(A[B!=A])for(B,A)in d))-{0}
	for B in a(D):yield O(FY,marker=B);yield O(Fg,marker=B);yield O(Fj,marker=B)
	for B in a(C):yield O(Fi,ink=B)
	for B in a(C-D):yield O(FR,ink=B);yield O(Fk,ink=B)
	if A(C)==1:
		B=AA(AJ(C))
		for E in(FW,FX,Fa,Ff,Fl):yield O(E,ink=B)
def g(d):
	yield lambda g:Am(g[g!=0],J,B(d[0][1]))if F(g)else N
	if e(B(A)==B(C)for(A,C)in d):
		for A in(lambda g:g,Bq,Br,lambda g:B0(g,W),lambda g:B0(g,S)):
			C=Bt(d,A)
			if C:yield O(Bs,feature=A,mapping=C)
def Fn(g,k,marker,mode):
	B=marker;A=g==B if B else g!=0
	def C(m):return AE.accumulate(m,0)&AE.accumulate(m[::-1],0)[::-1]
	D=s(A8(A,1),(3,3));E=B1(g==0),C(A)|C(A.T).T,F(D,(2,3)),F(D[:,:,::2,::2],(2,3)),F(A,0);return K((g==0)&E[mode],k,g)
def BU(d):
	A,C=d[0]
	if B(A)==B(C):
		for D in P(C[C!=A]):
			for E in P(A):
				for F in M(5):yield O(Fn,k=D,marker=E,mode=F)
def Fo(d):
	G,H=d[0]
	for(C,A)in A7(M(2),(2,3)):
		D=(B(G)[C]-A*B(H)[C])//(A-1)
		if D in(0,1):
			E=[(B2(B,C,D,A),E)for(B,E)in d]
			if e(A and B(A[0])==B(C)for(A,C)in E):
				I=Bv(E,A)
				for F in(0,I):
					if F is not N:yield O(Bu,axis=C,gap=D,count=A,mode=F)
def Fp(d):
	yield C6;yield C5
	if d[0][0].size>=d[0][1].size:return
	yield from(C9,CA,CD,CB,C8,B8,lambda g:B8(g,S),lambda g:C7(g,0),lambda g:Ao(g,0,Ad),lambda g:Ao(g,1,Bf))
	for A in U(d[0][1].flat)-U(d[0][0].flat):yield O(CC,ink=A)
	for(B,C)in((CE,BU),(lambda g:Ao(g,0,Bg),g)):yield from BV(d,B,C)
def BV(d,first,family):
	A=first;B=[(A(B),C)for(B,C)in d]
	if e(A is not N for(A,B)in B):
		for C in family(B):yield O(B9,first=A,second=C)
def BW(d):
	C,D=d[0];E,G=B(D);J,K=B(C)
	if B(C)==B(D)and F(C)and F(D):L,N=H(I(D),0)-H(I(C),0);yield lambda g:Bw(g,L,N);return
	if E>J or G>K:return
	O,P=J//E,K//G
	for(L,N)in A7(M(O),M(P)):
		if c(C[L::O,N::P],D):yield lambda g,i=L,j=N:g[i::O,j::P]
	yield lambda g:g[:A(g)-J+E,:B(g)[1]-K+G];yield lambda g:g[:A(g)-J+E,K-G:];yield lambda g:g[:E,:G]
def Fq(g,k):
	B=d(Bx(g,A1))
	if B:
		if k<2:
			C=[(A,B)for(A,B)in B if c(A,A[::-1])or c(A,A[:,::-1])]
			if A(C)==1:return C[0][0]if k==0 else C[0][1][1:-1,1:-1]
		else:D=E(B,key=lambda p:V(p[0]))[1];return D if k==2 else D[1:-1,1:-1]
def BX(d):return(O(Fq,k=A)for A in M(4))
def Ar(g,n):return g.repeat(n,0).repeat(n,1)
def Fr(g,n):
	if n and D(B(g))*n<=30:return AI(j(n*n).reshape(n,n)<V(g),g)
def Fs(d):
	C,D=d[0]
	if C.size>=D.size:return
	if e(A(C)==B(C)[1]for(C,D)in d):yield lambda g:L.block([[g,t(g,-1)],[t(g),g[::-1,::-1]]])
	yield lambda g:L.block([[g[::-1,::-1],g[::-1]],[g[:,::-1],g],[g[::-1,::-1],g[::-1]]]);yield lambda g:Ar(g,A(U(g.flat)-{0}));yield lambda g:Fr(g,g.size-V(g))
	for E in(Be,'mode',Bd,*P(C)):yield O(C4,mask=E,mode='copy')
def Ft(d):
	K=e(B(A)==B(C)for(A,C)in d)
	if not K:
		yield from Fp(d)
		if e(A.size>B.size for(A,B)in d):yield from CV(d)
	if e(B(A)[0]>=B(C)[0]and B(A)[1]>=B(C)[1]for(A,C)in d):yield from Cv(d)
	if K:yield from DA;yield from BO.values();yield from Dd;yield from E7;yield from EV(d);yield from F2(d);yield from FQ;yield from Fm(d)
	else:yield DN
	C=q;M=lambda g:Ar(g,2);N=lambda g:AO(g,(1,2));P=lambda g:Ah((g[::-1],g));Q=L.fliplr;G=Bp;yield from(Q,L.transpose,t,lambda g:g[::-1,::-1],M,lambda g:Ar(g,3),N,lambda g:Ag((g,g[:,::-1])),lambda g:Ah((g,g[::-1])),P,lambda g:A8(g,((0,A(g)),(0,B(g)[1])),mode=Aa),C,lambda g:Ay(g,AT(g),D),lambda g:Ay(g,AT(g),E),lambda g:Am(g,J,B(g)),Az,lambda g:A_(g,0,S),lambda g:A_(g,0,W))
	for F in(g,BU,Fo,BW,BX):yield from F(d)
	for(I,R)in((Q,C),(M,C),(C,N),(C,P),(C,G),(C,Az)):yield O(B9,first=I,second=R)
	for(I,F)in((Bo,g),(C,BW),(G,g),(lambda g:G(g,S),BX),(lambda g:Am(Bn(g),H),g)):yield from BV(d,I,F)
	yield from Fs(d)
	for F in(C0,C3):yield from F(d).values()
def play(train,g):
	A=[(f(A['input']),f(A['output']))for A in train]
	for B in Ft(A):
		if e(c(B(A),C)for(A,C)in A):
			C=B(f(g))
			if C is not N:return C.tolist()
if __name__=='__main__':
	import json,sys
	def BY(task):return[play(task['train'],A['input'])for A in task['test']]
	As=json.load(sys.stdin);print(json.dumps(BY(As)if AX(As,AY)else d(AG(BY,As))))