# fmt: off
# ruff: noqa
u=round
h='c'
A1=isinstance
y=dict
t='5'
a='r'
z=iter
Z=str
R=''
f=frozenset
X=all
W=list
P=sum
V=True
N=zip
M=False
U=any
T=next
Q=sorted
O=map
K=abs
J=None
I=max
H=enumerate
G=tuple
F=min
C=set
E=range
D=int
B=len
def Y(grid,monochrome):
	J,K=grid.shape;A=grid.tolist()
	for G in E(J):
		for H in E(K):
			L=A[G][H]
			if not L:continue
			A[G][H]=0;I=[(G,H)]
			for(B,C)in I:
				for(D,F)in((B-1,C),(B+1,C),(B,C-1),(B,C+1)):
					if 0<=D<J and 0<=F<K:
						M=A[D][F]
						if M and(not monochrome or M==L):I.append((D,F));A[D][F]=0
			yield I
import numpy as A
def L(g):
	C=g.copy();H=[]
	while V:
		K=A.argwhere(g==0)
		if B(K)!=1:return
		L=G(O(D,K[0]))
		if L in H:break
		H.append(L);C=A.where(g==0,C,g);g=yield 5
	E=C==4;M=A.pad(E[:-2,1:-1]&E[2:,1:-1]&E[1:-1,:-2]&E[1:-1,2:],1);N=[(D(A),D(B),D(C[A,B]))for(A,B)in A.argwhere(M)if C[A,B]>5];R=c if 1 in C[:60]else S;I={0:[]}
	for T in R(C,M,N,H):
		F={}
		for(U,P)in I.items():
			for(W,Q)in T.items():
				J=U|W
				if J not in F or B(F[J])>B(P)+B(Q)+1:F[J]=P+Q+[5]
		I=F
	for X in I.get((1<<B(N))-1,[])[:-1]:yield X
def S(board,mask,targets,centers):
	U=board
	for(J,L)in centers:
		def V(a,b):
			if 0<=a<63 and 0<=b<64 and not mask[a,b]:return U[a,b]
			return-1
		def k():
			for A in E(1,22):yield[(0,A),(0,-A)];yield[(A,0),(-A,0)];yield[(B*A,C*A)for B in[-1,1]for C in[-1,1]]
		F={(0,0)};Z=T((V(J+A,L+B)for(A,B)in[(0,0),(1,0),(0,1),(1,1)]if V(J+A,L+B)>5),-2)
		for l in k():
			for(W,X)in l:
				if V(J+W,L+X)==Z and(W-A.sign(W),X-A.sign(X))in F:F.add((W,X))
		if B(F)<4:
			for M in E(2,22):
				N={(A,B*(M-K(A)))for A in E(-M,M+1)for B in[-1,1]}
				if P(V(J+A,L+B)==Z for(A,B)in N)>B(N)*.7 and Z>5:F=N;break
			else:
				for M in E(2,22):
					N={(A,B*(M-K(A)))for A in E(-M,M+1)for B in[-1,1]};G=[V(J+A,L+B)for(A,B)in N if V(J+A,L+B)>5]
					if B(G)>B(N)*.7:Z=I(G,key=G.count);F=N;break
		F|={(-A,-B)for(A,B)in F};c={};e={}
		for(O,Q)in A.argwhere((U[:-1,:-1]==2)&(U[1:,1:]>5)):
			if U[O+1,Q]==U[O,Q+1]==2:
				for R in E(D(O)+1,D(O)+5):
					for S in E(D(Q)+1,D(Q)+5):e[R,S]=D(U[O+1,Q+1])
		d={}
		for((O,Q),Y)in e.items():
			for(W,X)in F:f=O-W,Q-X;d[f]=Y if d.get(f,Y)==Y else-1
		g=[(J,L,Z,[])];h=C()
		for(R,S,Y,i)in g:
			j=P(1<<A for(A,(B,C,D))in H(targets)if D==Y and(B-R,C-S)in F)
			if j not in c:c[j]=i
			for(m,(a,b))in H(((R-3,S),(R+3,S),(R,S-3),(R,S+3)),1):
				G=d.get((a,b),Y)
				if G>0 and 0<=a<63 and 0<=b<64 and(a,b,G)not in h:h.add((a,b,G));g.append((a,b,G,i+[m]))
		yield c
def c(board,mask,targets,centers):
	C=board;R=A.argwhere(C[:60]==1);o,p=O(D,R.min(0));q,r=O(D,R.max(0));Z=[(D(A),D(B),D(A+4),D(B+4))for(A,B)in A.argwhere((C[:-1,:-1]==1)&(C[1:,:-1]==1)&(C[:-1,1:]==1)&(C[1:,1:]==1))if A<60 and C[A-1,B]!=1 and C[A,B-1]!=1 and(C[A,B:B+5]==1).all()];a=[]
	for N in E(1,58):
		if C[N,0]==2 and C[N+1,0]>5:a.append((N,-3,N+4,1,D(C[N+1,0])))
	for(L,M)in A.argwhere((C[:-1,:-1]==2)&(C[1:,1:]>5)):
		if C[L+1,M]==C[L,M+1]==2:
			Q=1
			while L+Q<64 and C[L+Q,M+1]>5:Q+=1
			a.append(G(O(D,(L,M,L+Q,M+Q,C[L+1,M+1]))))
	def S(y,x):
		S=D(C[y,x+1]);e=S==5
		if e:X=T(A for A in E(1,22)if 0<=x-A and x+A<64 and C[y,x+A]>5 and C[y,x+A]==C[y,x-A]);S=D(C[y,x+X]);f=y-X,x-X,y+X,x+X,S
		else:V=I([A for A in E(1,22)if y>=A and C[y-A,x]==S]);W=I([A for A in E(1,22)if x>=A and C[y,x-A]==S]);f=y,x,y,x,S
		def b(a,b,c,d):return U(a<=C and c>=A and b<=D and d>=B for(A,B,C,D)in Z)if B(Z)>1 else a<=q and c>=o and b<=r and d>=p
		def s(a,b,c,d,u,v):
			if e:return u in(a,c)and b<=v<=d or v in(b,d)and a<=u<=c
			return u==a and K(v-b)<=W or v==d and K(u-c)<=V
		def t(p,q,r,s):
			if F(p,r)-22>u:return
			A=J
			for(C,D,E,G,H)in a:
				if e:
					if(C<=p<=E or C<=r<=E)and s>=D and q<=G or(D<=q<=G or D<=s<=G)and p<=E and r>=C:A=H if A is J else-1 if B(Z)==1 else H
				elif C<=p<=E and q+W>=D and q-W<=G or D<=s<=G and r+V>=C and r-V<=E:A=H if A is J else-1 if B(Z)==1 else H
			return A
		u=I((A for(B,C,A,D,E)in a),default=-100);j=[(f,[])];k={f};g={};h={}
		for((N,O,Q,R,l),m)in j:
			n=P(1<<A for(A,(B,C,D))in H(targets)if l==D and s(N,O,Q,R,B,C))
			if n not in g:g[n]=m
			for(v,(Y,c))in H(((-3,0),(3,0),(0,-3),(0,3)),1):
				A,G,L,M=N+Y,O+c,Q+Y,R+c
				if e:
					if b(A,G,L,M):
						if Y:A,G,L,M=N+I(Y,0),O-(3 if(R-O)%2==0 else 0),Q+F(Y,0),R+(0 if(R-O)%2==0 else 3)
						else:A,G,L,M=N-(3 if(Q-N)%2==0 else 0),O+I(c,0),Q+(0 if(Q-N)%2==0 else 3),R+F(c,0)
					if F(L-A,M-G)<3 or b(A,G,L,M)or F(A+L,G+M)<0 or I(A+L,G+M)>126:continue
				else:
					if b(A,G-W,A,G+W):A,G=N,O
					if b(L-V,M,L+V,M):L,M=Q,R
					if K(A-L)>V or K(G-M)>W or F(A,G,L,M)<0 or I(A,G,L,M)>62:continue
				i=A,G,L,M
				if i not in h:h[i]=t(A,G,L,M)
				d=A,G,L,M,h[i]or l
				if d[-1]>0 and d not in k:k.add(d);j.append((d,m+[v]))
		return g
	for(V,W)in centers:yield S(V,W)
import numpy as A
def b(g):
	def K(y,x):B=g[y+1:y+6,x+1:x+6]==5;return F(A.rot90(B,C).tobytes()for B in(B,B.T)for C in E(4))
	J=[]
	for B in E(58):
		I=[]
		for C in E(58):
			G=g[B,C]
			if G<=5 or C and g[B,C-1]==G or not(g[B:B+7,C]==G).all()or B and g[B-1,C]==G:continue
			H=C
			while H<64 and g[B,H]==G:H+=1
			if(H-C)%7==0:I.append((D(G),[K(B,A)for A in E(C,H,7)]))
		if I:J.append(I)
	return J
def d(g):
	A=b(g)
	if B(A)<3:return
	G=[(B,C)for A in A[:-2]for(B,C)in N(A[::2],A[1::2])];L=A[-2][0];j,D=A[-1][0]
	def d(color,seq):
		D=color;A=seq
		if not A:yield[]
		for((E,C),(I,F))in G:
			if E==D and A[:B(C)]==C:
				for H in d(D,A[B(C):]):yield F+H
	U=[L];I=J
	for(W,X)in U:
		if W==j and B(X)==B(D):I=X;break
		if B(U)>30:break
		for k in d(W,X):U.append((T(B[0]for(A,B)in G if A[0]==W),k))
	if not I:
		import itertools as Y;R=[B[0]for A in A[:-2]for(C,B)in A]
		def l():
			for Q in Y.permutations(E(B(G))):
				F=I=0;K=[J]*B(R)
				for N in Q:
					for(A,(T,M))in H(G[N]):
						S=L[1]if A==0 else D;O=F if A==0 else I;P=S[O:O+B(M)]
						if B(C(P))!=1:break
						K[2*N+A]=P[0]
						if A:I+=B(M)
						else:F+=B(M)
				if J not in K and F==B(L[1])and I==B(D):yield K
		if B({A[0]for(A,B)in G})>1 and B(A)==5 and B(D)==6 and B(L[1])==3:
			K,e=A[0][1][1];f=A[-3][1][1][0];Z=[(K,e),(e,K),(f,f)]
			def m():
				for B in Y.permutations(E(3)):
					A={}
					for((F,G),C)in N(Z,B):A.update(N((F,G),D[2*C:2*C+2]))
					if[A[C]for B in Q(E(3),key=lambda j:B[j])for C in Z[B]]!=D:continue
					for I in Y.permutations(A):yield[E for(C,(D,B))in H(N(B,I))for E in(L[1][D],Z[C][0],B,A[B])]
			I=F(m(),key=lambda z:P(A!=B for(A,B)in N(z,R)))
		elif B(G)<=6:I=F(l(),key=lambda z:P(A!=B for(A,B)in N(z,R)),default=J)
		if not I:return
		D=R;h=V
	else:h=M
	S={1:{},2:{}}
	for(a,i)in H(I):
		if a:g=yield 4
		O=D[a]
		while O!=i:
			def n(a,p=O,t=i):
				A=p
				for B in E(8):
					if A==t:return B
					if A not in S[a]:return B+8
					A=S[a][A]
				return 32
			K=F([1,2],key=n);g=yield K;c=([B[0]for A in b(g)[:-2]for(C,B)in A]if h else b(g)[-1][0][1])[a];S[K][O]=c;S[3-K][c]=O;O=c
import numpy as A
def g(g):
	def v(k):return[(D(A.mean(E)),D(A.mean(G)))for C in Y(g==k,M)if B(C)>5 for(G,E)in[N(*C)]if F(E)>0]
	R,a=v(8),v(14)
	if not a:return
	o=bool(R)
	if not R:R=a
	O=2 if(g==8).sum()/B(R)>18 else 1;L=[]
	for(S,V)in A.argwhere(~A.isin(g,[3,4,5,8,14])):
		d=g[S,V]
		if 3<S<64-2*O and O<=V<64-2*O and g[S-1,V]!=d and g[S,V-1]!=d and(g[S:S+2*O,V:V+2*O]==d).all():L.append((D(S),D(V)))
	j={C:D(g[A-O,B-O])for(C,(A,B))in H(L)if g[A-O,B-O]!=4 and g[A-O,B-O]==g[A+2*O,B+2*O]==g[A-O,B+2*O]==g[A+2*O,B-O]}
	if not j:return
	def p(g):return[D(g[A])for A in L]
	c=[]
	if o and B(R)>=4 and B({A for(A,B)in R})<B(R)and B({A for(B,A)in R})<B(R):
		w=[]
		for(h,x)in((0,1),(1,-1)):
			A6={A[1-h]for A in R}&{A[1-h]for A in a};k=Q((A for(A,B)in H(L)if B[h]in A6),key=lambda i:L[i][::x])
			for(A7,A8)in((1,R),(-1,a)):
				e=T(A for A in A8 if A[1-h]==L[k[0]][h]);P=W(E(B(L)))
				for(Z,b)in H(k):P[b]=k[(Z+x*A7)%B(k)]
				c.append((P,e))
	else:w=R
	for f in w:
		if not o and B(L)>=24:
			c.clear();A9=[(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
			def AA(y,x,dirs=A9):return[[(y+B*A,x+C*A)for(B,C)in dirs]for A in[3,6,9]]
			l=C(a);y=[]
			for S in E(9,55,1):
				for V in E(9,55):
					if(S-9,V)not in L:continue
					m=AA(S,V)
					if not X(B in L for A in m for B in A):continue
					for(b,Z)in[(0,12),(12,0)]:
						e=F(l,key=lambda a,y=S,x=V,i=b,j=Z:K(a[1]-y-i)+K(a[0]-x-j));l.remove(e);P=W(E(B(L)))
						for(AB,z)in H(m):
							for(A0,i)in H(z):P[L.index(i)]=L.index(m[(AB-1)%3][A0]if Z else z[(A0+1)%8])
						c.append((P,e))
					for i in m[-1]:
						for d in j:
							if I(K(i[0]-L[d][0]),K(i[1]-L[d][1]))<=3:y.append((d,L.index(i)))
			if c and B(l)==1:
				P=W(E(B(L)))
				for(b,Z)in y:P[b],P[Z]=Z,b
				c.append((P,l.pop()));break
		AC=F(a,key=lambda t,button=f:(t[1]!=button[1],K(t[0]-button[0])))if B(R)<4 else F(a,key=lambda t,button=f:(t[0]!=button[0],K(t[1]-button[1])))if not U(A[1]==f[1]for A in a)else F(a,key=lambda t,button=f:(t[1]!=button[1],t[0]<button[0],K(t[0]-button[0])));q=[p(g)]
		for _ in E(3 if B(R)<4 else 2):g=yield f;q.append(p(g))
		A1=[G(A)for A in N(*q[:-1])];AD=[G(A)for A in N(*q[1:])];P=[J]*B(L)
		for e in C(A1):
			n=[A for(A,B)in H(A1)if B==e];r=[A for(A,B)in H(AD)if B==e]
			if B(n)!=B(r):return
			def AE(i,j):A,B=L[i];C,D=L[j];return I(K(A-C),K(B-D))
			while n:_,b,Z=F((AE(A,B),A,B)for A in n for B in r);P[Z]=b;n.remove(b);r.remove(Z)
		c.append((P,f))
		if o:c.append(([P.index(A)for A in E(B(P))],AC))
	A2=G(j);s=[(A2,[])];A3={A2};AF=p(g)
	for(A4,A5)in s:
		if X(AF[A]==B for(A,B)in N(A4,j.values())):
			for t in A5:g=yield t
			return
		if B(s)>200000:break
		for(P,t)in c:
			u=G(P[A]for A in A4)
			if u not in A3:A3.add(u);s.append((u,[t]+A5))
import numpy as A
def i(frame):
	z=frame;A0=I(E(4),key=lambda i:A.where(A.rot90(z,i)==9)[0].mean());L=A.rot90(z,A0).copy();L[L==7]=3;U=A.where(L==9)[0];M=D(I(U))+1;O=T(A for A in E(1,6)if not(L[M-1-A]==9).any())
	def k(y,x):
		for A in E(A0):y,x=x,63-y
		return D(x),D(y)
	a=[D(A)for A in A.where(L[M-1]==5)[0]if A==0 or L[M-1,A-1]!=5];r=[0]+[A+O for A in a];l=B(r);s=[];S=[];d=[];m={};e={}
	for(C,P)in H(a):
		Y=D(A.where(L[:,P]==5)[0].min());S.append((M-Y)//O)
		for R in(-1,O):
			if L[M-1,P+R]==9:f=C+D(R>0);s.append((f,2*C+1-f,k(M-1,P+R)))
		for K in A.unique(L[Y:M,P]):
			if K==5:continue
			U=D(A.where(L[:,P]==K)[0].max())
			if K==1:d.append((C,C+1,M-U-1,k(U-1,P)))
			else:m[D(K)]=C,C+1,M-U-1
	n=[];g=[0]*l;S=[F(S[I(0,A-1):A+1])for A in E(l)];o=[]
	for(C,(A7,A8))in H(N(r,a+[64])):
		b=L[:M,A7:A8];A1=A.where((b==5).sum(axis=1)>O)[0];c=D(A1.max())+1 if A1.size else 0
		if c:S[C]=(M-c)//O;o.append((C,c-O))
		h=A.where(b[c:]==0)[0];n.append((M-c-D(h.min()))//O if h.size else 0)
		for K in A.unique(b[c:]):
			if K>=6 and K!=9:e[D(K)]=C
	d=[A for A in d if A[2]<=F(S[A[0]],S[A[1]])*O]
	for(C,Z)in o:
		P=a[0 if C==0 else-1];p=1 if C==0 else l-2;b=L[:Z,r[C]:(a+[64])[C]];i=B(n);h=A.where(b==0)[0];n.append((Z-D(h.min()))//O if h.size else 0);g.append(M-Z);Y=D(A.where(L[:,P]==5)[0].min());S.append((Z-Y)//O)
		for K in A.unique(b):
			if K>=6 and K!=9:e[D(K)]=i
		for R in(-1,O):f=i if(R<0)==(C==0)else p;s.append((f,i+p-f,k(Z-1,P+R)))
		for K in A.unique(L[Y:Z,P]):
			if K==5:continue
			U=D(A.where(L[Y:Z,P]==K)[0].max())+Y
			if K==1:d.append((i,p,M-U-1,k(U-1,P)))
			else:m[D(K)]=i,p,M-U-1
	if o:
		for C in E(l):
			if not g[C]and C not in y(o):S[C]=I(S[C],(M-F(A.where(L[:,B]==5)[0].min()for B in a))//O)
	if e.keys()!=m.keys():return
	A2=Q(e);A9=G(e[A]for A in A2);A3=G(n),A9;t=[A3];q={A3:J}
	def A4(state,action):
		A=state
		if A not in q:q[A]=(V,j),action;t.append(A)
	for(V,j)in t:
		if X(A in(C,D)and V[A]*O+g[A]==E for(B,A)in N(A2,j)for(C,D,E)in[m[B]]):
			A5=[];u=V,j
			while q[u]:u,AA=q[u];A5.append(AA)
			return A5[::-1];return
		if B(t)>500000:break
		for(v,A6,w)in s:
			if V[A6]>0 and V[v]<S[v]:x=W(V);x[v]+=1;x[A6]-=1;A4((G(x),j),w)
		for(C,R,AB,w)in d:
			if V[C]*O+g[C]==V[R]*O+g[R]==AB:AC=G(C+R-A if A in(C,R)else A for A in j);A4((V,AC),w)
import numpy as A
def j(g):
	from collections import deque
	if 2 not in g:
		K,T=A.where(g==1)
		for(H,J)in N(K,T):
			if g[H,J-1]!=1 and g[H-1,J]!=1:yield(D(J),D(H))
		yield(36,55);return
	e=[33,35,39,41,45,47];f=[D(A)for A in A.where(g[33]==1)[0]if g[33,A-1]==1 and g[33,A+1]==1 and A>31];V=B(f);Y=G(O(D,A.argwhere(g[54:]==9)[-1][::-1]));Y=Y[0],Y[1]+54;X=g[4:32,33:61];Z=X.reshape(7,4,7,4).transpose(0,2,1,3);r=((Z==11)|(Z==15)).sum(axis=(2,3));b=A.argwhere(r>11);K,T=O(D,b.min(0));h=D(b[:,0].max()-K+1);a=C(O(G,A.argwhere((Z==11).sum(axis=(2,3))==8)));s=C(O(G,A.argwhere((Z==6).any(axis=(2,3)))));t=C(A.where((X==14).any(1))[0]//4);i=(X==11)|(X==15)
	for(H,J)in[*b,*a]:i[4*H:4*H+4,4*J:4*J+4]=M
	j=A.argwhere(i);H,J=j.min(0)+2;u=H//4,J//4;c=u,(A.ptp(j[:,0])+1)//4,15 in X;k={'D':[33,35],'L':[33],'R':[35],'U':[33,47],'S':[33,41],'B':[41],'T':[33,39],'P':e}
	if not a:k['L']=[35,47]
	d=deque([((K,T),h,M,R)]);l=C()
	while d:
		(H,J),m,n,L=d.popleft()
		if((H,J),m,n)==c:break
		if L and B(L)%V==0 and(H,J)not in a:continue
		for(P,(v,w))in N('UDLRBSP.',[(-1,0),(1,0),(0,-1),(0,1),(0,0),(0,0),(0,0),(0,0)]):
			Q,W=H+v,J+w;S=m+(P=='B')-(P=='S');o=n or P=='P'
			if P in'BSP'and(a or c[1]==h==1):continue
			if S<1 or S>2 or F(Q,W)<0 or I(Q,W)+S>7:continue
			if U((A,B)in s for A in E(Q,Q+S)for B in E(W,W+S)):continue
			if Q in t and B(L)%V>=2:continue
			p=Q,W,S,o,(B(L)+1)%V
			if p not in l:l.add(p);d.append(((Q,W),S,o,L+P))
	else:return
	if c[2]:L+='T'
	for q in E(0,B(L),V):
		for(T,P)in N(f,L[q:q+V].ljust(V)):
			for K in e:
				if(g[K,T]==5)!=(K in k.get(P,[])):g=yield(T,K)
		g=yield Y
def k(g):
	L=[B for A in[1,8]for(C,B)in H(g[A])if B>5 and g[A,C-1]==5];M={(B,A):D(g[A,B])*(-1 if g[A+1,B+1]==4 else 1)for A in E(54,62)for B in E(1,63)if g[A,B]>5 and g[A-1,B]==g[A,B-1]==4};K={}
	for A in E(12,49):
		for F in E(1,58):
			I=g[A,F]
			if I>5 and(g[A-4:A+6,F]==I).all()and g[A-4,F+1]==I and g[A+5,F+1]==I and g[A,F+1]==4:
				O=[]
				for C in E(F+4,63,6):
					if g[A,C]==2 or g[A-1,C]>5:O.append((C,A)if g[A,C]==2 else-D(g[A-1,C])if g[A,C]==4 else D(g[A,C]))
					else:break
				K[I]=O
	def N(todo,assigned,idx,depth=0):
		F=depth;D=idx;A=assigned
		if D==B(L):
			if B(A)==B(M):return A
			return
		if not todo or F>2*B(L):return
		C,*O=todo
		if C in A:C=M[A[C]]
		for(H,E)in M.items()if A1(C,G)else[(J,C)]:
			if H in A.values():continue
			P=A|{C:H}if H else A
			if E<0 and-E in K:I=N(K[-E]+O,P,D,F+1)
			elif E==L[D]:I=N(O,P,D+1,F+1)
			else:continue
			if I:return I
	P=N(K.get(8,[]),{},0)
	if P:
		for(Q,R)in P.items():yield R;yield Q
		yield 5
import numpy as A
def l(g):
	a=A.random.default_rng(0);d=[];u,v=A.where(A.abs(A.arange(-3,4)[:,J])+A.abs(A.arange(-3,4))==4);W=A.lib.stride_tricks.sliding_window_view(g,(7,7))[:,:,u,v]
	for(L,O)in A.argwhere(g==6):
		if not 2<=O<62 or not 2<=L<62:continue
		e=C(g[L-2:L+3,O-2:O+3].ravel())-{1,5,6}
		if g[L,O+1]<=6 or not e or F(e)<7:continue
		l=g[L+2,O];w=A.argwhere(g==l);D=A.array([A for A in w if 1<A[1]<63 and g[A[0],A[1]+1]in(0,3)and g[A[0],A[1]-1]in(0,3)])
		if not B(D):continue
		b=[A+3 for A in A.argwhere((W>5).all(2))if C(W[G(A)])==e]
		if B(b)!=1:continue
		R=b[0];d.append((l,D,R))
	if 4 in g:
		from itertools import combinations as x;y=A.argwhere(g==4);f=A.lib.stride_tricks.sliding_window_view(g,(5,5));h={};m=[]
		for(L,O)in A.argwhere(((f==0)|(f>5)).sum((2,3))==21):
			n=A.array([L+2,O+2]);o=f[L,O]
			if o.max()>5:h[o.max()]=n
			else:
				D=T((A.array(C)for B in E(2,6)for C in x(y,B)if A.array_equal(A.sum(C,axis=0)//B,n)),J)
				if D is J:return
				m.append(D)
		b=[(A+3,C(W[G(A)]))for A in A.argwhere((W>5).all(2))if C(W[G(A)])<=h.keys()]
		for(D,(R,z))in N(m,Q(b,key=lambda r:r[0][1])):
			for X in Q([h[A]for A in z],key=lambda a:-A.linalg.norm(a-R))+[R]:d.append((4,D,X))
	for(i,D,R)in Q(d,key=lambda item:B(item[1])):
		S=B(D)
		for A4 in E(10):
			if A.array_equal(D.sum(0)//S,R):break
			p=(g==5)|(g==1)
			if i==4:p&=(A.lib.stride_tricks.sliding_window_view(A.pad(g,2),(5,5))!=2).all((2,3))
			V=p;V[:3]=V[-3:]=M;V[:,:3]=V[:,-3:]=M;q=A.argwhere(V)
			for Y in E(1,S+1):
				c=24000;j=a.random((c,S)).argsort(axis=1)[:,:Y];r=R*S-D.sum(0)+D[j].sum(1)+a.integers(S,size=(c,2));A0=r//Y;P=A0[:,J,:]+a.integers(-15,16,(c,Y,2))
				if Y==S:
					k=q[(A.abs(q-R)<=14).all(1)]
					if not B(k):return
					P=k[a.integers(B(k),size=(c,Y))]
				P[:,-1,:]=r-P[:,:-1,:].sum(1);s=V[G(P.clip(0,63).transpose(2,0,1))].all(1);A1=D[j];A2=(D.sum(0)+(P-A1).cumsum(1))//S
				for A3 in[(0,0),(2,0),(-2,0),(0,2),(0,-2),(-1,-2),(1,2),(2,-1),(-2,1)]:
					if i!=4:s&=(g[G((A2+A3).clip(0,63).transpose(2,0,1))]!=10).all(1)
				for Z in A.where(s)[0][:500]:
					if U(I(K(A-B))<4 for A in P[Z]for B in D):continue
					if U(I(K(B-C))<4 for(A,B)in H(P[Z])for C in P[Z,:A]):continue
					break
				else:continue
				break
			else:return
			for(t,X)in N(j[Z],P[Z]):
				L,O=D[t]
				if g[L,O+1]!=0:g=yield(O,L)
				g=yield G(X[::-1])
				if g[G(X)]!=i:break
				D[t]=X
from collections import deque
import numpy as A
def e(g):return G(A.argwhere((g==12)&(A.roll(g,-2,0)==9))[0]+[2,2])
def p(cell):return h if 8 in cell else's'if cell[0,0]==0 else a
def q(g,r,c,cells):
	for(A,B)in[(-1,0),(1,0),(0,1),(0,-1)]:
		if g[r+3*A,c+3*B]==1:
			while(r-5*A,c-5*B)in cells:r-=5*A;c-=5*B
			break
	return r,c
def m(g):
	T=g.copy();K=A.full_like(g,5);U={};Z=M;l=e(g)
	for m in E(120):
		L=e(g);a,b=L;U[L]=U.get(L,0)+1
		if L==l and m and(g[61]==11).sum()==42 and Z:break
		W=g.copy();W[a-2:a+3,b-2:b+3]=3;c=(W!=5)&((K==5)|(K==3)|(K==4));K[c]=W[c];X=C();d=M;f=C()
		for G in E(7,58,5):
			for J in E(11,60,5):
				if J==11 and G>=52:continue
				N=K[G-1:G+2,J-1:J+2]
				if 4 in N or(N==5).all():continue
				if 5 in N and N.max()>5:d=V;continue
				if 0 in N:f.add(p(N))
				if K[G,J]!=5:X.add((G,J))
		Z=d and B(f)==3;h=[(L,R)];i={L};j=-1;k=1
		for((G,J),S)in h:
			if S:
				n=P(K[A,B]==5 for A in E(I(7,G-15),F(58,G+16),5)for B in E(I(11,J-15),F(60,J+16),5)if(A-G)**2+(B-J)**2<=300);Y=(n+1)/(B(S)+1)/(1+U.get((G,J),0))
				if g[G-1,J-1]==11 and(g[61]==11).sum()<=16:Y+=20/B(S)
				if Y>j:j=Y;k=D(S[0])
			for(o,(r,s))in H([(5,0),(0,5),(0,-5),(-5,0)]):
				O,Q=G+r,J+s
				if(O,Q)not in X:continue
				O,Q=q(K,O,Q,X)
				if(O,Q)in i:continue
				i.add((O,Q));h.append(((O,Q),S+'2431'[o]))
		g=yield k
	K[52:,:12]=T[52:,:12];K[T!=5]=T[T!=5];return K
def n(g,fog=M):
	r,s=e(g);i=g[55:61:2,3:9:2];t=42 if i.max()==14 else 21;A4=['010110011','111001101','110011101','010010111','101101111','011101010'];A5=[A.array(W(B)).reshape(3,3)=='1'for B in A4];u={A.rot90(D,-B).tobytes():(C,B)for(C,D)in H(A5)for B in E(4)};A6,P=u[(i!=5).tobytes()];j=deque([(r,s,P,A6,D(i.max()),t,f(),R)]);v={};Q={}
	for G in E(r%5,60,5):
		for C in E(s%5,62,5):
			if F(G,C)<2 or G>=52 and C<12:continue
			M=g[G-1:G+2,C-1:C+2]
			if 4 in M or(M==5).all():continue
			Q[G,C]=M
	A7={A for(A,B)in Q.items()if 5 not in B};w={A:A8 for A in Q if(A8:=q(g,*A,A7))!=A};N={};S={};T=1
	for(k,M)in Q.items():
		if 5 in M and M.max()>5 and 3 not in M:N[k]=*u[(M!=5).tobytes()],D(M.max())
		if 11 in M:S[k]='f'
		if 0 in M:S[k]=p(M)
	l={}
	for((G,C),I)in W(S.items()):
		if fog and I==a:l[I]=7,C;T=10;del S[G,C]
		elif I==a and(B(w)>5 or B(N)>1)or I in'sc'and B(N)>1:l[I]=G,C;del S[G,C];T=8 if B(N)>1 else 4
	x={}
	for(G,C)in Q:x[G,C]=[(Z(D),w.get((G+A,C+B),(G+A,C+B)))for(D,(A,B))in H([(-5,0),(5,0),(0,-5),(0,5)],1)if(G+A,C+B)in Q]
	y=[]
	for O in E(T):
		z=S.copy()
		for(K,L)in Q:
			I=J
			for(V,(m,n))in l.items():
				if fog:
					if L==n and K==m+5*F(O+1,9-O):I=V
				elif V==h:
					if(K-m,L-n)==[(0,0),(0,-5),(-5,-5),(-10,-5),(-10,0),(-10,5),(-5,5),(0,5)][O]:I=V
				elif K==m and L==n+F(O,T-O)*(-5 if T==8 and V==a else 5):I=V
			if I:z[K,L]=I
		y.append(z)
	while j:
		G,C,A9,A0,A1,AA,U,o=j.popleft();O=(B(o)+1)%T
		for(A2,(K,L))in x[G,C]:
			I=y[O].get((K,L));P=A9;Y=A0;b=A1
			if I==h:b={12:9,9:14,14:8,8:12}[A1]
			if I=='s':Y=(A0+1)%6
			if I==a:P=(P+1)%4
			if(K,L)in N:
				if N[K,L]!=(Y,P,b)and(K,L)not in U:continue
				if B(N)==1 or X(A in U or A==(K,L)for A in N):return o+A2
			c=AA-1;d=U
			if(K,L)in N:d=U|{(K,L)}
			if I=='f'and(K,L)not in U:c=t;d=U|{(K,L)}
			A3=K,L,P,Y,b,d,O
			if v.get(A3,0)<c:v[A3]=c;j.append((K,L,P,Y,b,c,d,o+A2))
def o(g):
	A=(g==5).sum()>2000
	if A:g=yield from m(g)
	for B in n(g,A)or R:yield D(B)
import numpy as A
def r(g):
	from functools import lru_cache as AJ;from heapq import heappop,heappush as AK;O={};Y={};f=g.copy()
	for(M,L)in A.argwhere(g==2):
		if g[M-1,L]!=2 and g[M,L-1]!=2:
			m=T(A for A in E(1,14)if L+A>=64 or g[M,L+A]!=2);y=T(A for A in E(1,14)if M+A>=64 or g[M+A,L]!=2)
			if m==y:Z=m//2;Y[D(g[M+Z,L+Z])]=D(L+Z),D(M+Z);f[M:M+y,L:L+m]=2;continue
			if m==11:O[D(g[M+1,L+1])]=[(D(L+2),D(M+2)),(D(L+8),D(M+2))];f[M:M+5,L:L+11]=2;continue
			t=y>m;O[D(g[M+2,L+2])]=[(D(L+3),D(M+3)),(D(L+3+6*(not t)),D(M+3+6*t))];f[M:M+7+6*t,L:L+7+6*(not t)]=2
	A9={}
	for(n,o)in A.argwhere(f==11):
		if 4<=n<60 and 4<=o<60:
			z=[D(f[n+A,o+B])for(A,B)in[(3,0),(0,3),(-3,0),(0,-3)]]
			if C(z)<=O.keys()and B(C(z))==4:A9[11]=z
	X={}
	for M in E(21):
		for L in E(21):n,o=3*M,3*L;R=f[n:n+3,o:o+3];X[M*32+L]=R
	h=C();p=0;i={};A0=C()
	for(a,R)in X.items():
		if(R==13).sum()>=4:h.add(a)
		if 15 in R:p|=1<<a
		if 1 in R:A0.add(a)
		if 3 not in R:continue
		for(V,AL)in N((32,-32,1,-1),(R[0],R[-1],R[:,0],R[:,-1])):
			if(AL==3).all():
				c=D(R[1,0])
				if c not in O|Y:c=T((D(A)for A in R.ravel()if A in O|Y),J)
				if c is J:continue
				j=1
				while a+j*V in X and c in X[a+j*V]and 3 not in X[a+j*V]:j+=1
				i[a]=c,V,j,X[a+(j-1)*V][1,1]==13
	AM=C(i)-{A+B*C for(A,(D,B,C,E))in i.items()};d=[]
	for S in Q(AM):
		A1=S;k=[]
		while S in i:
			if B(k)>=B(i):return
			L,V,A2,A3=i[S];k.append((L,V,A2));S+=A2*V
		A4={S}if S in A0 else C()
		for e in E(21):A4.update({A+B for A in A4 for B in(-1,1,32,-32)if A+B in A0})
		d.append((A1,k,A3,[A-S for A in A4]))
	if not d or not h:return
	b=W(O)+W(Y);A5={1:-32,-32:-1,-1:32,32:1};AN=[[(b.index(A)if A in O else-1,b.index(A,B(O))if A in Y else-1,C)for(A,D,C)in C]for(A,C,A,A)in d]
	@AJ(J)
	def AO(i,lens):
		A,I,K,M=d[i];C=0;F=0
		for((G,D,G),(L,O))in N(I,lens):
			F=(F+O)%4
			for G in E(F):D=A5[D]
			if L<1:return 0,J
			for G in E(L):
				if A not in X and not K and Y and B(I)==1:A+=D;continue
				if A not in X or 1<<A&(C|p):return 0,J
				C|=1<<A;A+=D
		for H in M:
			if A+H not in X or 1<<A+H&(C|p):return 0,J
			C|=1<<A+H
		return C,A-D if K else J
	u={A:0 for A in h};AA=W(h)
	for S in AA:
		for q in(S+1,S-1,S+32,S-32):
			if q in X and q not in u and not p&1<<q:u[q]=u[S]+1;AA.append(q)
	r=J
	if Y:
		A1,AB,A3,s=I(d,key=lambda cc:B(cc[1]));A6=[]
		def AC(j,p,rot,occ,acc):
			C,K,F=AB[j]
			for G in E(4 if C in Y else 1):
				D=K
				for L in E((rot+G)%4):D=A5[D]
				H=occ
				for I in E(1,22 if C in O else F+1):
					A=p+(I-1)*D
					if A not in X or 1<<A&H:break
					H|=1<<A
					if C not in O and I!=F:continue
					J=acc+[(C,I-F,G)]
					if j+1<B(AB):AC(j+1,A+D,rot+G,H,J)
					elif A in h:A6.append(J)
		if A3:AC(0,A1,0,p,[])
		if A6:AD=F(A6,key=lambda pose:P(K(A)+B for(C,A,B)in pose));r={b.index(A):B for(A,B,C)in AD if A in O};r.update({b.index(A,B(O)):C for(A,D,C)in AD if A in Y})
	def AP(state):
		A=state
		for(M,N)in A9.items():
			for(Q,R)in H(N):
				if A[b.index(R)]>1 and(A[b.index(M)]+Q)%4!=0:return
		E=0;C=[]
		for(F,(I,S,I,I))in H(d):
			D,L=AO(F,G((D+(A[B]if B>=0 else 0),0 if C==-1 else A[C])for(B,C,D)in AN[F]))
			if not D or E&D:return
			E|=D
			if L is not J:C.append(L)
		if r and U(A not in h for A in C):return 1+P(K(A[C]-D)if C<B(O)else(D-A[C])%4 for(C,D)in r.items())
		return P(u.get(A,100)for A in C)
	AE=(0,)*B(b);v={AE:0};A7=[(0,0,AE,[])]
	while A7:
		s,Z,l,AQ=heappop(A7)
		if v[l]!=Z:continue
		if B(v)>200000:return
		for(e,L)in H(b):
			w=e>=B(O)
			for AF in[1]if w else[1,0]:
				AG=1
				if w:
					for(s,k,s,s)in d:
						for(AH,(c,V,A2))in H(k):
							if AH and L==c:
								for s in E((l[e]+1)%4):V=A5[V]
								if V==-k[AH-1][1]:AG=2
				x=l[:e]+((l[e]+AG)%4 if w else l[e]+2*AF-1,)+l[e+1:]
				if v.get(x,999)<=Z+1:continue
				A8=AP(x)
				if A8 is J:continue
				AI=AQ+[Y[L]if w else O[L][AF]]
				if not A8:
					for R in AI:yield R
					return
				v[x]=Z+1;AK(A7,(Z+1+(4 if r else 2)*A8,Z+1,x,AI))
import numpy as A
def s(g):
	from itertools import product as h;Q=g[:63:3,:63:3];a=D((Q==10).sum(1).argmax())if(Q==10).sum(1).max()>5 else J;b=D((Q==10).sum(0).argmax())if(Q==10).sum(0).max()>5 else J;v=C(O(G,A.argwhere(Q==11).tolist()));W=C(O(G,A.argwhere(Q==5).tolist()));Y=[]
	while W:
		R=[W.pop()]
		for(U,V)in R:
			for L in E(U-1,U+2):
				for M in E(V-1,V+2):
					if(L,M)in W:W.remove((L,M));R.append((L,M))
		Y.append(R)
	i=400;c=J
	def j(arr,p):
		if p is not J:
			A=arr[3*p+1,1:63:3]
			if 9 in A or 0 in A:return E(21)
		return[p]
	for(U,V)in h(j(g,a),j(g.T,b)):
		def k(r,c,y=U,x=V):return K(r-y)if y is not J else r,K(c-x)if x is not J else c
		Z={k(*A)for A in v}
		if B(Z)>P(O(B,Y)):continue
		l=[]
		for(d,S,m)in[(0,a,U),(1,b,V)]:
			if S is not J:l.append(([(S,A)if not d else(A,S)for A in E(21)if(Q[S,A]if not d else Q[A,S])==10],(m-S,0)if not d else(0,m-S)))
		n=[]
		for R in Y:
			o=[];p,q=N(*R)
			for L in E(-F(p),21-I(p)):
				for M in E(-F(q),21-I(q)):
					e={k(A+L,B+M)for(A,B)in R}&Z
					if e and B(e)+P(O(B,Y))-B(R)>=B(Z):o.append((e,R,(L,M)))
			n.append(o)
		for r in h(*n):
			if Z-C().union(*(A[0]for A in r)):continue
			s=l+[(A,B)for(C,A,B)in r];t=P(K(A)+K(B)for(C,(A,B))in s)
			if t<i:i=t;c=s
	if not c:return
	for(w,(f,(L,M)))in H(c):
		u=10 if w<D(a is not J)+D(b is not J)else 5
		if not L and not M:continue
		if not X(g[3*A+1,3*B+1]==0 and g[3*A,3*B]==u for(A,B)in f):x,y=T(((A,B)for(A,B)in f if g[3*A,3*B]==u),f[0]);g=yield(3*y+1,3*x+1)
		for z in[2 if L>0 else 1]*K(L)+[4 if M>0 else 3]*K(M):g=yield z
import numpy as A
def v(g):
	g=g[:63];O=[]
	for(z,AC)in H((g==14,g==11,(g==12)|(g==13),g==4)):
		for A0 in Y(AC,M):
			R,S=A.min(A0,axis=0);e,h=A.ptp(A0,axis=0)+1
			if z==3:R+=1;S+=1;e-=2;h-=2
			if F(e,h)<3:continue
			O.append((z,D(R),D(S),D(e),D(h)))
	from functools import lru_cache as AD;from heapq import heappop,heappush as AE;from itertools import permutations as AF;q,r=O[0][1]%3,O[0][2]%3
	def p(y,x):return(y-q)//3*32+(x-r)//3
	def AG(p):return p%32*3+r+1,p//32*3+q+1
	A1={};V=[]
	for(i,R,S,e,h)in O:
		A2=G(A*32+B for A in E(e//3)for B in E(h//3)if e<9 or A==1 or B==1);a=p(R,S)
		if i==3:A1.setdefault(A2,[]).append(a)
		else:V.append((i,a,A2))
	Z=[A for(A,(B,C,D))in H(V)if B==0];j=[A for(A,(B,C,D))in H(V)if B==1];k=[A for(A,(B,C,D))in H(V)if B==2];l=T(A for A in Z if 0 in g[O[A][1]:O[A][1]+O[A][3],O[A][2]:O[A][2]+O[A][4]]);s=C();A3=C()
	for R in E(q,61,3):
		for S in E(r,61,3):
			A4=g[R:R+3,S:S+3]
			if 2 not in A4:
				s.add(p(R,S))
				if 15 not in A4:A3.add(p(R,S))
	A5=-32,32,-1,1;I=[];Q=[]
	for(i,a,m)in V:I.append({A:P(1<<A+B for B in m)for A in s if X(A+B in s for B in m)});Q.append({A for A in I[-1]if X(A+B in A3 for B in m)})
	A6={}
	for(f,(i,a,m))in H(V):
		if i!=2:A6.setdefault(m,[]).append(f)
	def AH(pos,i,d):
		A=pos;C=A[i]+d
		if C not in Q[i]:return
		D=W(A)
		for(B,E)in H(A):
			if B==i:continue
			if I[i][C]&I[B][E]:
				F=AI(A,B,d)
				if F==E:return
				D[B]=F;break
		else:D[i]=C
		return G(D)
	def AI(pos,i,d):A=P(I[A][B]for(A,B)in H(pos)if A!=i);return A7(i,pos[i],d,A)
	def A7(i,p,d,occ):
		B=p
		for C in E(1,22):
			A=p+d*C
			if A not in I[i]or I[i][A]&occ:break
			if A in Q[i]:
				B=A
				if C>=5:break
		return B
	A8=12 in g
	def A9(pos,i,t):
		C=pos
		for G in k:
			if(t+D(A8)*2)%6:continue
			F=(-1 if B(V[G][2])==1 else 32)if A8 else-32 if V[G][1]//32>10 else 32;A=C[i]
			for H in E(1,4):
				if I[i][A]&I[G].get(C[G]+F*H,0):
					if A+F not in I[i]:break
					A+=F
			while A not in Q[i]and A+F in I[i]:A+=F
			if A in Q[i]and A!=C[i]:C=C[:i]+(A,)+C[i+1:]
		return C
	def u(p,q):return K((p>>5)-(q>>5))+K(p%32-q%32)
	@AD(J)
	def AJ(i,goal):
		F={}
		for A in Q[i]:
			for C in A5:
				if i in Z and A+C in Q[i]:F.setdefault(A+C,[]).append(A)
				B=A7(i,A,C,0)
				if B!=A and(i not in Z or A+C not in Q[i]or U(A+B*C not in Q[i]for B in E(1,6))):F.setdefault(B,[]).append(A)
		D={goal:0};G=[goal]
		for A in G:
			for B in F.get(A,[]):
				if B not in D:D[B]=D[A]+1;G.append(B)
		return D
	def t(pos,active,t,ids,cap=100000,only=J,aim=J):
		L=active;C=pos;X=[(A,A1[B])for(B,A)in A6.items()if A[0]in ids]
		def R(pos):
			A=pos
			if aim:return aim(A)
			B=0
			for(C,D)in X:B+=F(P(AJ(B,C).get(A[B],40)+u(A[B],C)*.15 for(B,C)in N(C,B))for B in AF(D))
			return B
		S=C,L,t;E={S:0};M=[(0,0,S,[])]
		while M:
			c,T,O,U=heappop(M)
			if E[O]!=T:continue
			if B(E)>cap:return
			C,L,t=O
			if R(C)==0:return U,O
			for G in Z if only is J else[only]:
				V=D(G!=L)
				for(Y,a)in H(A5,1):
					A=AH(C,G,a)
					if A is J:continue
					W=(t+1)%6 if k else 0
					if k:
						for b in Z+j:A=A9(A,b,W)
						if P(I[A][B].bit_count()for(A,B)in H(A))!=P(I[A][B]for(A,B)in H(A)).bit_count():continue
					Q=A,G,W;K=T+V+1
					if E.get(Q,999)<=K:continue
					E[Q]=K;AE(M,(K+3*R(A),K,Q,U+([AG(C[G])]if V else[])+[Y]))
	L=G(A for(B,A,C)in V);n=0;v=[]
	if k and j and B(Z)>1:
		o=j[0];c=F(k,key=lambda j:L[j]);w=[]
		for a in Q[c]:
			if not I[c][a]&I[o][L[o]]:
				AK=L[:c]+(a,)+L[c+1:]
				if A9(AK,o,0)[o]>L[o]:w.append(a)
		if not w:return
		def AA(z):return F(u(z,A)for A in w)
		for AL in E(4):
			AB=AA(L[c])
			if not AB:break
			d=[]
			for f in Z:
				b=t(L,l,n,[],cap=5000,only=f,aim=lambda state,i=f,original=AB:0 if AA(state[c])<original else u(state[i],state[c])+1)
				if b:d.append(b)
			if not d:return
			x,(L,l,n)=F(d,key=lambda sol:B(sol[0]));v+=x
		d=[]
		for f in Z:
			b=t(L,l,n,j,cap=5000,only=f)
			if b:d.append(b)
		if d:x,(L,l,n)=F(d,key=lambda sol:B(sol[0]));v+=x
		for y in v:yield y
	b=t(L,l,n,Z+j)
	if b:
		for y in b[0]:yield y
import numpy as A
def w(g):
	from itertools import permutations as i;S=J;X=C();M={};W={};P={};a={C:A for(A,B)in H(Y(A.where(A.isin(g,[8,11,15]),g,0),V))for C in B}
	for G in E(4,62,6):
		for K in E(4,62,6):
			N=g[G-2:G+3,K-2:K+3]
			if 0 in N:continue
			L=G,K;X.add(L);Q=g[L]
			if(N==14).sum()==24:S=L
			if Q==9:j=L
			if(N==9).sum()==24:k=L
			if Q in(8,11,15)and(N==Q).sum()>=9:
				if(N==Q).sum()>18:W[L]=a[L]
				else:M[L]=D(Q),a[L]
			if g[G-3,K-3]==15 and g[G+3,K+3]==15 and Q==5:P[L]=a[G-3,K-3]
	b=C()
	if S:
		c=[S]
		for(G,K)in c:
			if(G,K)in X-b:b.add((G,K));c.extend([(G+6,K),(G-6,K),(G,K+6),(G,K-6)])
	l=[A for(A,(B,C))in M.items()if B!=11 and(B==8 or A not in b)]
	def m(target,prior):
		J=prior;Q=[(k,S,f(),R,[])];V=C();j=I(O(B,J),default=0)
		for((Y,a),K,b,c,d)in Q:
			D=B(c);L={A[F(D,B(A))-1]for A in J}if D else C();e={A[F(D,B(A)-1)]for A in J}
			for(l,(m,n))in H([(-6,0),(6,0),(0,-6),(0,6)],1):
				def g(pos,dr=m,dc=n,on=b,held=L):
					B=pos
					if not B:return
					A=B[0]+dr,B[1]+dc
					if A not in X or A in W and not(W[A]in on or U(M[B][1]==W[A]for B in held if B in M)):return B
					return A
				A=g((Y,a));E=g(K)
				if A in P and U(M.get(B)==(15,P[A])for B in(e|{E})-(L|{K})):A=T(B for B in P if B!=A and P[B]==P[A])
				G=b
				for N in(e|{A,E})-(L|{(Y,a),K}):
					if N in M and M[N][0]==11:G=G^{M[N][1]}
				h=c+Z(l)
				if A==target:return h,d+[A]
				i=A,E,G,F(D+1,j)
				if i not in V:V.add(i);Q.append((A,E,G,h,d+[A]))
	for n in i(l):
		d=[];e=[]
		for o in(*n,j):
			h=m(o,d)
			if not h:break
			p,q=h;d.append(q);e.append(p)
		else:
			for N in t.join(e):yield D(N)
			return
import numpy as A
def x(g):
	W,Y=A.argwhere(g==10)[0];F=T(A for A in E(1,10)if g[W+A,Y]!=10);I=g[W%F:63:F,Y%F:63:F].copy()
	for(i,j)in A.argwhere(g==8):I[(i-W%F)//F,(j-Y%F)//F]=8
	L=G(Q(O(G,A.argwhere(I==10)),key=lambda p:p[1]));P=C(O(G,A.argwhere(A.isin(I,[5,10,8]))))
	def c(p):return D(p[1]*F+Y%F+F//2),D(p[0]*F+W%F+F//2)
	K={A for A in P if I[A]!=8 and g[c(A)[::-1]]==9};e=[(-1,0),(1,0),(0,-1),(0,1)];k={g[2,0],g[2,-1]};S={};M={}
	for J in A.ndindex(I.shape):
		d=I[J]
		if d not in k|{5,8,10}:P.add(J);(M if U(I[B,A]==d for(B,A)in[(J[0],J[1]+A)for A in[-1,1]]if 0<=A<I.shape[1])else S)[J]=d
	l=A.asarray((yield 4));m=D(A.argwhere(l==10)[:,1].min()<A.argwhere(g==10)[:,1].min());yield 3
	def a(blocked):
		E=blocked;F=[(L,R,C())];J=C()
		for(K,N,V)in F:
			W={A for A in M if M[A]not in{S.get(A)for A in C(K)|E}}
			for(O,(X,Q))in H(e,1):
				A=G(D if(D:=(A+X,B+(Q if C==m else-Q)))in P and D not in E and D not in W else(A,B)for(C,(A,B))in H(K))
				if A in J or U(I[A]==8 for A in A):continue
				T=V|C(A)
				if B(C(A))==1:return N+Z(O),T
				J.add(A);F.append((A,N+Z(O),T))
	def f(p):
		B=[(p,R)];D=C(L)|K
		for((E,F),G)in B:
			yield((E,F),G)
			for(J,(N,O))in H(e,1):
				A=E+N,F+O
				if A in P-D and A not in S and(A not in M or M[A]in[S.get(A)for A in L])and I[A]!=8:B.append((A,G+Z(J)));D.add(A)
	def h(p,q,route):
		yield c(p)
		for A in route:yield D(A)
		yield c(L[0]);K.remove(p);K.add(q)
	if M and K:
		while not X(A in S for A in L):
			L=G((A-1,B)for(A,B)in L)
			if U(A not in P or I[A]==8 for A in L):return
			yield 1
	if B(K)==1:
		J=T(z(K))
		for(V,b)in f(J):
			if a({V}):
				if b:yield from h(J,V,b)
				break
	if not a(K):
		N=a(C())
		if not N:return
		for J in Q(K&N[1]):
			for(V,b)in f(J):
				if V not in N[1]:yield from h(J,V,b);break
	N=a(K)
	if N:
		for n in N[0]:yield D(n)
import numpy as A
def A0(g):
	from heapq import heappop as i,heappush as j;J=g[3:13,3:13];k={D(g[4,A]):(A,4)for A in E(20,63)if g[4,A]not in(3,4)};U={};L,M=A.indices(J.shape)
	for V in E(4):
		for(N,O)in H([L<5,M>=L,(L<3)&(M>=3)&(M<=6)]):
			if N==2 and g[21,32]==5:continue
			U[2*V+(N==1),N==2]=A.rot90(O,-V)
	def W(m):return D.from_bytes(A.packbits(m),'big')
	Y={D(A):W(J==A)for A in A.unique(J)};P=[(0,0,-1,-1,[])];Z=C()
	while P:
		l,I,Q,a,b=i(P);c=I,Q,a
		if c in Z:continue
		Z.add(c)
		if X(not B&~I for(A,B)in Y.items()if A):
			G=0;d=15
			for(e,B,R)in b[::-1]:
				if d!=B:yield k[B]
				d=B
				while e!=G:f=(e-G)%8<=4;yield D(('42233114'if f else'33114422')[G]);G=(G+(1 if f else-1))%8
				yield[(32,21),(50,39),(32,56),(14,39)][G//2]if R else 5
			return
		for((S,R),O)in U.items():
			T=W(O)&~I
			if not T:continue
			for(B,m)in Y.items():
				if T&~m:continue
				h=K(S-Q);n=1+(F(h,8-h)+(B!=a)if Q>=0 else 0);j(P,(l+n,T|I,S,B,b+[(S,B,R)]))
import numpy as A
def A2(g):
	A6=[(-6,0),(6,0),(0,-6),(0,6)];n=0
	def R(p,k):A,B=A6[k-1];return p[0]+A,p[1]+B
	for Ae in E(60):
		AH=A.argwhere((g[1:-2,1:-2]==14)&(g[1:-2,:-3]==14)&(g[:-3,1:-2]==14)&(g[:-3,:-3]!=14))+1
		if not B(AH):return
		AI,AU=O(D,AH[0]%6);h=C();p=C();x=C();W=C();b=C();e=C();v=C();q=C()
		for i in E(AI,63,6):
			for H in E(AU,63,6):
				L=i,H;X=g[L]
				if X==9 and g[i+1,H+1]!=9:continue
				if X==9:q.add(L)
				if X in[0,7,15,12,14,8,9]and(g[I(i-2,0):i+4,I(H-2,0):H+4]==11).sum()>=6:
					if X not in[12,14,8,9]:e.add(L)
					b.add(L);W.add(L)
				elif X in[1,14,8,9]:h.add(L)
				elif X in[0,7,15]and(g[I(0,i-1):i+3,I(0,H-1):H+3]==15).sum()>=6:x.add(L)
				elif X==5 and(g[i:i+2,H:H+2]==5).all():W.add(L)
				if X in[8,14]:p.add(L)
				if X==8:v.add(L)
		c=p&b
		if q&b and not c and B(b-q)>=3:
			if B(b&q)<5:g=A.asarray((yield 1));continue
			AJ=F(p);AF=F(b&q);k=[(AF,G(Q(b-q)),AJ,[])];Y=C()
			for(S,Z,L,P)in k:
				if(S,Z,L)in Y:continue
				Y.add((S,Z,L))
				if L in Z and U(R(L,A)in q-b and R(R(L,A),A)in h for A in E(1,5)):break
				if L==AJ and R(L,2)==S and R(S,2)in Z:k.append((S,Z,R(S,2),P+[L[::-1],R(S,2)[::-1]]))
				for M in(1,2,3,4):
					o={}
					for A0 in Q(Z+(S,),key=lambda z:z[0]*A6[M-1][0]+z[1]*A6[M-1][1],reverse=V):X=R(A0,M);o[A0]=X if X in W and X not in o.values()else A0
					if U(A!=B for(A,B)in o.items()):k.append((o[S],G(Q(o[A]for A in Z)),o.get(L,L),P+[M]))
			else:return
			for N in P:g=A.asarray((yield N))
			continue
		if c and B(b)==1 and B({A for(A,B)in W})==1 and B(W)>3 and I(A for(B,A)in W)>=57 and not v:
			r=0;A9=T(z(c))[1];j=C();s=C();AA=C();AK=C()
			def AG(frame):B,C=O(D,A.argwhere(frame==12)[0]+1);return B,C
			def AV(frame,off,x,y=AI,board=AA,green=j,bs=s,pins=AK):
				F=frame
				for A in E(y,63,6):
					for B in E(x%6,63,6):
						C=F[A,B];D=A,B+off
						if C in(14,1)or C==9 and F[A+1,B+1]==9:
							board.add(D)
							if C==14:green.add(D)
							if C==9:bs.add(D)
						elif C in(7,15,0)and 15 in F[A:A+2,B:B+2]:pins.add(D)
			i,H=AG(g)
			for A0 in E(30):
				AV(g,r,H);AW=g;g=A.asarray((yield 4))
				if A.array_equal(g[2:],AW[2:]):break
				i,H=AG(g);r+=6;r+=A9-H;A9=H
			AX=H+r;j={A for A in j if A[0]!=i}|{(i,H+r)};AA={A for A in AA if A[0]!=i or A[1]>=H+r};h=AA;p=j;q=s;x=AK;W=C()
		if q:
			AL=bool(c and e)
			if AL:
				L=T(z(c))
				if L[0]==I(A for(A,B)in e)and L[1]<I(A for(B,A)in b-e if(B,A)!=L):g=A.asarray((yield 4));continue
			k=[(f(p-q),f(q),[])];Y=C();a=J
			for(j,s,P)in k:
				l=j,s
				if l in Y:continue
				Y.add(l)
				if B(Y)>100000:break
				for N in Q(j|s):
					for M in E(1,5):
						S=R(N,M);H=R(S,M)
						if S in s|j|x and H in h|W and H not in j|s:
							y=j if N in s else j-{N,S}|{H};AY=s-{N}|{H}if N in s else s
							if H in W or c and B(y)==1:
								if N in j and(not c or B(y)==1 and(H in h or H in b)or AL and N in c and H[1]==N[1]and(H in b-e and H[1]>F(A[1]for A in c)or H[0]>N[0]and N[1]==F(A for(B,A)in b-e)or H in b-e and N[0]==I(A for(A,B)in e))):a=P+[N[::-1],H[::-1]];break
							else:k.append((y,AY,P+[N[::-1],H[::-1]]))
					if a:break
				if a:break
			if not a:
				if not c:return
				L=T(z(c))
				for M in(n,2,4,1,3):
					if M and R(L,M)in W and(not n or M-1^1!=n-1):n=M;g=A.asarray((yield M));break
				else:return
				continue
			if a[-1][::-1]in h and W:
				for N in a:yield N
				return
			if not W:
				for A7 in E(0,B(a),2):
					N,S=a[A7:A7+2]
					for Af in E(16):
						if F(N[0],S[0])-r<2:M=3
						elif I(N[0],S[0])-r>61 or N[1]==i and H+r!=AX:M=4
						else:break
						g=A.asarray((yield M));i,H=AG(g);r+=A9-H+(6 if M==4 else-6);A9=H
					for(AZ,Aa)in(N,S):g=A.asarray((yield(AZ-r,Aa)))
				return
			for N in a[:-2]:g=A.asarray((yield N))
			AB=[(A,[])for A in b-e-c];Y=C()
			for(L,P)in AB:
				if L[::-1]==a[-1]:
					for N in P+a[-2:]:g=A.asarray((yield N))
					break
				for M in E(1,5):
					d=R(L,M)
					if d in W-Y:Y.add(d);AB.append((d,P+[M]))
			else:return
			n=0;continue
		if v and e:
			for AC in Q(p-v,reverse=V):
				for AF in Q(p-v-{AC}):
					AM=[A for A in b-e if U(R(A,B)in W for B in E(1,5))]
					if not AM:return
					k=[(AF,I(AM,key=lambda p:p[1]),G(Q(e)),[])];Y=C()
					for(L,w,t,P)in k:
						l=L,w,t
						if l in Y:continue
						Y.add(l)
						if B(Y)>160000:break
						for M in E(1,5):
							d=R(L,M);u=R(d,M)
							if d==AC and(L[0]*2-d[0],L[1]*2-d[1])in h|{w}:
								for N in P+[d[::-1],(L[1]*2-d[1],L[0]*2-d[0])]:yield N
								return
							if d==AC and(u in h or u==w):
								for N in P+[L[::-1],u[::-1]]:yield N
								return
							if(d in x or d in t or d in v)and(u in h-v-{AC}or u==w):k.append((u,w,t,P+[L[::-1],u[::-1]]))
							if L!=w and not U(R(R(L,A),A)in W for A in E(1,5)):continue
							o={}
							for A0 in Q(t+(w,),key=lambda z:z[0]*A6[M-1][0]+z[1]*A6[M-1][1],reverse=V):X=R(A0,M);o[A0]=X if X in W and X not in o.values()else A0
							if U(A!=B for(A,B)in o.items()):k.append((o[w]if L==w else L,o[w],G(Q(o[A]for A in t)),P+[M]))
			return
		if v:
			j=f(p-v);k=[(j,f(v),f(b),[])];Y=C();a=J
			for(A1,A2,Z,P)in k:
				l=A1,A2,Z
				if l in Y:continue
				if B(Y)>5000:break
				Y.add(l);AD=A2|A1
				if(B(A1)==1 and B(j)>1 and(not Z or I(A for(B,A)in W)<56 or B(p)>3)and not AD&Z)and I(A for(B,A)in h)<57 and not U(A>=58 for(A,B)in W):a=(),P;break
				Ab=I((F(A[1],B[1])for A in A1 for B in A2 if K(A[0]-B[0])+K(A[1]-B[1])==6),default=-1);AN=B(A1),-Ab,B(P)
				if a is J or AN<a[0]:a=AN,P
				for N in Q(AD):
					for M in E(1,5):
						S=R(N,M);H=R(S,M)
						if S in AD|x and H in h|Z and H not in AD:
							if N in A2:AO=A2-{N}|{H};AP=A1
							else:AO=A2;AP=A1-{N,S}|{H}
							k.append((AP,AO,Z,P+[N[::-1],H[::-1]]))
				for M in(4,1,2,3):
					A4={A:d if(d:=R(A,M))in W-Z else A for A in Z};A8=f(A4.values())
					if A8!=Z:k.append((f(A4.get(A,A)for A in A1),f(A4.get(A,A)for A in A2),A8,P+[M]))
			if not a[1]:return
			Ac=g==10
			for N in a[1]:
				g=A.asarray((yield N))
				if A.count_nonzero((g==10)!=Ac)>210:break
			continue
		if e and not c:
			A5=[(f(p),f(b),f(e),[])];Y=C()
			for(m,Z,t,P)in A5:
				if B(Y)>80000:return
				l=m,Z,t
				if l in Y:continue
				Y.add(l)
				if B(m)==1 and(m&Z or b==e)and P:break
				for N in Q(m):
					for M in E(1,5):
						S=R(N,M);H=R(S,M)
						if S in m|x|t and H in h|Z and H not in m|t:A5.append((m-{N,S}|{H},Z,t,P+[N[::-1],H[::-1]]))
				if m&Z:continue
				for M in E(1,5):
					A4={A:d if(d:=R(A,M))in W-Z else A for A in Z};A8=f(A4.values())
					if A8!=Z:A5.append((m,A8,f(A4[A]for A in t),P+[M]))
			else:return
			for N in P:g=A.asarray((yield N))
			n=0;continue
		def AQ(p,rails=W):
			B=[(p,[])];C={p}
			for(D,F)in B:
				yield(D,F)
				for G in E(1,5):
					A=R(D,G)
					if A in rails-C:C.add(A);B.append((A,F+[G]))
		A3={}
		for L in Q(b):
			for(X,P)in AQ(L):
				if X not in A3 or B(P)<B(A3[X]):A3[X]=P
		Ad={B for A in c for(B,C)in AQ(A)};AB=[(A,S,H)for A in Q(h|c)for B in E(1,5)if(S:=R(A,B))in h|x and((H:=R(S,B))in h or H in A3)];A5=[(f(p),[])];Y=C();a=J
		for(m,P)in A5:
			if B(Y)>50000:break
			for(N,S,H)in AB:
				if not P and H in Ad or c and N in c and H in A3 and not n and S in x or N not in m or S not in m|x or H in m or not P and c and N not in c:continue
				y=m-{N,S}|{H};AE=P+[N[::-1],H[::-1]]
				if H in A3 or B(y)==1:
					AR=A3.get(H,[]);l=B(y),B(AE)+B(AR)
					if a is J or a[0]>l:a=l,AE[:-2]+AR+AE[-2:]
				elif y not in Y:Y.add(y);A5.append((y,AE))
		if a:
			for N in a[1]:g=A.asarray((yield N))
			n=0
		elif c:
			L=T(z(c))
			if e and B(p)==1:
				AS=[(L,())];AT={L}
				for(X,P)in AS:
					if(X[1]>57 or X[0]>57)and P:
						M=P[0]
						if R(L,M)in e:M=T((A for A in(3,4,2,1)if R(R(L,M),A)in W-b and R(L,A)not in W),M)
						n=M;g=A.asarray((yield M));break
					for A7 in(4,2,1,3):
						u=R(X,A7)
						if u in W-AT:AT.add(u);AS.append((u,P+(A7,)))
				else:return
				continue
			for M in(n,1,2,3,4):
				if M and R(L,M)in W and(not n or M-1^1!=n-1):n=M;g=A.asarray((yield M));break
			else:return
		else:return
import numpy as A
def A3(g):
	from functools import lru_cache as t;from heapq import heappop as u,heappush as v;W={}
	for(P,Q)in[(50,11),(0,0),(11,0),(22,0)]:
		if g[P,Q]!=3:continue
		m=g[P+1:P+9:3,Q+1:Q+9:3]
		for h in(6,11,15):
			if h in m:W[h]=[(D(25+5*B),D(50+5*A))for(A,B)in A.argwhere(m==h)]
	R=g[:47,:61].copy();R[:32,:10]=A.where(R[:32,:10]==3,5,R[:32,:10]);n=[]
	for(N,L)in A.argwhere((R==11)|(R==9)|(R==10)):
		N,L=D(N),D(L);S=R[N:N+4,L:L+4]
		if S.shape!=(4,4):continue
		if(S==10).all():d=N,L
		if(S==9).sum()==8 and(S==10).sum()==8:w=N,L;x=T(A for(A,B)in H([S[0],S[-1],S[:,0],S[:,-1]],1)if(B==9).all())
		if L>10 and(S[::3,::3]==11).all():n.append((N,L))
	e={}
	for(N,L)in A.argwhere(R==6):
		if N>=46 or L>=60:continue
		Z=R[N+1,L+1]
		if Z in[12,13]and(R[N:N+4,L:L+4]==6).sum()==12:e[D(Z)]=D(N),D(L)
	o=[(-1,0),(1,0),(0,-1),(0,1)]
	@t(J)
	def p(y,x,n,doors):
		B=doors
		if y<0 or x<0 or y+n>47 or x+n>61:return M
		A=R[y:y+n,x:x+n];return not(5 in A or 4 in A or 6 in A and U(K(y-C)<4 and K(x-D)<4 and A in B for(A,(C,D))in e.items())or U(B in A for B in B))
	i=[(0,0,w,4,x,G(e),0,[])];q=C();j=0
	while i:
		y,_,(P,Q),O,k,X,f,r=u(i)
		if P in E(d[0],d[0]+5-O)and Q in E(d[1],d[1]+5-O):
			for(z,Y)in H(r):
				A0=yield Y
				if not z and A.array_equal(g,A0):yield Y
			return
		s=P,Q,O,k,X,f
		if s in q:continue
		q.add(s)
		def a(seq,r=P,c=Q,size=O,face=k,locked=X,idx=f,cost=y,path=r):nonlocal j;j+=1;v(i,(cost+B(seq),j,(r,c),size,face,locked,idx,path+seq))
		for(Y,(b,l))in H(o,1):
			N,L=P+O*b,Q+O*l
			if p(N,L,O,X):a([Y],N,L,face=Y)
			else:a([Y],face=Y)
		if 15 in W:
			N=P;L=Q
			if p(N,L,6-O,X):a(W[15],N,L,size=6-O)
		if 11 in W:
			c=[(A,B)for(A,B)in n if(O==2)==(R[A+1,B+1]==15)]
			if c:c.sort(reverse=V);N,L=c[f%B(c)];a(W[11],N+(O==2),L+(O==2),idx=(f+1)%B(c))
		if 6 in W and(O==2 or 15 not in W or 4 not in R):
			b,l=o[k-1]
			for Z in X:
				N,L=e[Z]
				if b*(N-P)+l*(L-Q)>0 and(K(L+2-Q-O//2)<=2-O//2 if b else K(N+2-P-O//2)<=2-O//2):
					if 5 in(R[F(N+2,P+O//2):I(N+2,P+O//2)+1,Q+O//2]if b else R[P+O//2,F(L+2,Q+O//2):I(L+2,Q+O//2)+1]):continue
					if U(A in R[F(N+2,P+O//2):I(N+2,P+O//2)+1,F(L+2,Q+O//2):I(L+2,Q+O//2)+1]for A in X if A!=Z):continue
					a(W[6],locked=G(A for A in X if A!=Z))
import numpy as A
def A4(g):
	A4,u,A5,q=2,5,M,0
	def A0(g):E=g[:60:4,::4];B=g[1:60:4,1::4];F=G(O(D,A.argwhere(B==14)[0]));H={(D(A),D(C)):D(B[A,C])for(A,C)in A.argwhere(((E==4)|(E==3))&(B==9))};I=[(D(A),D(B))for(A,B)in A.argwhere((E==0)&(B==9))];J=C(O(G,A.argwhere((B==12)|(E==5)&(B==9))));return F,H,I,J
	c=g[:60:4,::4];N={(D(A),D(B))for(A,B)in A.argwhere((c==9)|(c==2))};L={(D(A),D(B))for(A,B)in A.argwhere((c==2)&(g[:60:4,1::4]==1))}
	if L:
		if B({A for(B,A)in L})==1:L={(A,T(z(L))[1])for A in E(15)}
		N=L
	k=[(-1,0),(1,0),(0,-1),(0,1)];r=k
	def s(p,blocked,dy=0,dx=0):
		E=blocked;F=[(p,R)];G={p}
		for((B,C),H)in F:
			yield((B,C),H)
			for(K,(I,J))in[(k.index(A)+1,A)for A in r]:
				A=B+I,C+J;D=B+I+dy,C+J+dx
				if A not in l and D not in l and A not in L and A not in G and A not in E and D not in E and X(0<=A<15 and 0<=B<16 for(A,B)in[A,D]):F.append((A,H+Z(K)));G.add(A)
	l=C(O(G,A.argwhere(c==5)))
	if l and not L:A4,u,A5,q=2,5,V,3
	def A6():
		nonlocal r
		if 11 in g:return 5
		F=C(O(G,A.argwhere(g[1:60:4,1::4]==15)))
		for((I,J),E)in s(i,d.keys()|f|F):
			for(K,(L,M))in H(k,1):
				if(I+L,J+M)in F:
					if B(E)<2 and not h:r=r[2:]+r[:2]
					return D(E[0])if E else K
		return 2
	h=15 in g and L
	if h:u,q=0,0;N=L|{G(A)for A in A.argwhere(c==9)if A[0]>I(A for(A,B)in L)}
	elif 15 in g:
		N={(A,B)for(A,B)in N if 9 in g[4*A:4*A+4,4*B:4*B+4]and c[A,B]!=4}
		if 12 in g:q,u=4,0
		while V:
			i,d,_,f=A0(g)
			if 15 in g[1:60:4,1::4]:g=A.asarray((yield A6()));continue
			if f:break
			S=J
			for A7 in d.keys()-N:
				A8=d.keys()-{A7}|l;v=[(i,A7,M,R)];A9=C()
				for(W,a,m,Y)in v:
					if(W,a,m)in A9 or S and B(Y)>=B(S):continue
					A9.add((W,a,m))
					if a in N:S=Y+t;break
					if m:v.append((W,a,M,Y+t))
					for(n,(o,AA))in H(k,1):
						w=W[0]+o,W[1]+AA;x=(a[0]+o,a[1]+AA)if m else a
						if w==x and not m:v.append((W,a,V,Y+Z(n)+t))
						elif w not in A8 and x not in A8 and X(0<=A<15 and 0<=B<16 for(A,B)in[w,x]):v.append((w,x,m,Y+Z(n)))
			if not S:return
			for o in S:g=A.asarray((yield D(o)))
	A1=[]
	if L and not h:
		for AE in Q(A0(g)[3]):A2=C(y(s(AE,l)));AF={A for A in L if U((A[0]+B,A[1]+C)in A2 for(B,C)in k)};AG=P(c[A]==9 or c[A]==2 for A in A2);A1.append((A2,AF,AG))
	while V:
		i,d,AB,f=A0(g)
		if h and 15 not in g:h=M;N={G(A)for A in A.argwhere(c==9)}
		if B(A1)>1:AH=d.keys()|C(O(G,A.argwhere((g[:60:4,::4]==5)&(g[1:60:4,1::4]==9))));N=C().union(*(A for(C,A,D)in A1 if B(AH&(C|A))<D))
		if AB:
			e,b=AB[0];p=e-i[0];j=b-i[1]
			if(e,b)in N and not l or(e,b)in N and L:Y=R
			else:AI=[(B(A)+u*(C+j)if f and not L else B(A),A)for((D,C),A)in s(i,d.keys()|f,p,j)if(D+p,C+j)in N];Y=F(AI,default=(0,R))[1]
			g=A.asarray((yield D(Y[0])if Y else 5));continue
		A3=y(s(i,d.keys()|f));S=J
		for(e,b)in d:
			if h and 15 in g and b<F(A for(B,A)in L)or(e,b)in N or(e,b)in L:continue
			for(n,(p,j))in H(k,1):
				W=e-p,b-j
				if W not in A3:continue
				for((AJ,AK),Y)in s(W,d.keys()-{(e,b)}|f,p,j):
					a=AJ+p,AK+j
					if a not in N:continue
					AC=A3[W]+(R if A5 and A3[W].endswith(Z(n))else Z(n));AD=15*(q!=0 and q!=n)+B(AC)+B(Y)-A4*F((K(e-A)+K(b-B)for(A,B)in f),default=0)
					if not S or AD<S[0]:S=AD,AC
					break
		if not S:
			if h and 15 in g[1:60:4,1::4]:g=A.asarray((yield A6()))
			else:g=A.asarray((yield 3))
			continue
		for o in S[1]:g=A.asarray((yield D(o)))
		g=A.asarray((yield 5))
from itertools import permutations as A9
import numpy as A
def A5(g):
	f=4 if(g==6).sum()%16==0 else 3;b=2 if f==3 else 0;L=g[b:64-b:f,b:64-b:f];j=L.shape[1];w,AA=A.nonzero(L==6);x=w[0]>7;p=C(O(D,AA));y={D(A)for(B,A)in A.argwhere(L==12)if 0<A<j-1 and L[B,A-1]==L[B,A+1]==11 and L[B+(-1 if x else 1),A]==11};k=Q((D(A),D(C))for(A,C)in A.argwhere(L==12)if 0<A<B(L)-1 and L[A-1,C]==L[A+1,C]==11);A0=A.isin(L,[8,9,15,4]);Z=[];l=[]
	for N in Y(A0,M):
		if B(N)<2:continue
		S=F(A for(A,B)in N);R=F(A for(B,A)in N);m=I(A for(B,A)in N)-R+1
		if m==1:AB=S,R
		elif U(A!=S for(A,B)in N):l.append((S,R))
		else:Z.append((S,R,m,G(A-R for(B,A)in N if L[B,A]==4)))
	Z.sort(reverse=x);q=999;a={}
	if B(l)>1:
		S,R,m,(A1,)=Z[0];n=T(z(y));r=n-A1-1;AC=r+m+1;A2,AD=Q(A for(A,B)in k if B<n);o=T(A for(A,B)in k if B>n);a={(S,R):(D(w[0])+2,n-A1),AB:(A2+1,r-2)}
		for(P,A3)in l:a[P,A3]=(o,AC-1)if L[P,A3]==9 else((A2+AD)//2,r)
	else:
		def s(i,beams,cost,plan,last=J):
			R=beams;M=cost;H=last;nonlocal q,a;U=i,G(Q(R)),H if i<B(W)and H and K(W[i]-H[0])<2 else J
			if M>=q or u.get(U,999)<=M:return
			u[U]=M
			if i==B(t):
				if R==y:q=M;a=plan
				return
			S,N,O,V=t[i];P=W[i]
			for A in Q(E(D(L[4,0]==1),j+1-O),key=lambda a:K(a-N)):
				if H and K(H[0]-P)<=1 and F(A+O,H[2])>=I(A,H[1]):continue
				T=R-C(E(A,A+O))
				if T!=R:T|=({A-1,A+O}|{A+B for B in V})&C(E(j))
				s(i+1,T,M+K(N-A)+K(S-P)+(L[S,N]!=9 and(N!=A or S!=P)),{**plan,(S,N):(P,A)},(P,A,A+O))
		if k:
			c=k[0][0]-1;W=[c-2*A-2 for A in E(B(Z))]
			for d in Q(p):
				for t in A9(Z):u={};s(0,p-{d},0,{l[0]:(c,d)})
		else:
			t=Z;W=[A[0]for A in Z]
			if B(C(W))!=B(W):
				for v in E(B(W)-2,-1,-1):W[v]=F(W[v],W[v+1]-2)
			u={};s(0,p,0,{})
	A4=C(O(G,A.argwhere(L!=12)));e={}
	for N in Y(A0,M):
		P=F(A for(A,B)in N),F(A for(B,A)in N)
		if P in a and a[P]!=P:e[P]=N
	A5=V
	while e:
		for P in Q(e,key=lambda p:9 not in[L[A]for A in e[p]]):
			S,R=P;N=e[P];o=A4-C(N);A6=[(S,R,[])];A7={P}
			for(c,d,A8)in A6:
				if(c,d)==a[P]:break
				for(AE,(AF,AG))in H([(-1,0),(1,0),(0,-1),(0,1)],1):
					h,i=c+AF,d+AG
					if(h,i)not in A7 and X(0<=h+A-S<B(L)and 0<=i+C-R<j and(h+A-S,i+C-R)not in o for(A,C)in N):A6.append((h,i,A8+[AE]));A7.add((h,i))
			else:continue
			if not A5 or L[N[0]]!=9:yield(b+f*N[0][1]+1,b+f*N[0][0]+1)
			A5=M
			for AH in A8:yield AH
			A4=o|{(c+A-S,d+B-R)for(A,B)in N};del e[P];break
		else:return
	yield 5
import numpy as A
def A6(g):
	t=[10,6,15,11,12,8];Z,h=A.indices(g.shape)
	def v(g,header):
		E=header;G=[]
		for H in Y(A.where(A.isin(g,t)&(Z<10 if E else Z>=10),g,0),V):
			C,I=F(H);J=g[C,I]
			if E and C<2:continue
			G.append((t.index(J),C,I,D(B(H)**.5)))
		return G
	A1=[A for(A,B,C,D)in Q(v(g,V),key=lambda p:p[2])]
	while V:
		R=v(g,M);i=[(A.min(C,0)+A.max(C,0))//2 for C in Y(g==9,M)if B(C)>5];S=A1.copy()
		for(c,(U,L,C,N))in H(R):
			if U in S:
				for(d,(X,W))in H(i):
					if K(L+N//2-X)<=2 and K(C+N//2-W)<=2:S.remove(U);i.pop(d);R[c]=-1,L,C,N;break
		if not i:return
		if not S and 7 in g[:10]and 14 not in g[:10]:w=A.rint(A.argwhere(g[10:]==7).mean(0)+[10,0]).astype(D);x=i[0]-w;g=A.asarray((yield G(O(D,(w+A.rint(x*F(1,8/I(1,A.linalg.norm(x)))))[::-1]))));continue
		if not S or not R:return
		k=[];y=(g==7).sum()>=16
		for(U,L,C,N)in R:k.append(A.maximum(0,A.maximum(L-Z,Z-L-N+1))**2+A.maximum(0,A.maximum(C-h,h-C-N+1))**2<=64)
		A2=P(k)
		if 13 in g[:6]:
			S.sort();l=J
			for o in[7,14]:
				e=[(D(A+2),D(B))for(A,B)in A.argwhere(g==o)if 10<=A<62 and 2<=B<=61 and g[A+2,B-2]==g[A+2,B+2]==o]
				if B(e)<2:continue
				A4,a,j=F((A.hypot(B-D,C-E),(B,C),(D,E))for(B,C)in e for(D,E)in e if(B,C)<(D,E))
				if B(e)==2 and I(A for(A,*B)in R)>I(S):break
				L,C=a;X,W=j
				if o==7:l=(C+W)//2,(L+X)//2
				else:L,C=F(e,key=lambda a:a[1]);X,W=I(e,key=lambda a:a[1]);l=I(W-10,(C+W)//2),X
				break
			if l:g=A.asarray((yield l));continue
			if 13 in g[10:]:L,C=A.argwhere(g[10:]==13).mean(0)+[10,0];U,X,W,N=T(A for A in R if A[0]>=0);a=u((W+N//2+C)/2),u((X+N//2+L)/2);g=A.asarray((yield a));continue
		f=J
		for(c,(U,L,C,N))in H(R):
			if U<0 or U>I(S):continue
			L+=N//2;C+=N//2
			for d in E(c,B(R)):
				A3,X,W,A5=R[d]
				if A3!=U:continue
				b=c!=d
				if b and U>=I(S):continue
				z=k[c]&k[d]&(A2==1+b)&(Z>=11)&(Z<62)&(h>0)&(h<63)
				if not z.any():continue
				p=U+D(b);m=[(D+A//2,E+A//2)for(B,(C,D,E,A))in H(R)if B not in[c,d]and C==p];n=p==S[0]and(B(m)==0 or p==I(S))
				if not n and not m and not b:continue
				q=i if y and b or n or not m else m
				if 14 in g[:10]and 13 not in g[:6]and n:q=[q[0]]
				r=A.minimum.reduce([A.hypot(Z-B,h-C)for(B,C)in q]);s=r+A.where(z,0,1e4);a,j=O(D,A.unravel_index(s.argmin(),s.shape));A0=(100 if b else 0)+(40 if n else 0)-s[a,j]+U*(90 if y else-3)
				if not b and r[L,C]<=r[a,j]:continue
				if f is J or A0>f[0]:f=A0,(j,a)
		if not f and I(A for(A,*B)in R)>I(S):g=A.asarray((yield(2,12)));continue
		if not f:return
		g=A.asarray((yield f[1]))
import numpy as A
def A7(g):
	L=3;R=3;S=20;G=g[R::L,R::L][:S,:S];b=G[0,0];i=4 in G and b!=4;e=C()
	if i:
		if 0 in G:e.update(C(A.unique(G))-{b,0,4,8})
		for p in E(S):
			if 0 not in G:break
			g=A.asarray((yield 5));G=g[R::L,R::L][:S,:S]
		G=G.copy()
		for c in Y(G==4,M):
			f,h=c[0];g=A.asarray((yield(R+L*h,R+L*f)));Z=g[R::L,R::L][:S,:S]
			if 0 in Z:
				e.update(C(A.unique(Z))-{b,0,4,8})
				for t in E(10):
					g=A.asarray((yield 5));Z=g[R::L,R::L][:S,:S]
					if 0 not in Z:break
			j=(Z!=b)&(Z!=4)
			for(T,U)in c:G[T,U]=b
			G[j]=Z[j]
	V=[]
	for c in Y(A.where(G!=b,1,0),M):
		T,U=O(F,N(*c));a={(A-T,B-U)for(A,B)in c if G[A,B]==8};W={(A-T,B-U)for(A,B)in c if G[A,B]!=8}
		if not W:continue
		k=G[F((A+T,B+U)for(A,B)in W)];l=[]
		for m in E(1 if k in e else 4):q=I(A for(A,B)in a|W)+1;l.append((W,a));W,a=[{(B,q-A-1)for(A,B)in A}for A in(W,a)]
		V.append((k,T,U,l))
	V.sort(key=lambda p:D(p[0]))
	def n(plan,occupied,openpins,remain):
		T=remain;O=openpins;J=occupied;G=plan;nonlocal X
		if not O:
			if T:return
			L=[]
			for R in E(2):
				b=-F(A[R]for A in J);c=S-1-I(A[R]for A in J)
				if b>c:return
				L.append(I(b,F(c,Q(V[A][R+1]-B[R]for(A,B)in G.items())[B(G)//2])))
			U={}
			for(A,(M,N,W))in G.items():i,Y,Z,i=V[A];d=M+L[0]-Y;e=N+L[1]-Z;U[A]=[5]*W+[1 if d<0 else 2]*K(d)+[3 if e<0 else 4]*K(e)
			f=P(B(A)+D(C!=0 and bool(A))for(C,A)in U.items())
			if not X or f<X[0]:X=f,U,{A:{(A+B+L[0],C+D+L[1])for(A,C)in C.union(*V[A][3][E])}for(A,(B,D,E))in G.items()}
			return
		j,k=F(O)
		for A in T:
			for(W,(l,g))in H(V[A][3]):
				for(Y,Z)in g:
					M,N=j-Y,k-Z;a={(A+M,B+N)for(A,B)in g}
					if(a&J)-O:continue
					h={(A+M,B+N)for(A,B)in l}
					if h&J:continue
					n({**G,A:(M,N,W)},J|a|h,O^a,T-{A})
	X=J
	for(m,(W,a))in H(V[0][3]):n({0:(0,0,m)},W|a,a,C(E(1,B(V))))
	if not X:return
	o=C()
	for(d,(p,T,U,r))in H(V):
		if X[1][d]:
			if d or i:f,h=F((A,B)for(A,B)in r[0][0]if(T+A,U+B)not in o);yield(R+L*(U+h),R+L*(T+f))
			for s in X[1][d]:g=yield s
			o|=X[2][d]
import itertools as AP,numpy as A
def A8(g):
	R=T(B for B in E(32,44,2)if A.all(g[12:40:4,B]==0)or A.all(g[10:40:4,B]==0));a=14 in g[:,R+2:]
	def q(g):B=g[::2,:R:2];E=~A.isin(B,[0,3,4,5])&(g[1::2,:R:2]!=4);return B,G(O(D,A.argwhere(B==14)[0])),C(O(G,A.argwhere(E)))
	def A2(g):
		G={}
		for E in[8,9,6,15,11,2]:
			C,F=A.where(g[:,R+2:]==E)
			if E==9 and B(C)>50:C,F=C[C>32],F[C>32]
			if B(C)>=22 and(not a or E not in(9,2,8)):G[E]=D(F.mean())+R+2,D(C.mean())
		return G
	S,j,A3=q(g);r=G(O(D,A.argwhere(S==11)[0]))if not a else(-1,-1);f=C(O(G,A.argwhere((S==6)&(g[1::2,:R:2]==7)|(S==7)&(g[1::2,:R:2]==6))));k={};X={};A4=C();A5=10 in g[:,R:]and not a
	def A6(origin,target):
		B=origin;C=[(B,[])];D={B}
		for((E,F),G)in C:
			if(E,F)==target:return G
			for(I,(J,K))in H(A7):
				A=E+4*J,F+4*K
				if A in h and A not in D:D.add(A);C.append((A,G+[I]))
	A7=[(-1,0),(1,0),(0,-1),(0,1)]
	if A5 or a:
		AH=Q(Y(g[:62,:R]==8,M),key=B,reverse=V)
		def A8(cells):B=cells;return G(O(D,(A.min(B,0)+A.max(B,0)+1)//2))
		s=A8(AH[0]);h={(B,C)for B in E(2,61)for C in E(2,R-1)if(s[0]-B)%4==(s[1]-C)%4==0 and A.isin(g[B-1:B+1,C-1:C+1],[0,8,12]).all()}
	if A5:
		U=A2(g);AI=Q(A8(A)for A in Y(A.isin(g[:,R:],[9,10]),M)if B(A)==16);AJ=[(AI[A][1]+R,AI[A][0])for A in(1,3,0,2)];u=C(O(G,A.argwhere(S==12)));Z=F([A for A in h if g[A]!=12],key=lambda p:A.linalg.norm(A.array(p)-A.mean(W(u),0)*2));l=[Z,(I(A for(A,B)in h),Z[1]),(I(A for(A,B)in h),F(A for(B,A)in h))]
		def AK(t):return{(A+(t[0]-Z[0])//2,B+(t[1]-Z[1])//2)for(A,B)in u}
		k[0]=[AK(A)^AK(B)for(A,B)in N(l,l[1:]+l[:1])];X[0]=0
		for AQ in A6(s,Z):g=A.asarray((yield AJ[AQ]))
		g=A.asarray((yield U[8]))
	while V:
		U=A2(g)
		for(K,m)in U.items():
			if K in k or A5 and K==8:continue
			t=q(g)[2];n=[t]
			for _ in E(10 if K in[2,11]else 1):
				g=A.asarray((yield m));n.append(q(g)[2])
				if n[-1]==t:break
			if K not in[2,11]and n[-1]!=t:n.append(t);X[K]=1
			else:X[K]=0
			k[K]=[A^B for(A,B)in AP.pairwise(n)]
		S,j,A3=q(g)
		if a and 10 in g[46:50,48:54]:r=F(f)
		if a and j==r:
			AL=51,47;v=[6,8,11,9]
			for _ in E(v.index(9)):g=A.asarray((yield AL))
			g=A.asarray((yield U[6]));Z=A8(AH[1]);i=J
			for(u,A9)in[(s,Z),(Z,F(h))]:
				for w in A6(u,A9):
					if i!=w:
						if i is not J:g=A.asarray((yield(i^1)+1))
						g=A.asarray((yield w+1));i=w
					g=A.asarray((yield[(51,33),(51,41),(47,37),(55,37)][w]))
				g=A.asarray((yield(51,18)))
			if i is not J:g=A.asarray((yield(i^1)+1))
			g=A.asarray((yield U[6]))
			for _ in E((v.index(11)-v.index(9))%B(v)):g=A.asarray((yield AL))
			g=A.asarray((yield U[6]));S=g[::2,::2];AR=G(A.argwhere(S==11)[0]);AM=[(G(A.argwhere(S[:,:20]==14)[0]),[])];o=C()
			for((x,K),b)in AM:
				if(x,K)in o:continue
				o.add((x,K))
				if(x,K)==AR:
					for c in b:yield c
					return
				for(c,(AA,AB))in H(A7,1):
					d=x+AA,K+AB
					if 0<=d[0]<32 and 0<=d[1]<32 and S[d]in[2,8,11,12]:AM.append((d,b+[c]))
			return
		if j in A4:return
		A4.add(j);AC={G(X.values()):A3};AD=[(j,A3,[],G(X.values()))];o=C();p=[]
		for((L,P),AE,b,e)in AD:
			if((L,P),e)in o:continue
			o.add(((L,P),e))
			if(L,P)==r:p=b;break
			if not p and(L,P)not in A4|f and S[L,P]in[8,15,10]and 2 in S[I(0,L-1):L+2,I(0,P-1):P+2]and S[L,P]not in U and(2 in g[L*2:L*2+2,P*2:P*2+2]or a):p=b
			for(c,(AA,AB))in H(A7,1):
				d=L+AA,P+AB
				if d in AE:AD.append((d,AE,b+[c],e))
			for(y,(K,AN))in H(k.items()):
				if r in f and K==6:continue
				AF=AN[e[y]]
				if(AF or K==6 and(L,P)in f)and(L,P)not in AF:
					A0=e[:y]+((e[y]+1)%B(AN),)+e[y+1:];A9=T(z(f-{(L,P)}))if K==6 and(L,P)in f else(L,P)
					if A0 not in AC:AC[A0]=AE^AF
					AD.append((A9,AC[A0],b+[(K,)],A0))
		if not p:return
		for m in p:
			if A1(m,G):
				K=m[0]
				if K==0:AO=X[0];AG=[AJ[A]for A in A6(l[AO],l[(AO+1)%3])]
				else:AG=[U[K]]
				X[K]=(X[K]+1)%B(k[K])
			else:AG=[m]
			for c in AG:g=A.asarray((yield c))
			if A2(g)!=U:break
import numpy as A
def AA(g):
	while V:
		H=A.argwhere(g==9)[:,0].mean()<33;I=29 if H else 39;C=g[I%6:61:6,3:61:6];F,E=O(D,A.argwhere(C==9)[0])
		def J(dx,x=E,y=F,z=I,h=C):return((x+dx)*6+3,z)if h[y,x+dx]==15 else 4 if dx>0 else 3
		K=6*E+3,I+(6 if H else-6)
		if 7 in C:G=4
		elif E==0:
			if H or C[F-1,E]==15:G=K
			else:G=D(A.flatnonzero(C[0]==8)[0])*6+3,3
		elif H or E==7 and C[F,E+1]==5:
			if H and E==7:G=K if C[F,E+1]==5 else J(1)
			else:M=A.flatnonzero(C[:,0]==8);G=3,6*D(M[B(M)//2 if not H else 0])+I%6
		elif C[0,0]==5:
			if C[F,1]==5 and C[F-1,1]==14 and E==2:G=9,I-6
			elif C[F,E-1]==5 or C[F-2,1]==14:G=K
			else:G=J(-1)
		elif C[F-1,E]==14:N=D(A.flatnonzero(C[0]==15)[0]);G=4 if C[1,E+1]==15 else(N*6+3,3)
		elif C[F-1,E]==12:G=K if C[3,E]==14 else J(-1)
		elif C[F-1,E]==5 and E<5:L=A.argwhere(C==15);G=(6*D(L[0,1])+3,6*D(L[0,0])+3)if B(L)==1 else 4
		elif C[0,4]==14 and E==5:G=27,3
		elif E==5 and C[F+1,5]!=5 and(C[F-1,4]==15 or C[F,4]==15)and C[F+1,4]!=5:G=J(-1)
		elif E==4 and C[F+1,5]==5 and C[F,5]!=5 or E==8 or E in(5,6)and C[F+1,5]==5:G=J(1)
		else:G=K
		g=A.asarray((yield G))
def AB(g):
	S=M
	while V:
		Z=A.argwhere(g==9)[:,0].mean()<33;K=W(E(5 if Z else 3,63,6));H=g[K,3:61:6].copy();G,I=O(D,A.argwhere(H==9)[0]);H[G,I]=10;T=g[K,2:60:6]==12
		if I==9:S=V
		U=[(3,A)for A in K if g[A,3]==8]
		if not U:return
		f=U[B(U)//2];X=[(G,I,1 if Z else-1,[])];a=C();P=-100,[]
		for(G,I,L,b)in X:
			if(G,I,L)in a:continue
			a.add((G,I,L));c=100 if H[G,I]==7 else G if S else 50 if I==9 and L==1 else-G
			if c>P[0]:P=c,b
			for Q in(1,-1,0):
				F=I+Q
				if F==9 and(L<0 or 15 not in H[:,9])and not S:continue
				if not 0<=F<10 or H[G,F]not in(7,10,12):continue
				Y=L if Q else-L;d=[4 if Q>0 else 3 if Q else f];R=b+([(6*F+3,K[G])]if T[G,F]else[]);N=G
				while V:
					J=N+Y
					if H[N,F]==7 or not 0<=J<B(K)or H[J,F]==5:X.append((N,F,Y,R+d));break
					if H[J,F]==12:
						e=[(F*6+3,K[J])];X.append((N,F,Y,R+([]if T[J,F]else e)+d))
						if T[J,F]:R=R+e
					elif H[J,F]not in(10,7):break
					N=J
		if not P[1]:return
		g=A.asarray((yield P[1][0]))
def AC(g):
	if 8 in g[:,3]and 15 in g and 12 not in g:yield from AA(g);return
	n=M
	for N in E(1,9):
		if g[21,N*6+3]==g[21,N*6+1]==g[9,N*6+9]==15:g=A.asarray((yield(N*6+3,21)))
	if(g==8).sum()>100:yield from AB(g);return
	while V:
		P=A.argwhere(g==9)[:,0].mean()<33;L=W(E(59,28,-6)if P else E(3,40,6));U=g[L,3:61:6].copy();U[(U==12)&(g[L,2:60:6]==10)]=10;U[(U==15)&(g[L,1:59:6]==15)]=5;Y=T((A for(A,B)in H(U[-1])if B==9),J)
		if Y is J:return
		if g[L[-2],Y*6+1]==15 and(n or 7 in g[:62]and not P):
			n=V;o=A.argwhere(g[:62]==7);p=5 if not P else D(o[0,1]//6)if B(o)else Y;s=L[-2];c=6*Y+9
			if not P and 8 in g:l=33,3
			elif Y<p and(P or 12 not in g[30:55,51])and(P and(c<6*p or g[41,c]==12)or not P and g[39,c]==15 or not P and g[33,c]==15):l=(c,L[-1])if g[L[-1],c]==15 else 4
			else:l=6*Y+3,s
			g=A.asarray((yield l));continue
		d=[(B(L)-1,Y,[])];q=C();S=7,[]
		for(Q,R,a)in d:
			if(Q,R)in q:continue
			q.add((Q,R))
			if Q<S[0]:S=Q,a
			if Q==0:break
			for(t,j)in[(4,1),(3,-1),(0,0)]:
				N=R+j
				if not 0<=N<U.shape[1]:continue
				e=a.copy()
				if j:
					if U[Q,N]in(12,14):e.append((6*N+3,L[Q]))
					elif U[Q,N]not in(7,10):continue
					e.append(t)
				elif U[Q-1,N]in(12,14):e.append((6*N+3,L[Q-1]))
				else:continue
				b=Q-D(not j)
				while b>0 and U[b-1,N]in(7,10):b-=1
				if U[b,N]==7:S=-1,e;break
				if b>0 and U[b-1,N]==15 or b==0 and g[L[b],N*6+3]==12 and P:
					if not j:continue
					m=T((A for A in E(Q-1,b-1,-1)if g[L[A],N*6+3]==12 and U[A,N]==10),J)
					if m is J:continue
					e.insert(B(a),(6*N+3,L[m]));b=m+1
				d.append((b,N,e))
			if S[0]<0:break
		if 7 in U and A.any((g[L,3:61:6]==15)&(U==5)):
			Q,R=A.argwhere((g[L,3:61:6]==15)&(U==5))[0]
			if U[-2,R]==12:S=0,[3 if R<Y else 4 if R>Y else(6*Y+3,L[-2])]
		if 8 in g:h=G(O(D,(A.argwhere(g==8)[0]+[2,1])[::-1]))
		if not S[1]and(g==8).sum()>=42:
			f=W(E(5 if P else 3,63,6));k=f.index(L[-1])
			for(Q,R,a)in d:
				if Q!=B(L)-1:continue
				for N in E(U.shape[1]):
					i=-1 if P else 1;Z=k
					while 0<=Z+i<B(f)and g[f[Z+i],6*R+3]==10:Z+=i
					if Z==k or not 0<=Z+i<B(f)or g[f[Z+i],6*R+3]==15:continue
					if(X(g[f[Z],6*A+3]==10 for A in E(F(N,R),I(N,R)+1))and g[L[1],6*N+3]in(10,14)and g[L[-2],6*N+3]==10)and K(Z-k)<S[0]:S=K(Z-k),a+[h]
		if not P and 8 in g and A.argwhere(g==8)[:,0].min()>34:
			for(Q,R,a)in d:
				if Q==6 and g[45,R*6+3]==10 and 14 in g[51:,R*6+3]:S=0,a+[h];break
		if not S[1]and 8 in g:
			for(Q,R,a)in d:
				if X(g[A,6*R+3]==10 for A in E(L[-1]+(-6 if P else 6),0 if P else 60,-6 if P else 6)):S=0,a+[h];break
		if 7 in g and 8 in g:
			r,u=A.argwhere(g==7).mean(0)
			for(Q,R,a)in d:
				if Q==B(L)-1 and K(R*6+3-u)<3 and(r-L[-1])*(1 if P else-1)<0 and X(g[A,R*6+3]in(7,10)for A in E(L[-1]+(-6 if P else 6),D(r),-6 if P else 6)):S=0,a+[h];break
		if not S[1]:
			if 8 not in g:return
			S=0,[h]
		if A1(S[1][0],G)and g[S[1][0][1],S[1][0][0]]==8:
			for Z in E(L[-1]+(-6 if P else 6),0 if P else 63,-6 if P else 6):
				if g[Z,6*Y+3]==12 and g[Z,6*Y+2]==10:S=0,[(6*Y+3,Z)];break
				if g[Z,6*Y+3]!=10:break
		g=A.asarray((yield S[1][0]))
import numpy as A
def AD(g,ys,xs,h,R,C,bs,need):
	import heapq as j;k=[6,15];W=[]
	for O in E(2):F=D(A.where((h[:,0]if not O else h[0])==k[O])[0][0]);T=I([0]+[A for A in E(1,(C,R)[O])if(g[ys[F],xs[A]+2]if not O else g[ys[A]+2,xs[F]])in(1,2,3)]);W.append((F,T))
	Y={(D(A),D(B))for(A,B)in A.argwhere(h[:R,:C]==5)if A*B};c=[];Z={}
	def l(rods,b,active,path):
		Q=rods;G=path;R=Q,b,active
		if Z.get(R,9999)<=B(G):return
		Z[R]=B(G);A=0;a=V
		for(S,(C,D))in H(Q):
			T={(B,A)if S else(A,B):C for(A,B,C)in b};J=need.get(k[S],[]);L=[T[C,A]for A in E(1,D+1)if(C,A)in T]
			if L!=J:a=M
			if h[1,0]==5:continue
			for(g,F)in N(L,J):
				if g!=F:break
				A-=35
			if L!=J[:B(L)]:A+=40
			for((W,X),F)in T.items():
				if F not in J or W==C and X<=D:continue
				A+=14*U(A==W and B<X for(A,B)in([A[::-1]for A in Y]if S else Y));A+=K(W-C)+K(X-D-1)*.5
		if h[1,0]==5:
			A=0;(C,D),(d,i)=Q
			for(O,P,F)in b:e=C==O and P<=D;f=d==P and O<=i;A+=5*(K(C-O)+K(d-P));A-=25*(e+f);A-=25*(e if F in need[6]else f);A+=12*(I(0,K(O-4)-1)+I(0,K(P-4)-1))
		j.heappush(c,(A+B(G)if not a else-999,R,G))
	l(G(W),bs,0,[])
	while c:
		p,(W,bs,m),d=j.heappop(c)
		if Z[W,bs,m]<B(d):continue
		if p==-999:
			for q in d:w=yield q
			return
		if B(Z)>220000:break
		for(O,(F,T))in H(W):
			r,s=W[1-O];n,o=(C,R)if O else(R,C);a={A[::-1]for A in Y}if O else Y;t={(B,A)if O else(A,B):C for(A,B,C)in bs};u=[]if m==O else[(xs[F],ys[0])if O else(xs[0],ys[F])]
			for(e,L)in H((-1,1,-1,1)):
				S=t.copy()
				if e<2:
					if not 1<=F+L<n or(h[0,F+L]if O else h[F+L,0])==5 or U((F+L,A)in a for A in E(1,T+1)):continue
					for P in E(1,T+1):
						X=F+L
						while(X,P)in S:X+=L
						if(X,P)in a or not 1<=X<n:break
						for f in E(X-L,F-L,-L):
							if(f,P)in S:S[f+L,P]=S.pop((f,P))
					else:X=J
					if X is not J:continue
					i=F+L,T
				else:
					if not 0<=T+L<o or(F,T+L)in a:continue
					b=T
					if L==1:
						while(F,b+1)in S:b+=1
					for P in E(b,0,-1)if L==1 else E(1,b+1):
						if(F,P)in S and not(F<=s and r in(P,P+L))and 1<=P+L<o and(F,P+L)not in a and(F,P+L)not in S:S[F,P+L]=S.pop((F,P))
					i=F,T+L
				v=G(Q((B,A,C)if O else(A,B,C)for((A,B),C)in S.items()));l((W[0],i)if O else(i,W[1]),v,O,d+u+[(3,4,1,2)[e]if O else e+1])
def AE(g):
	import heapq as v;k,A0=O(D,A.argwhere(g[:54]==6).min(0)+3);l=W(E(k%6,52,6));e=W(E(A0,62,6));c=g[A.ix_(l,e)];a,Z=A.where(c==4);a,Z=D(a.max()+1),D(Z.max()+1);m={}
	for L in E(1,Z):
		if c[0,L]>6:m[D(c[0,L])]=[(A,L)for A in E(1,a)if g[l[A]+2,e[L]]in(2,3)]
	w={B for A in m.values()for B in A};f={}
	for L in E(1,63):
		if g[58,L]>6 and g[57,L]==5 and g[58,L-1]==5 or g[56,L]in(6,15)and g[56,L-1]==4:
			h=L+9 if g[56,L]in(6,15)else L+7;A1=f[D(g[56,L])if g[56,L]in(6,15)else D(g[58,L])]=[]
			while h<64 and g[57,h]>6:A1.append(D(g[57,h]));h+=6
	R=k//6;S=I([0]+[A for A in E(1,Z)if g[k,e[A]+2]in(1,2)]);n=c[:a,:Z];x=G((D(A),D(B),D(n[A,B]))for(A,B)in A.argwhere(n>6)if A>0 and B);i=C(N(*A.where(n==5)))
	if 15 in f:yield from AD(g,l,e,c,a,Z,x,f);return
	o=[]
	def p(r,n,b,path):
		H={(A,B):C for(A,B,C)in b};D=0;J=V
		for(G,A)in f.items():
			L=[(r,A)for A in E(1,n+1)]if G==6 else m[G];C=[H[A]for A in L if A in H]
			if C!=A:J=M
			for(O,P)in N(C,A):
				if O!=P:break
				D-=23
			if G==6:
				if B(C)>B(A)or C!=A[:B(C)]:D+=100
				elif C!=A:D+=F((K(D-r)*2+K(E-n-1)for(D,E,F)in b if F==A[B(C)]),default=0)
			else:
				for Q in A:R,S=L[-1];D+=F((K(B-S)*3+I(A-R,0)for(A,B,C)in b if C==Q),default=0)
		v.heappush(o,(D+B(path)if not J else-999,r,n,b,path))
	p(R,S,x,[]);q=C()
	while o:
		A2,R,S,Y,r=v.heappop(o)
		if(R,S,Y)in q:continue
		q.add((R,S,Y))
		if B(q)>80000:break
		if A2==-999:
			for A3 in r:_=yield A3
			return
		for(s,J)in[(1,-1),(2,1)]:
			if 1<=R+J<a and X((R+J,A)not in i for A in E(S+1)):
				b=W(Y)
				for(A4,(T,P,t))in H(Y):
					if T==R and P<=S:b[A4]=T+J,P,t
					if T==R+J and P<=S:
						d=T+J
						while U((A,B)==(d,P)for(A,B,C)in Y):d+=J
						if(d,P)in i or not 1<=d<a:break
						for(j,(u,y,A5))in H(Y):
							if y==P and(u-T)*J>=0 and(u-d)*J<0:b[j]=u+J,y,A5
				else:p(R+J,S,G(b),r+[s])
		for(s,J)in[(3,-1),(4,1)]:
			if not 0<=S+J<Z or(R,S+J)in i:continue
			b=W(Y);z=S+D(J==1)
			for j in Q([A for(A,(B,C,D))in H(Y)if B==R],key=lambda i:-J*Y[i][1]):
				T,P,t=Y[j]
				if(T,P+J)in w or(T,P)in w or not 1<=P+J<Z or(T,P+J)in i or U(A==T and B==P+J for(A,B,C)in b):continue
				if P<=z or J==1 and X(U(T==B and C==A for(B,C,D)in Y)for A in E(z,P)):b[j]=T,P+J,t
			p(R,S+J,G(b),r+[s])
import numpy as A
def AF(g):
	for(B,C)in A.argwhere((g[2:-2,2:-2]>5)&(g[:-4,2:-2]<=3)&(g[4:,2:-2]<=3))+2:
		if g[B,C]!=g[B-1,C]and g[B,C]!=g[B,C-1]and A.all(g[B:B+2,C:C+2]==g[B,C]):
			for E in(-1,0,1):
				for F in(-1,0,1):
					if E or F:
						G,H=B+8*E,C+8*F
						if 0<=G<64 and 0<=H<64 and g[G,H]>5 and g[B+2*E,C+2*F]!=3 and(g[B+2*E,C+2*F]==0)!=(g[G,H]==g[B,C]):return D(H),D(G)
def AG(g):
	T=A.argwhere(g==9)
	if B(T)!=8 or 14 not in g:return
	e=G(T.min(0)+1);U=[];N=()
	for(E,F)in A.argwhere(g==15):
		M=g[E-1:E+2,F-1:F+2];O=A.argwhere((M==8)|(M==12)|(M==13))
		if B(O)>=5:
			I,J=A.sign(B(O)-O.sum(0))
			if 13 in M:N=(D(E-I),D(F-J)),(D(E+5*I),D(F+5*J));continue
			U.append((D(E-I),D(F-J),D(I),D(J),12 in M))
	def P(y,x,dy,dx):A,B=y+3*dy,x+3*dx;return 0<=A<63 and 0<=B<64 and g[A,B]==2
	V=[(e,[],G(U),N)];Q=C()
	for((W,X),Y,f,L)in V:
		if B(Q)>50000:break
		for(Z,(a,b))in H(((-1,0),(1,0),(0,-1),(0,1)),1):
			if not P(W,X,a,b):continue
			K=W+6*a,X+6*b
			if not(0<=K[0]<63 and 0<=K[1]<64):continue
			R=L
			if L:
				if K in L:continue
				if L!=N or K==(2*L[1][0]-L[0][0],2*L[1][1]-L[0][1]):R=L+(K,)if L==N else L[1:]+(K,)
			S=[]
			for(E,F,I,J,c)in f:
				if(E,F)==K:continue
				if(E+6*I,F+6*J)==K and P(E,F,I,J):break
				if c:
					E+=6*I;F+=6*J
					if not P(E,F,I,J):I,J=-I,-J
				S.append((E,F,I,J,c))
			else:
				if g[K]==14:return Y+[Z]
				d=K,G(S),R
				if d not in Q and g[K]in(0,8,9,12,13):V.append((K,Y+[Z],G(S),R));Q.add(d)
def play(frame,actions):
	B=A.asarray(frame);D=C(actions)
	if D=={1,2,3,4,6,7}and(B[-1]==4).all()and 6 in B:yield from AE(B);return
	if D=={3,4,6,7}:yield from AC(B);return
	if D=={1,2,3,4,6}and(B[-1]==0).all()and 14 in B:yield from A8(B);return
	if D==C(E(1,7))and(B[0,16:48]==4).all()and 8 in B:yield from A7(B);return
	if D=={6,7}and 9 in B and(B[-1]==0).all():yield from A6(B);return
	if D==C(E(1,7))and(B==12).sum()>1800 and 6 in B and 11 in B:yield from A5(B);return
	if D=={1,2,3,4,5}and(B[-1]==7).all():yield from A4(B);return
	if D=={1,2,3,4,6}and(B[:,-1]==14).all():yield from A3(B);return
	if D=={1,2,3,4,6,7}and(B[0]==0).all()and 14 in B and 10 in B:yield from A2(B);return
	if D==C(E(1,7))and(B[-1]==4).all()and 15 in B:yield from A0(B);return
	if D==C(E(1,7))and(B[0]==5).all()and 10 in B:yield from x(B);return
	if D=={1,2,3,4,5}and(B[-1]==9).sum()>=63:yield from w(B);return
	if D=={1,2,3,4,6}and(B[-1]==4).all()and 14 in B:yield from v(B);return
	if D==C(E(1,8))and 10 in B and 11 in B:yield from s(B);return
	if D=={6}and(B[-1]==3).all()and 13 in B and 2 in B:yield from r(B);return
	if D=={1,2,3,4}and(B[61]==11).sum()==42 and 12 in B:yield from o(B);return
	if D=={6}and(B[:,0]==0).all()and 3 in B and 1 in B:yield from l(B)
	elif D=={5,6,7}:yield from k(B)
	elif D=={6}and(B[1]==9).sum()>50 and 9 in B[50:]:yield from j(B)
	elif D=={6}and(B[:,0]==14).sum()>50:yield from g(B)
	elif D=={6}and(B[0]==7).all()and 9 in B:
		for F in i(B)or[]:yield F
	elif D=={6}:
		while(G:=AF(B))is not J:B=A.asarray((yield G))
	elif D=={1,2,3,4,5}and A.count_nonzero(B==0)==1 and 15 in B[-1]:yield from L(B)
	elif D=={1,2,3,4}:
		if 3 in B[48]and 1 in B[-1]and 0 in B:yield from d(B);return
		for F in AG(B)or[]:yield F