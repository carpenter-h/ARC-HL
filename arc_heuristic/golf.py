# fmt: off
# ruff: noqa
'Pure array operations. Grid colors are symbols, masks are Boolean arrays.'
_O='choose'
_N='radius'
_M='density'
_L='symmetric'
_K='lookup'
_J='edge'
_I='offset'
_H='window'
_G='area'
_F='input'
_E='shape'
_D='ne'
_C=True
_B=False
_A=None
from collections import Counter,defaultdict
from itertools import product
import numpy as np
'Bounded program synthesis from anonymous ARC demonstrations.'
import json,sys
from collections import namedtuple
from dataclasses import dataclass,replace
from functools import lru_cache
from itertools import batched,chain,combinations,islice,product
from math import prod
import numpy as np
class dsl:
	def orient(A,k):'The eight isometries of a square, also defined for rectangular grids.';return np.rot90(A.T if k>=4 else A,k%4)
	def window(C,rows,cols):B=cols;A=rows;D=np.ndim(A)==np.ndim(B)==1;return C[np.ix_(A,B)if D else(A,B)]
	def crop(A,mask,margin=0):
		B=margin
		if not(C:=np.argwhere(mask)).size:return A[:0,:0]
		D,E=np.maximum(C.min(axis=0)-B,0);F,G=np.maximum(C.max(axis=0)+B+1,0);return A[D:F,E:G]
	def resample(A,height,width,dy=1,dx=1):'Sample a periodic grid with independent integer magnifications.';B=zip(A.shape,(height,width),(dy,dx));return A[np.ix_(*(np.arange(A*B)//C%A for(A,B,C)in B))]
	def join(A,right,axis):return np.concatenate((A,right),axis)
	def cmp(A,b,relation='eq'):return{'eq':np.equal,_D:np.not_equal,'lt':np.less}[relation](A,b)
	def choose(A,yes,no):return np.where(A,yes,no)
	def lookup(A,table,keys=_A):return np.asarray(table)[keys.index(A)if keys else np.asarray(A,int)]
	def rank(A,index,mask=_A,rows=_A,cols=_A,parts=_A,stat=0):
		'Frequency rank in each bin, breaking ties by encounter order.';F=parts;B=index;C=A if mask is _A else np.where(mask,A,-1)
		def D(block,fallback=-1):
			C=block;A=Counter(C[C>=0]).most_common()
			if np.ndim(B):return np.asarray(A)[B,stat]
			return A[B][stat]if-len(A)<=B<len(A)else fallback
		if F is not _A:
			G=A.copy()
			for E in F:G[E]=D(C[E],A[E])
			return G
		if rows is _A:return D(C)if np.ndim(B)else np.full_like(A,D(C))
		def H(axis,spec):
			B=spec
			if isinstance(B,list):return[A[axis]for A in B]
			return np.array_split(np.arange(A.shape[axis]),B)
		I,J=H(0,rows),H(1,cols);return np.array([[D(C[np.ix_(A,B)])for B in J]for A in I])
	def groups(A,connectivity,within=_A):
		'Partition pixels by adjacency and label. Zero means global.';E=within;D=connectivity
		if E is not _A:A=A+(A.max()+1)*E
		if not D:return[np.nonzero(A==B)for B in dict.fromkeys(A.flat)]
		H=product((-1,0,1),repeat=2);I=[(A,B)for(A,B)in H if 0<abs(A)+abs(B)<=D//4];B,F=dict(reversed(list(np.ndenumerate(A)))),[]
		while B:
			J,K=B.popitem();C=[J]
			for(L,M)in C:
				for(N,O)in I:
					if B.get((G:=(L+N,M+O)))==K:del B[G];C.append(G)
			F.append(tuple(np.asarray(C).T))
		return F
	def measure(J,grid):
		'Map geometry over a partition, broadcasting each attribute to its pixels.';K,L=grid.shape;C=defaultdict(lambda:np.zeros((K,L),int));G=[frozenset(zip(A-A.min(),B-B.min()))for(A,B)in J];N,O=Counter(G),Counter(G)
		for(D,(A,B))in zip(G,J):H,I=A.min(),B.min();E,F=np.ptp(A)+1,np.ptp(B)+1;M={(A,F-1-B)for(A,B)in D};C['bilateral'][A,B]=D==M;C['horizontal'][A,B]=D=={(E-1-A,B)for(A,B)in D};C['diagonal'][A,B]=D=={(B,A)for(A,B)in D};C[_L][A,B]=D=={(E-1-A,B)for(A,B)in M};C['representative'][A,B]=O.pop(D,0);C['id'][A,B]=G.index(D);C[_G][A,B]=len(A);C[_I][A,B]=(A-H)*grid.shape[1]+B-I;C['multiplicity'][A,B]=N[D];C['box'][A,B]=E*F;C[_J][A,B]=0 in(H,I,K-H-E,L-I-F);C[_M][A,B]=len(A)/(E*F)*1000;C['occupancy'][A,B]=1000*len(A)/max(E,F)**2;C[_N][A,B]=abs(A-A.mean())+abs(B-B.mean());C['top'][A,B]=H
		return dict(C)
	def extreme(B,mask,largest):'Retain all ties among eligible cells.';A=mask;C=np.max if largest else np.min;return A&(B==C(B[A]))if A.any()else A
	def shift(D,dy,dx,fill,relative=_A):
		'Displace cells by fixed, support-relative or per-cell offsets.';F=dx;E=dy;A=relative;B,C=np.nonzero(D!=fill)
		if isinstance(A,tuple):E,F=E*(A[0][B,C]-B),F*(A[1][B,C]-C)
		elif A is not _A and B.size:
			K=np.ptp((H:=np.array([B,C])),axis=1)+1
			if np.ndim(A):L=np.array(A.nonzero())if A.any()else H;K=np.clip(0,L.min(1)-H.max(1)-1,L.max(1)-H.min(1)+1)
			E,F=K*(E,F)
		I,J=B+E,C+F;G=(0<=I)&(I<D.shape[0])&(0<=J)&(J<D.shape[1]);M=np.full_like(D,fill);M[I[G],J[G]]=D[B[G],C[G]];return M
	def sight(A,dy,dx,background):
		'First non-background value strictly along a ray from each cell.';B=background;B=np.asarray(B).flat[0].item();F,(G,H)=A.tolist(),A.shape;K,L=(range(A)[::-1 if B>0 else 1]for(A,B)in zip(A.shape,(dy,dx)));E=[[B]*H for A in range(G)]
		for(I,J)in product(K,L):
			C,D=I+dy,J+dx
			if 0<=C<G and 0<=D<H:E[I][J]=E[C][D]if F[C][D]==B else F[C][D]
		return np.asarray(E,dtype=A.dtype)
	def neighbors(A,offsets,gates=_C):'Count occupied offsets, optionally restricted by per-direction masks.';B,C=np.indices(A.shape)[:,_A]+np.asarray(offsets).T[...,_A,_A];D,E=A.shape;F=(B>=0)&(B<D)&(C>=0)&(C<E);return(F&A[B%D,C%E]&gates).sum(axis=0)
	def select(A,mask):'Retain groups intersecting the given support.';return[A for A in A if mask[A].any()]
	def count(A,axis):
		B=axis
		if isinstance(A,list):return np.array([[len(A)]])
		if not isinstance(B,list):return np.count_nonzero(A,axis=B,keepdims=_C)
		C=np.zeros_like(A,dtype=int)
		for D in B:C[D]=np.count_nonzero(A[D])
		return C
	def consensus(B,labels,missing):'Propagate observed symbols within equivalence classes without conflicts.';A=labels;C=B!=missing;D,E=np.full((2,A.max()+1),[[10],[-1]]);np.minimum.at(D,A[C],B[C]);np.maximum.at(E,A[C],B[C]);return np.where((D==E)[A],D[A],B)
	def residue(K,h,w,anchor=_A,folds=(),shear=0,origin=_A):
		'Fold coordinates along axes, the diagonal (2) or by quarter turns (3).';F=origin;E=anchor;A=np.indices(K)
		if F is not _A:A-=np.stack(F[:2])
		for C in folds:
			if C==3 and(G:=E>=0).any():B=A[1]+1j*A[0];H,I=E[G],B[G];L,M=np.nonzero(H[:,_A]==H);N=Counter(I[L]-1j*I[M]).most_common(1)[0][0];B=2*B-(1+1j)*N;J=np.minimum.reduce((B,1j*B,-B,-1j*B));A=np.array([J.imag,J.real],int)
			elif C==2:A.sort(axis=0)
			elif C<2 and(D:=E.swapaxes(0,C)).any():O=D.argmax(0)+len(D)-1-D[::-1].argmax(0);P=Counter(O[D.any(0)]).most_common(1)[0][0];A[C]=np.abs(2*A[C]-P)
		return(A[0]+shear*A[1])%h*w+A[1]%w
	def cover(D,shape):
		'Union of the bounding boxes of a collection.';A=np.zeros(shape,dtype=bool)
		for(B,C)in D:A[B.min():B.max()+1,C.min():C.max()+1]=_C
		return A
	def nearest(C,diagonal,unique=_B,period=_A,weights=(1,1)):
		'Nearest site and modular distance. In unique mode ties stay in place.';K=weights;J=period;(D,L),(A,B)=np.nonzero(C),np.indices(C.shape)
		if not D.size:return A,B,np.full(C.shape,-1)
		M,N=np.abs(A[...,_A]-D),np.abs(B[...,_A]-L);E=np.maximum(M,N)if diagonal else M*K[0]+N*K[1];F=E.argmin(axis=-1);G,H,I=D[F],L[F],E[A,B,F]
		if unique:O=(E==I[...,_A]).sum(axis=-1)>1;G,H=np.where(O,A,G),np.where(O,B,H)
		return G,H,I if J is _A else I%J
	def ordinal(C,mask,descending,axis=_A,base=1):'Stable ordering and dense ranks, with ineligible entries placed last.';A=axis;D=np.where(mask,C*(-1. if descending else 1.),np.inf);B=np.argsort(D,axis=A,stable=_C);E=np.take_along_axis(D,B,axis=A);F=E!=np.roll(E,1,A);F.swapaxes(0,A or 0)[0]=_C;G=np.empty_like(B);np.put_along_axis(G,B,F.cumsum(A)+(base-1),axis=A);return np.where(mask,G.reshape(C.shape),0),B
	def render(D,colors,masks,background):
		'Paint ordered masks or coordinate pairs with constant or per-pixel colors.';C=np.full(D,background,dtype=int)
		for(B,A)in zip(colors,masks,strict=_C):A=A if isinstance(A,tuple)else np.asarray(A,bool);C[A]=B[A]if np.ndim(B)==2 else B
		return C
	def correspond(C,parts,label,turns,limit=1):
		'Project a missing label at matching offsets, preferring larger matches.';M=limit;L=label;J=parts;A=max(C.shape)*M;E=np.pad(C,A,constant_values=-1);N=np.zeros_like(E,bool);J=sorted(J,key=lambda p:-(C[p]!=L).sum())
		for(B,K)in product(range(min(M,*C.shape),0,-1),J):
			D=C[K]!=L
			if not D.any()or D.all()or D.sum()*B*B>C.size:continue
			T=np.stack([A-A[D][0]for A in K]);F,U=D.repeat(B*B),np.indices((B,B)).reshape(2,1,-1);G,H=(B*T[:,:,_A]+U).reshape(2,-1);O=C[K][D].repeat(B*B);P,Q=np.argwhere(E[A:-A,A:-A]==O[0]).T+A
			for V in range(turns):R,S=P+G[F,_A],Q+H[F,_A];I=(E[R,S]==O[:,_A]).all(axis=0);N[P[I]+G[~F,_A],Q[I]+H[~F,_A]]=_C;E[R[:,I],S[:,I]]=-1;G,H=H,-G
		return N[A:-A,A:-A]
ORTHOGONAL=(0,1),(1,0),(0,-1),(-1,0)
DIAGONAL=tuple(product((-1,1),repeat=2))
AXES=ORTHOGONAL[::2],ORTHOGONAL[1::2]
STENCILS=(ORTHOGONAL,ORTHOGONAL+DIAGONAL,DIAGONAL)+AXES
Prediction=namedtuple('Prediction','rule exact_demos outputs depth primitives')
@dataclass(eq=_B)
class Expr:
	'Interpret a program on a batch, with the demonstrations first.';values:tuple;text:str;depth:int=0;ops:frozenset=frozenset();cost:int=0;step:object=_A
	def signature(A,n):return tuple((A.shape,A.tobytes())for A in A.values[:n])
	@property
	def shapes(self):return tuple(A.shape for A in self.values)
	def __getitem__(A,index):B=index;C=tuple(A[B]for A in A.values);return replace(A,values=C,text=f"{A.text}[{B}]")
	def bands(B):A=call(dsl.cmp,B,0,_D);return call(dsl.select,call(dsl.groups,A,4),A)
	def attributes(A,fg):
		for(C,D)in product((0,4,8),(A,fg)):B=call(dsl.measure,call(dsl.groups,D,C),A);yield from(B[A]for A in sorted(B.values[0].keys()-{_I,'id'}))
	def projections(B,shape):
		A=shape
		for(C,D)in enumerate(((A[0],1),(1,A[1]))):yield call(dsl.resample,call(dsl.count,B,C),*D)
	def expansions(A,targets,fg=_A):
		E=list(zip(A.shapes,(A.shape for A in targets)));B=[(C//A,D//B)for((A,B),(C,D))in E if C%A==D%B==0]
		if len(B)!=len(E)or set(B)=={(1,1)}:return
		for(C,D)in A.dimensions(fg,B):
			for(F,G)in dict.fromkeys(((C,D),(1,1),(C,1),(1,D))):yield call(dsl.resample,A,C,D,F,G)
	def statistics(A,fg):
		yield call(dsl.count,fg,_A)
		for B in(0,1):yield call(dsl.count,call(dsl.count,fg,B).bands(),_A)
		for(C,D)in product((0,4,8),(A,fg)):yield call(dsl.count,call(dsl.select,call(dsl.groups,D,C),fg),_A)
		yield call(dsl.count,call(dsl.groups,A,0),_A);yield call(dsl.count,call(dsl.cmp,A,call(dsl.rank,A,0)),_A)
	def dimensions(E,fg,shapes,bank=()):
		A=shapes;C={(B,)*len(A):B for B in range(1,31)};F=list(E.statistics(fg))if fg else[]
		for D in chain((E,),islice(bank,1)):F.extend(replace(D,values=D.shapes,text=f"shape({D.text})"))
		for G in F:
			B=tuple(int(np.asarray(A).item())for A in G.values)
			if min(B)>0 and max(B)<=30:C.setdefault(B[:len(A)],replace(G,values=B))
		if all(A in C for A in zip(*A)):yield tuple(map(C.get,zip(*A)))
@lru_cache(maxsize=256,typed=_C)
def call(fn,*B):
	D=next(len(A.values)for A in B if isinstance(A,Expr));A=[A if isinstance(A,Expr)else Expr((A,)*D,str(A))for A in B]
	def C(state=_A):B=state;C=(A.step(B)if B and A.step else A.values for A in A);return tuple(fn(*A)for A in zip(*C,strict=_C))
	E=f"{fn.__name__}({",".join(A.text for A in A)})";F=1+max(A.depth for A in A);G=frozenset([fn.__name__]).union(*(A.ops for A in A));H=C if any(A.step for A in A)else _A;return Expr(C(),E,F,G,1+sum(A.cost for A in A),H)
def backgrounds(x,n,rank=0):
	D=rank;E=call(dsl.rank,x,0);G=set.intersection(*(set(A.flat)for A in x.values[:n]));A=[A for A in dict.fromkeys(x.values[0].flat)if A in G];A.sort(key=lambda c:-sum(np.mean(A==c)for A in x.values[:n]));B=tuple(A.flat[0]for A in E.values)
	if not A or set(B[:n])!={A[0]}:yield replace(E,values=B)
	for C in A[:3]:F,H=set(B[:n])=={C},zip(x.values,B);I=tuple(C if not F or C in A else B for(A,B)in H);yield Expr(I,'background'if F else str(C))
	if D and all(np.unique(A).size>=(3 if D<0 else 2)for A in x.values):yield call(dsl.rank,x,D)
def selections(x,fg,attrs):yield fg;yield from(call(dsl.extreme,A,fg,B)for(A,B)in product(attrs,(_C,_B)));yield from(call(dsl.cmp,x,int(A))for A in dict.fromkeys(x.values[0].flat))
def cropping(x,masks,bg,targets):
	B=targets;C,G=len(B),set()
	for A in masks:
		if(K:=A.signature(C))in G or not all(A.any()for A in A.values):continue
		G.add(K);D=call(dsl.crop,x,A)
		for E in(D,call(dsl.crop,call(dsl.choose,A,x,bg),A)):
			if min((L:=tuple(map(pixel_scale,E.values)))[:C])>1:H=Expr(tuple(slice(_A,_A,A)for A in L),'stride');yield call(dsl.window,E,H,H)
			yield E
		if D.shapes[:C]==tuple(A.shape for A in B):yield from(call(dsl.crop,B,A)for B in orientations(x))
		I={tuple(np.subtract(B.shape,A))for(A,B)in zip(D.shapes,B)};F=I.pop()if len(I)==1 else(0,0)
		if any(F)and all(A%2==0 for A in F):
			J=call(dsl.crop,x,A,tuple(int(A//2)for A in F))
			if all(A.size for A in J.values):yield J
def windows(x,targets):
	L=[]
	for(C,M)in enumerate(zip(*x.shapes)):
		E=[(A.shape[C],B.shape[C])for(A,B)in zip(x.values,targets)];B,A=E[0];G=[slice(_A)]if B==A else[]
		for D in range(B-A+1)if B>A else():G.extend((slice(D,D+A),slice(D,D-B+A or _A)))
		for N in range(2,B//A+2)if B>A else():G.extend(slice(A,_A,N)for A in range(N))
		F=[A for A in G if all(len(range(B)[A])==C for(B,C)in E)]
		if(R:=any(A>B for(A,B)in E)):S=call(dsl.cmp,x,call(dsl.shift,x,1-C,C,-1),_D);O=call(dsl.cmp,call(dsl.count,S,1-C),0,_D);F.append(replace(O,values=tuple(A.ravel()for A in O.values)))
		if(P:=A>B and all(B==A for(C,B)in E))or R:
			Q=[]
			for H in(A.swapaxes(0,C)for A in x.values):T=range(1,len(H)+1);D=next(A for A in T if np.array_equal(H[A:],H[:-A]));Q.append(np.arange(A)%D if P else slice(D))
			F.append(Expr(tuple(Q),f"period({C},{A if P else _A})"))
		if A>B>1:
			I=(A-1)//(B-1)
			if all(B-1==I*(A-1)for(A,B)in E):U=((np.arange(A),(0,(I-1)*(A-1)))for A in M);J=tuple(np.pad(A,B,'reflect')for(A,B)in U);F.append(Expr(J,f"reflect({C},{I})"))
			K=(A-B)//2
			if all(B-A==2*K for(A,B)in E):J=tuple(np.pad(np.arange(A),K,_J)for A in M);F.append(Expr(J,f"pad({C},{K})"))
		L.append(F)
	yield from(call(dsl.window,x,*A)for A in product(*L))
def join_search(library,targets,depth=5):
	D=depth;C=targets;B=library
	if(H:=next((A for A in B if exact(A,C)),_A)):return H
	for(A,I)in product(range(2)if D else(),repeat=2):
		F=[A[I]for A in B[0].shapes]
		if any(C>=B.shape[A]for(B,C)in zip(C,F)):continue
		J,K=zip(*(np.split(B,[C],A)for(B,C)in zip(C,F)));E=join_search(B,J,D-1)
		if E and(G:=join_search(B,K,D-1)):
			L=zip(E.shapes,G.shapes)
			if all(B[1-A]==C[1-A]for(B,C)in L):return call(dsl.join,E,G,A)
def fit_lookup(x,targets):
	A=targets;B,C=np.arange(10),np.concatenate(x.values[:len(A)],axis=_A);B[C]=F=np.concatenate(A,axis=_A);D=np.array_equal(B[C],F);G=D and not x.ops or'crop'in x.ops and x.cost<=4
	if G and all(set(B.flat)<=set(A.flat)for(A,B)in zip(x.values,A)):
		H=min(len(set(A.flat))for A in x.values);E=[call(dsl.rank,x,A)for A in range(H)];I=[(call(dsl.cmp,x,A),_B)for A in E]
		if(J:=induce([(A,_C)for A in E]+I,A)):return J
	return call(dsl.lookup,x,tuple(B.tolist()))if D else _A
def exact(expr,targets):return all(map(np.array_equal,expr.values,targets))
def orientations(x):return(A for B in range(1,8)if(A:=call(dsl.orient,x,B)).shapes==x.shapes)
def fields(x,bg,fg,attrs,targets=()):
	W=attrs;E=bg;A=fg;yield(x,_C);yield from((call(dsl.rank,x,A),_C)for A in(1,-1,0,2));yield from((A,_C)for A in orientations(x));C=replace(x,values=x.shapes,text=_E);J,K=(call(dsl.residue,C,*A)for A in((30,1),(1,30)));P=J,call(dsl.orient,J,5),K,call(dsl.orient,K,7);yield from((call(dsl.cmp,A,0),_B)for A in P)
	for(Q,(G,H))in product((1,2,3),sorted(STENCILS[1])):
		yield(call(dsl.shift,x,Q*G,Q*H,E),_C)
		if Q==1:yield(call(dsl.sight,x,G,H,E),_C)
	yield(A,_B)
	for X in(1,-1):
		Y=[]
		for(G,H)in DIAGONAL:i=((X*G,0),(0,X*H))+((G,H),)*3;j=call(dsl.neighbors,A,i);Y.append(call(dsl.sight,call(dsl.choose,A,j,-1),G,H,-1))
		k=across(Y,DIAGONAL)
		for B in(2,3):yield(call(dsl.render,C,(1,)*4,call(dsl.cmp,k,B),0),_B)
	Z=call(dsl.measure,call(dsl.groups,x,0),x)[_G]
	for L in(4,8):a=call(dsl.measure,call(dsl.groups,x,L),x);b=call(dsl.cmp,Z,a[_G]);yield(b,_B);yield(call(dsl.consensus,call(dsl.choose,b,x,E),a['id'],E),_C)
	yield from relations(x,A)
	for(M,(D,l))in enumerate(((J,K),(K,J))):
		yield(call(dsl.consensus,x,D,E),_C);F=call(dsl.groups,D,0);yield(call(dsl.rank,x,0,_A,_A,_A,F),_C);m=call(dsl.extreme,call(dsl.count,A,F),A,_C)
		for I in(_A,m):
			n=call(dsl.rank,x,0,I,_A,_A,call(dsl.groups,l,0));o=call(dsl.groups,n,0,D)
			if exact((p:=call(dsl.rank,x,-1,A,_A,_A,o)),targets):yield(p,_C)
		for R in(_C,_B):c=call(dsl.ordinal,A,_C,R,1-M)[1];q=(D,c)if M==0 else(c,D);yield(call(dsl.window,x,*q),_C)
	yield from((A,_B)for A in P);yield from((call(dsl.cmp,*A),_B)for A in combinations(P,2))
	for B in(2,3,4):
		for(S,T)in[(B,1),(1,B),(B,B)]:yield(call(dsl.residue,C,S,T),_B)
		for N in((C[0],B),(B,C[1]),(B,B)):yield(call(dsl.consensus,x,call(dsl.residue,C,*N),E),_C)
	N=[(60,A)for A in range(1,5)]
	for(M,r)in enumerate(zip(*x.shapes)):s=tuple(max(1,2*(A-1))for A in r);N.append((replace(C,values=s,text=f"span({M})"),1))
	for(t,(S,T))in product((-1,1),N):D=call(dsl.residue,C,S,T,_A,(),t);yield(call(dsl.consensus,x,D,E),_C)
	for d in(U:=list(selections(x,A,()))):yield(call(dsl.shift,d,1,1,_B,call(dsl.choose,d,_B,A)),_B)
	for(I,u)in product(U,(_B,_C)):
		O=call(dsl.nearest,I,u);yield(O[2]if I is A else call(dsl.cmp,O[2],1),_B)
		if I is A:yield(call(dsl.window,x,O[0],O[1]),_C)
	for R in(_B,_C):yield(call(dsl.rank,x,call(dsl.ordinal,Z,_C,R,_A,0)[0]),_C)
	for e in(call(dsl.cmp,x,call(dsl.rank,x,A))for A in(1,-1)):yield(e,_B);yield from((call(dsl.neighbors,e,A),_B)for A in STENCILS)
	for(L,v)in zip((4,8),STENCILS):
		F=call(dsl.groups,A,L);V=call(dsl.measure,F,x);D=call(dsl.choose,A,V[_I],900)
		for B in(1,-1,2):yield(call(dsl.consensus,x,D,call(dsl.rank,x,B)),_C)
		f=call(dsl.choose,A,_B,call(dsl.cmp,V[_J],0));U.append(call(dsl.extreme,V[_N],f,_B));yield(call(dsl.count,call(dsl.neighbors,f,ORTHOGONAL),F),_B);w=call(dsl.cmp,x,call(dsl.rank,x,-1));yield(call(dsl.extreme,call(dsl.count,w,F),A,_C),_B);y=call(dsl.neighbors,A,v)
		for B in range(1,L//2+1):g=call(dsl.cmp,y,B);yield(call(dsl.count,g,F),_B);z=call(dsl.choose,A,g,_B);yield(call(dsl.neighbors,z,STENCILS[1]),_B)
	yield from((B,_B)for A in U for B in A.projections(C));yield from((A,_B)for A in chain(W,selections(x,A,W)));yield from((call(dsl.neighbors,A,B),_B)for B in STENCILS)
	for A0 in((1,30),(30,1)):h=call(dsl.nearest,A,_B,_B,_A,A0);yield(call(dsl.window,x,h[0],h[1]),_C)
def relations(x,fg):
	A=fg;E,F=(call(dsl.cmp,call(dsl.neighbors,A,B),1)for B in AXES);G=call(dsl.choose,A,call(dsl.choose,E,F,_B),_B)
	for(H,I)in product((x,A),(8,4,0)):
		B=call(dsl.groups,H,I);C=call(dsl.cover,call(dsl.select,B,A),Expr(x.shapes,_E));yield(C,_B);yield(call(dsl.neighbors,C,ORTHOGONAL),_B)
		for D in islice(selections(x,A,()),1,_A):yield(call(dsl.count,D,B),_B);yield(call(dsl.count,call(dsl.neighbors,D,ORTHOGONAL),B),_B)
		yield(call(dsl.count,G,B),_B);J=call(dsl.count,A,B);yield from((call(dsl.ordinal,J,A,B)[0],_B)for B in(_B,_C))
def examples(features,targets):
	I=targets;K,F=len(I),np.concatenate(I,axis=_A);G,H,D,E=[],[],[],set()
	for(C,L)in features:
		B=np.concatenate(C.values[:K],axis=_A)
		if L:
			if not any((A<0).any()for A in C.values):G.append((C,B))
			D.append((C,B))
		for J in B[:1]if B.dtype==bool else dict.fromkeys(B.tolist()):
			if(A:=B==J).all()or A.tobytes()in E:continue
			E.update((A.tobytes(),(~A).tobytes()));H.append((C,int(J),A))
	G.extend((int(A),np.full_like(F,A))for A in dict.fromkeys(F));M=[A for A in D if'sight'in A[0].ops and'render'not in A[0].ops]
	for((N,O),(P,B))in chain(combinations(M,2),product(D[:1],D[1:])):
		if(A:=O==B).any()and not A.all()and A.tobytes()not in E:H.append((N,P,A));E.add(A.tobytes())
	return F,G,H
def induce(features,targets,depth=4,weights=_A):
	'Search binary decision programs. Prefer a copy over memorizing colors.';R=weights;B=features;H,S,I=examples(B,targets);d=np.array([A!=H for(B,A)in S],np.float32,order='F');T=np.array([B for(A,A,B)in I],np.float32,order='F')
	def C(ids,budget,linear=_B):
		J=budget;B=linear;A=ids;U=d[:,A]*(1 if B or R is _A else R[A]);K=U.sum(axis=1)
		if K[(L:=K.argmin())]==0:return S[L][0]
		if not J or not I:return
		M=T if len(A)==len(H)else T[:,A];D=M.sum(axis=1);V=(D>0)&(D<len(A));N=M@U.T;W=K-N;X,Y=N.min(axis=1),W.min(axis=1);O,Z=X<.001,Y<.001;P=-(X+Y)
		if B:a=np.maximum(O*N[:,L],Z*W[:,L]);V&=a>0;P=a-np.where(O,D,len(A)-D)/(len(A)+1)
		P+=.25*(O|Z);b=np.argsort(-P,kind='stable')
		for c in b[V[b]][:1 if B else 3]:
			E=C(A[(e:=M[c].astype(bool))],J-1,B);F=C(A[~e],J-1,B)if E is not _A else _A
			if F is not _A:
				G,Q,f=I[c]
				if G.values[0].dtype==bool and isinstance(Q,int):return call(dsl.choose,G,E,F)if Q else call(dsl.choose,G,F,E)
				return call(dsl.choose,call(dsl.cmp,G,Q),E,F)
	A=C((D:=np.arange(len(H))),depth)
	if isinstance(A,int):return call(dsl.lookup,B[0][0],(A,)*10)
	return A if A and A.cost<=5 else shorter(A,C(D,6,_C))
def descriptors(x,fg,targets,bank=()):
	D=targets;A=fg
	for(B,C)in x.dimensions(A,[A.shape for A in D],bank):
		for E in(_A,0,1,-1,*range(2,min(len(set(A.flat))for A in x.values))):
			F=call(dsl.rank,x,E or 0,A if E is _A else _A,1,1)
			if all(A.flat[0]>=0 for A in F.values):yield(call(dsl.resample,F,B,C),_C)
		yield from((call(dsl.resample,A,B,C),_B)for A in x.statistics(A));G=call(dsl.select,call(dsl.groups,A,4),A)
		if all(len(A)==B.size for(A,B)in zip(G.values,D)):H=call(dsl.cmp,x,call(dsl.rank,x,-1));yield(call(dsl.rank,call(dsl.count,H,G),0,A,B,C),_B)
		for I in orientations(x):J=call(dsl.cmp,x,I,_D);yield(call(dsl.resample,call(dsl.count,J,_A),B,C),_B)
def placement(grid,parts,bg,shape):
	'Maximize the second moment of a conflict-free union of translated regions.';B=shape;A=parts;E=[range(-A.min(),D-A.max())for C in A for(A,D)in zip(C,B)]
	if not A or not 0<prod(map(len,E))<=10000:return
	I=1+sum((2*A-B+1)**2 for(A,B)in zip(np.indices(B),B));F,G,C=-1,_A,[grid[A]for A in A]
	for J in product(*E):
		D=[(A+C,B+D)for((A,B),(C,D))in zip(A,batched(J,2))];H=dsl.render(B,C,D,bg);K=all(np.array_equal(H[A],B)for(A,B)in zip(D,C))
		if K and(L:=I[H!=bg].sum())>F:F,G=L,(C,D)
	return G
def aligned_programs(x,fg,bank,targets):
	F=targets;C=bank;L={};P=((A,_C)for A in sorted(C,key=lambda z:z.cost))
	for(A,Q)in chain(descriptors(x,fg,F,C),P):L.setdefault(A.shapes,[]).append((A,Q))
	for B in list(L.values())[:4]:
		B,A=B[:80],B[0][0];G=replace(A,values=A.shapes,text=f"shape({A.text})");D=[call(dsl.residue,G,A,B)for(A,B)in((30,1),(1,30))];H=[(A,B)for(A,B)in B if A not in C];E=D+[A for(A,B)in H if not B];B.extend((call(dsl.cmp,*A),_B)for A in combinations(E,2));I=[(A,B)for(A,B)in B if A.cost==1 and F[0].size>1];I+=[(call(dsl.orient,A,C),B)for(A,B)in I for C in(5,7)];R=(B for B in sorted(C,key=C.get)if B.shapes==A.shapes);S=[(A,_C)for A in R if'crop'in A.ops and'orient'not in A.ops];J=H+[(A,_B)for A in D]
		for K in D:
			if all(A.max()<len(set(B.flat))for(A,B)in zip(K.values,x.values)):J.append((call(dsl.rank,x,K),_C));E.append(call(dsl.rank,x,K,_A,_A,_A,_A,1))
		for T in(0,1):
			M=call(dsl.count,fg,T)
			for U in dict.fromkeys(M.values[0].flat):E.append(call(dsl.count,call(dsl.cmp,M,int(U)),_A))
		N=call(dsl.residue,G,30,G[1]);V=product((*D,N,call(dsl.orient,N,7)),E);J.extend((call(dsl.cmp,A,B,'lt'),_B)for(A,B)in V)
		for O in(I,J,H+S[:80],B):
			if len(O)>=2 and(W:=induce(O,F)):yield W
def completions(x,targets):
	E=targets;G={int(C)for(A,B)in zip(x.values,E)for C in A[A!=B]};C=Expr(x.shapes,_E)
	if len(G)!=1:
		D=call(dsl.cmp,x,call(dsl.rank,x,0),_D)
		for F in((0,),(1,),(0,1)):B=call(dsl.residue,C,60,60,D,F);yield call(dsl.consensus,x,B,call(dsl.rank,x,-1))
		return
	A=G.pop()
	def H(g,target=_A):
		D=target;G=product(*(range(1,A+1)for A in g.shape))
		for(B,C)in sorted(G,key=prod):
			F=dsl.residue(g.shape,B,C);E=dsl.consensus(g,F,A);H=D if D is not _A else E[:B,:C].ravel()[F];I=B*C<=g.size//2 and A not in E
			if(I or D is not _A)and np.array_equal(E,H):yield(B,C)
	for(L,M)in H(x.values[0],E[0]):yield call(dsl.consensus,x,call(dsl.residue,C,L,M),A)
	D=call(dsl.cmp,x,A,_D);N=call(dsl.choose,D,x,-1);I=call(dsl.consensus,x,call(dsl.residue,C,128,128,N,(3,)),A);yield I;J={int(C)for(B,A)in zip(x.values,E)for C in A[B!=A]}
	if len(J)==1:yield call(dsl.choose,call(dsl.cmp,I,x),x,J.pop())
	O=call(dsl.measure,call(dsl.groups,x,0),x);P=[O[A]for A in('box',_M,_G,_L)]
	for K in selections(x,D,P):
		for F in((0,1,2),(0,1),(0,),(1,)):B=call(dsl.residue,C,60,60,K,F);yield call(dsl.consensus,x,B,A)
		for Q in(_B,_C):R=call(dsl.nearest,K,Q);B=call(dsl.residue,C,60,60,_A,(),0,R);yield call(dsl.consensus,x,B,A)
	if _A not in(S:=[next(H(A),_A)for A in x.values]):T,U=zip(*S);B=call(dsl.residue,C,Expr(T,'inferred_h'),Expr(U,'inferred_w'));yield call(dsl.consensus,x,B,A)
class Candidates:
	def __init__(A,targets,source=_A):B=targets;A.source,A.targets=source,B;A.shapes=tuple(A.shape for A in B);A.seen,A.bank=set(),{};A.best,A.score,A.exact=_A,(1,0,0),_B
	def accept(A,g,errors=_A):
		B=errors;B=B or[0]*len(A.targets)
		if A.source and not any(B):
			C=[]
			for(E,D)in zip(A.source.values,g.values):F=zip(E.flat,D.flat)if E.shape==D.shape else D.flat;C.append(len(set(F)))
			if len(set(C[:len(B)]))==1 and len(set(C))>1:g=replace(g,cost=g.cost+6)
		if(G:=(-B.count(0),sum(B),g.cost))<A.score:A.best,A.score,A.exact=g,G,not any(B)
	def add(A,g):
		C,D=len(A.targets),tuple(chain.from_iterable(g.shapes))
		if g.shapes[:C]!=A.shapes or not 0<min(D)<=max(D)<=30:return
		if(E:=(g.signature(C),g.shapes))in A.seen:return
		A.seen.add(E);B=[np.mean(A!=B)for(A,B)in zip(g.values,A.targets)];A.accept(g,B);A.bank[g]=sum(B),g.cost
		if sum(B)and(F:=fit_lookup(g,A.targets)):A.accept(F)
def geometry(x,pool,same):
	D=same;A=pool;C,F=A.targets,[x]+[call(dsl.orient,x,A)for A in range(1,8)]
	for I in(_C,_B)if not D else():M=(slice(A)if I else slice(-A,_A)for A in map(min,x.shapes));J=Expr(tuple(M),f"square({I})");F.append(call(dsl.window,x,J,J))
	for B in F:
		for N in chain([B],B.expansions(C)if not D else()):A.add(N)
	if not(D or A.exact)and(O:=join_search(F,C)):A.add(O)
	if all(1<B<A for(A,B)in zip(np.ravel(x.shapes),np.ravel(A.shapes))):
		for(P,G)in enumerate(backgrounds(x,len(C),1)):
			E=call(dsl.cmp,x,G,_D)
			if P==0 and len(set(A.shapes))==1:
				K=A.shapes[0];H=call(dsl.select,call(dsl.groups,E,8),E);Q=zip(x.values,H.values,G.values)
				if all((R:=tuple(placement(*A,K)for A in Q))):
					S=replace(H,values=R,text=f"place({H.text})")
					if exact((B:=call(dsl.render,K,*S,G)),C):A.add(B)
			T=[call(dsl.count,E,A).bands()for A in(1,0)]
			for(U,V)in chain([T],x.dimensions(E,A.shapes)):
				B=call(dsl.rank,x,0,_A,U,V)
				if all(A.size and A.min()>=0 for A in B.values):
					for L in(0,2,5,7):A.add(call(dsl.orient,B,L)if L else B)
	for B in windows(x,C)if not(D or A.exact)else():A.add(B)
def pixel_scale(g):A=[np.nonzero(A[1:]!=A[:-1])[0]+1 for A in(g,g.T)];return np.gcd.reduce(np.concatenate((g.shape,*A)))
def regions(x,pool,bg,fg,attrs):
	A=pool;E=sorted(attrs+[A for(A,B)in relations(x,fg)],key=lambda g:g.cost)
	for B in cropping(x,selections(x,fg,E),bg,A.targets):
		C=list(zip(B.shapes,A.shapes))
		if B.shapes[:len(C)]==A.shapes or all(A[::-1]==B for(A,B)in C):
			for D in range(8):A.add(call(dsl.orient,B,D)if D else B)
		if B.shapes[:len(C)]!=A.shapes:
			F=all(A%C==B%D==0 for((A,B),(C,D))in C);G=windows(B,A.targets)if F else()
			for H in chain(G,B.expansions(A.targets)):A.add(H)
def expanded_fields(features,targets,fg,bg,width=6,depth=2):
	L=targets;K=features;A=fg;B,M=K[0][0],Expr(A.shapes,_E);N=np.concatenate([A!=B for(A,B)in zip(B.values,L)],axis=_A)
	for T in(_B,_C):D=call(dsl.nearest,A,T,_C,2);yield(call(dsl.window,B,D[0],D[1]),_C);yield(D[2],_B)
	E=call(dsl.nearest,call(dsl.cmp,A,_B),_B);yield(call(dsl.shift,B,2,2,call(dsl.rank,B,0),E),_C);yield(call(dsl.rank,B,-1,A,_A,_A,call(dsl.groups,E[0],0,E[1])),_C);F=call(dsl.crop,B,A);C=tuple(max(1,max(A)-1)for A in F.shapes);U=replace(F,values=C,text=f"span({F.text})");yield(call(dsl.residue,M,1,U,A,(0,1,2)),_B);O=[call(dsl.groups,B,A)for A in(0,4,8)]
	for(V,(G,H))in product(O[1:],ORTHOGONAL):P=call(dsl.sight,B,G,H,bg);W=call(dsl.cmp,P,bg,_D);yield(call(dsl.rank,P,-1,W,_A,_A,V),_C)
	Q=[(call(dsl.residue,M,60,60,A,(0,1)),_B)]
	for X in(range(2),range(-1,2)):Q.append((call(dsl.neighbors,A,tuple(product(X,repeat=2))),_B))
	I,R=N.sum(),set()
	def S(bank):
		D=[]
		for(K,B,A)in examples(bank,L)[2]:
			if(M:=A.tobytes())in R:continue
			R.update((M,(~A).tobytes()));E,F=A.sum(),(A&N).sum();G=F/(E+I);H=(I-F)/(len(A)-E+I);D.append((max(G,H),K,B,H>G))
		for(P,C,B,J)in sorted(D,key=lambda t:-t[0])[:width]:O=C.values[0].dtype==bool and bool(B)!=J;yield C if O else call(dsl.cmp,C,B,_D if J else'eq')
	J,C=list(S(K+Q)),[A];Y=range(-1,1),range(-1,2)
	for e in range(depth):
		Z,C=product(C,ORTHOGONAL[:2]),[]
		for(a,(G,H))in Z:b,c=(call(dsl.sight,a,G*A,H*A,_B)for A in(-1,1));C.append(call(dsl.choose,b,c,_B));yield(call(dsl.choose,A,_B,C[-1]),_B)
		d=(mask_steps(A,O,squares=Y)for A in J);J=list(S((A,_B)for A in chain.from_iterable(d)));yield from((A,_B)for A in J)
def mask_steps(m,partitions,directions=ORTHOGONAL,squares=()):
	yield from(call(dsl.neighbors,m,tuple(product(A,repeat=2)))for A in squares)
	for A in partitions:yield call(dsl.cover,call(dsl.select,A,m),Expr(m.shapes,_E));yield call(dsl.count,m,A)
	for B in(_B,_C):yield call(dsl.neighbors,m,STENCILS[B]);yield call(dsl.nearest,m,B)[2]
	yield from(call(dsl.orient,m,A)for A in(2,5,7));yield from m.projections(Expr(m.shapes,_E))
	for((C,D),E)in product(directions,(dsl.shift,dsl.sight)):yield call(E,m,C,D,_B)
def refine(pool,x,same,scan=_B):
	F=same;C=scan;A=pool;B,I=A.targets,sorted(A.bank,key=A.bank.get)[:2]
	if F:
		L=range(8)if C else(0,4)
		def M(a):return(a[0].sum(),a[:,0].sum())if C else-(np.diff(a)!=0).sum()
		N=call(dsl.cmp,x,call(dsl.rank,x,0),_D)if C else x;G=tuple(max(L,key=lambda k:M(dsl.orient(A,k)))for A in N.values);O=Expr(tuple(-A%4 if A<4 else A for A in G),'inverse',cost=1);P=replace(call(dsl.orient,x,Expr(G,'axis')),cost=0);I=[P]if len(set(G))>1 else[];B=tuple(map(dsl.orient,B,G))
	for D in I:
		if not F and A.exact and D.shapes!=A.best.shapes:continue
		for H in islice(backgrounds(D,len(B),-1),_A if F else 1):
			J=call(dsl.cmp,D,H,_D);K=list(fields(D,H,J,list(D.attributes(J)),B));E=_A if C else induce(K,B)
			for Q in(_B,_C)if C else():E=recurrent(K,B,H,E,Q)
			if E:A.accept(call(dsl.orient,E,O)if F else E)
def weights_for(x,targets):A=((A!=B).ravel().astype(int)for(A,B)in zip(x.values,targets));return np.concatenate([100/np.bincount(A)[A]for A in A],dtype=np.float32)
def shorter(a,b):return b if b and(not a or b.cost+len(b.ops)<a.cost+len(a.ops))else a
def across(fields,steps):A=fields;B=tuple(np.stack(A)for A in zip(*(A.values for A in A)));return replace(A[0],values=B,text=f"map({A[0].text},{steps})")
def recurrent(features,targets,bg,best,wide=_B):
	'Read earlier cells in a scan with axis weights (2, 1) or (1, 2).';I=features;F=wide;E=targets;A=best;B=I[0][0];M=Expr(tuple(E)+B.values[len(E):],'prior',step=lambda s:s);N=B.ops|{'shift','sight','cmp','rank'};J=[(dsl.shift,1),(dsl.sight,-1)]+[(dsl.shift,A)for A in range(2,6)]
	for((C,D),O)in product(reversed(DIAGONAL),range(1+F)):
		P=((C,0),(0,D),(C,D),(C,-D)if O else(-C,D))[:3+F];K=[A for A in I if A[0].ops<=N]
		for(Q,L)in J if F else J[:3]:K.extend((call(Q,M,L*A,L*B,bg),_C)for(A,B)in P)
		if(G:=induce(K,E))and G.step:A=shorter(A,replace(G,cost=G.cost+3))
	if A and A.step:
		H=B.values
		for R in range(2*max(map(sum,B.shapes))):H=A.step(H)
		return replace(A,values=H,step=_A,text=f"scan({A.text})")
	return A
def compact_program(features,targets,fg,bg,primary=_C):
	L='sight shift neighbors';D=bg;C=targets;B=features;A,F=induce(B,C),weights_for(B[0][0],C)
	if not A or A.cost>8:
		E,M=B[0][0],Expr(fg.shapes,_E);G=across([call(dsl.sight,E,*A,D)for A in ORTHOGONAL],ORTHOGONAL);H=call(dsl.cmp,G,D,_D);N=ORTHOGONAL,ORTHOGONAL[2:]+ORTHOGONAL[:2];O=fg,call(dsl.cmp,E,call(dsl.rank,E,1));P=any(len(set(A.flat))>2 for A in E.values[:len(C)])
		for(Q,R)in((H,_B),(_B,H))if P else():
			I=B[:5]+[(fg,_B)]
			for(S,T,J)in product((dsl.sight,dsl.shift),O,N):U=across([call(S,T,*A,_B)for A in J],J);V=call(dsl.choose,U,Q,R);I.append((call(dsl.render,M,G,V,D),_C))
			A=shorter(A,induce(I,C))
		W=list(expanded_fields(B,C,fg,D));A=shorter(A,induce(B+W,C));A=shorter(A,induce(B,C,weights=F))
	if not A or A.cost>4:
		X='neighbors shift','sight shift','nearest sight'
		for K in(*X,'orient consensus residue',L):Y=set(K.split())|{_O,'cmp','rank'};Z=[(A,B)for(A,B)in B if A.ops<=Y];a=F if K==L else _A;A=shorter(induce(Z,C,weights=a),A)
	b=not A or A.cost>8;return recurrent(B,C,D,A,not primary)if b else A
def map_colors(x,bg,fg,targets,resize=_B):
	'Bind a color variable per layer. Learn one shared binary predicate.';L=resize;G=targets;D=tuple(list(dict.fromkeys(A[B]))for(A,B)in zip(x.values,fg.values));U=any(set(B.flat)-set(A.flat)for(A,B)in zip(x.values,G))
	if U or not all(D)or max(map(len,D[:len(G)]))<2:return
	M=[A for(A,B)in enumerate(D)for C in B];N=Expr(tuple(chain.from_iterable(D)),'color');H=replace(x,values=tuple(x.values[A]for A in M));A=call(dsl.cmp,H,N);I=replace(fg,values=tuple(fg.values[A]for A in M));F=[call(dsl.groups,H,A)for A in(0,4)];F.extend(call(dsl.groups,A,B)for(A,B)in product((A,I),(4,8)))
	def O(model,base):A=model;B=iter(A.values);C=tuple([next(B)for A in A]for A in D);E=replace(A,values=C,text=f"map(color,{A.text})");F=Expr(x.shapes,_E);return call(dsl.render,F,Expr(D,'colors'),E,base)
	V=call(dsl.cmp,x,call(dsl.rank,x,0));W=call(dsl.select,F[0],A);X=call(dsl.cover,W,Expr(H.shapes,_E))
	for Y in(F[-1],call(dsl.groups,X,4)):
		Z=call(dsl.select,Y,A)
		for(a,b)in((1,1),(4,1),(1,6)):
			c=call(dsl.correspond,H,Z,N,a,b);P=O(call(dsl.choose,A,_B,c),x)
			for Q in selections(x,V,())if L else(_A,):
				J=call(dsl.crop,P,Q)if Q else P
				if exact(J,G)and all(A.size for A in J.values):return J
	if L:return
	E=[A==C for(A,B)in zip(G,D)for C in B];K=call(dsl.choose,A,_B,I);B=[(A,_C),(I,_C)];d=(call(dsl.shift,A,*B,_B,_C)for B in ORTHOGONAL);B.extend((A,_C)for A in d if exact(A,E));B.extend((A,_B)for A in mask_steps(A,F,STENCILS[1]));C,R=induce(B,E),weights_for(A,E)
	if C is _A or C.cost>6:C=shorter(C,induce(B,E,weights=R))
	if not C:
		B.extend((A,_B)for A in mask_steps(K,F))
		for(e,S)in product((A,K),STENCILS):
			T=tuple((-A,-B)for(A,B)in S);f=across([call(dsl.sight,e,*A,_B)for A in T],T)
			for g in(A,K):h=call(dsl.neighbors,g,S,f);B.append((call(dsl.cmp,h,0,_D),_B))
		C=induce(B,E)or induce(B,E,weights=R)
	return O(C,bg)if C else _A
def augmented(x,targets,actions):
	C=targets;D,E=len(C),product(actions,zip(x.values,C));F,A=zip(*((dsl.orient(B,A),dsl.orient(C,A))for(A,(B,C))in E))
	if exact((B:=search(Expr(F+x.values[D:],_F),A)),A):return replace(B,values=B.values[:D]+B.values[len(A):])
def classify(x,targets,contexts):
	A=targets;B=[tuple(map(tuple,A.tolist()))for A in A];E=len(set(B))if len({A.shape for A in A})==1 else 0
	for(H,F,H)in contexts if 1<E<len(A)else():
		for G in chain(x.statistics(F),[call(dsl.rank,x,0,F,1,1)]):
			C=dict(zip((D:=tuple(A.item()for A in G.values)),B))
			if len(set(zip(D,B)))==E==len(C)==len(set(D)):I=tuple(C.values()),tuple(C);return call(dsl.lookup,replace(G,values=D),*I)
def search(x,targets):
	B=targets;A,E=Candidates(B,x),[];I,C=len(B),x.shapes[:len(B)]==A.shapes;geometry(x,A,C)
	if A.exact and _H not in A.best.ops:return A.best
	for F in completions(x,B)if C else():
		if exact(F,B):return F
	for G in backgrounds(x,I,0 if C else 1):
		D=call(dsl.cmp,x,G,_D);E.append((G,D,list(x.attributes(D))))
		if C:
			J=list(fields(x,*E[-1],B))
			if(H:=compact_program(J,B,D,G,len(E)==1)):A.accept(H)
		else:
			for F in x.expansions(B,D):A.add(F)
			if A.exact and _H not in A.best.ops:return A.best
			regions(x,A,*E[-1])
			if A.exact and A.best.ops.isdisjoint({_K,_H}):return A.best
		K=A.exact and(not C or A.best.cost<=6)
		if not K and(L:=map_colors(x,G,D,B,not C)):A.accept(L)
	if not C and A.exact and _K in A.best.ops:M=sum(len(set(A.flat))for A in B)+8;A.score=-I,0,A.best.cost+M
	for(N,D,N)in E if not C else():
		for H in aligned_programs(x,D,A.bank,B):A.accept(H)
	if not A.exact and(O:=classify(x,B,E)):return O
	if not A.exact or A.best.cost>(6 if C else 12):refine(A,x,C)
	if C and not A.exact:refine(A,x,C,scan=_C)
	return A.best or x
def synthesize(x,targets):
	B=targets;A,C=search(x,B),len(B);F=x.shapes[:C]==tuple(A.shape for A in B);J=A.cost>6 if F else _H in A.ops
	if J and exact(A,B):
		D=augmented(x,B,(0,1,4));K=A.cost*1.5 if F else A.cost+2;L=set()if F else{_K,_O}
		if D and D.cost<=K and D.ops.isdisjoint(L):A=D
	if C>=3 and A.cost>=20 and exact(A,B):
		for G in range(C):
			H=*range(G),*range(G+1,C),G;I=tuple(B[A]for A in H);M=tuple(x.values[A]for A in H)+x.values[C:];E=search(Expr(M,_F),I[:-1])
			if E.cost<A.cost and exact(E,I):A=replace(E,values=A.values[:C]+E.values[C:])
	return A
def solve(train,inputs):'Canonicalize by encounter order, so no operation depends on color IDs.';B=train;C=[A[_F]for A in B]+list(inputs);E=[np.asarray(A,int)for A in C+[A['output']for A in B]];D=list(dict.fromkeys(B for A in E for B in A.flat));H=np.argsort(D+[A for A in range(10)if A not in D]);F=tuple(H[A]for A in E);I,G=Expr(F[:len(C)],_F),F[len(C):];A=synthesize(I,G);call.cache_clear();J=sum(map(np.array_equal,A.values,G));K=[np.take(D,A).tolist()for A in A.values[len(B):]];return Prediction(A.text,J,K,A.depth,tuple(sorted(A.ops)))
def play(train,grid):return solve(train,[grid]).outputs[0]
def predict(task):return solve(task['train'],[A[_F]for A in task['test']]).outputs
if __name__=='__main__':data=json.load(sys.stdin);results=list(map(predict,data))if isinstance(data,list)else predict(data);json.dump(results,sys.stdout)