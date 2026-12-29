"""Link the reusable ARC rules into one file. No puzzle or result files are read."""

import ast
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import python_minifier

ROOT = Path(__file__).parent
MODULES = """
objects geometry patterns fit_color fit_draw fit_panels fit_geometry fit_objects
induce_objects induce expand spatial reduce extract motifs paths completion
dynamics relations structures propagate restore
""".split()

# The full benchmark ranks imperfect matches and records every candidate's
# description. All training tasks admit exact fits, so keep only the functions.
DRIVER = """
def colors(d):
    yield lambda g:patterns__frequency(g[g!=0],np.max,d[0][1].shape) if g.any() else None
    if all(x.shape==y.shape for x,y in d):
        for f in (lambda g:g,fit_color__frequency_rank,fit_color__area,
            lambda g:fit_color__neighbors(g,False),lambda g:fit_color__neighbors(g,True)):
            m=fit_color__fit_map(d,f)
            if m:
                yield partial(fit_color__recolor,feature=f,mapping=m)

def paints(g,k,marker,mode):
    mask=g==marker if marker else g!=0
    def span(m):
        return np.maximum.accumulate(m,0)&np.maximum.accumulate(m[::-1],0)[::-1]
    window=sliding_window_view(np.pad(mask,1),(3,3))
    options=(fit_draw__holes(g==0),span(mask)|span(mask.T).T,
         window.any((2,3)),window[:,:,::2,::2].any((2,3)),mask.any(0))
    return np.where((g==0)&options[mode],k,g)

def draws(d):
    x,y=d[0]
    if x.shape==y.shape:
        for k in np.unique(y[y!=x]):
            for marker in np.unique(x):
                for mode in range(5):
                    yield partial(paints,k=k,marker=marker,mode=mode)

def panels(d):
    x,y=d[0]
    for a,n in product(range(2),(2,3)):
        gap=(x.shape[a]-n*y.shape[a])//(n-1)
        if gap in (0,1):
            examples=[(fit_panels__panels(u,a,gap,n),v) for u,v in d]
            if all(p and p[0].shape==v.shape for p,v in examples):
                table=fit_panels__truth_table(examples,n)
                for mode in (0,table):
                    if mode is not None:
                        yield partial(fit_panels__combine,axis=a,gap=gap,count=n,mode=mode)

def spatial(d):
    yield spatial__pack
    yield spatial__histogram
    if d[0][0].size>=d[0][1].size:
        return
    yield from (spatial__edge_pad,spatial__corner_rings,spatial__corner_blocks,
        spatial__block_zoom,spatial__grow_bar,spatial__diagonals,
        lambda g:spatial__diagonals(g,True),lambda g:spatial__reflect(g,0),
        lambda g:spatial__extend(g,0,"square"),lambda g:spatial__extend(g,1,"double"))
    for k in set(d[0][1].flat)-set(d[0][0].flat):
        yield partial(spatial__frame_zoom,ink=k)
    for first,family in ((spatial__tile,draws),(lambda g:spatial__extend(g,0,"plus_width"),colors)):
        yield from compose(d,first,family)

def compose(d,first,family):
    pairs=[(first(a),b) for a,b in d]
    if all(a is not None for a,b in pairs):
        for last in family(pairs):
            yield partial(spatial__then,first=first,second=last)

def cuts(d):
    x,y=d[0]
    h,w=y.shape
    a,b=x.shape
    if x.shape==y.shape and x.any() and y.any():
        i,j=np.argwhere(y).min(0)-np.argwhere(x).min(0)
        yield lambda g:fit_geometry__shift(g,i,j)
        return
    if h>a or w>b:
        return
    # Learn offsets for regular sampling and crops anchored at the origin.
    m,n=a//h,b//w
    for i,j in product(range(m),range(n)):
        if np.array_equal(x[i::m,j::n],y):
            yield lambda g,i=i,j=j:g[i::m,j::n]
    yield lambda g:g[:len(g)-a+h,:g.shape[1]-b+w]
    yield lambda g:g[:len(g)-a+h,b-w:]
    yield lambda g:g[:h,:w]

def select(g,k):
    parts=list(fit_objects__regions(g,"color"))
    if parts:
        if k<2:
            items=[(a,b) for a,b in parts if np.array_equal(a,a[::-1]) or np.array_equal(a,a[:,::-1])]
            if len(items)==1:
                return items[0][0] if k==0 else items[0][1][1:-1,1:-1]
        else:
            box=min(parts,key=lambda p:np.count_nonzero(p[0]))[1]
            return box if k==2 else box[1:-1,1:-1]

def selections(d):
    return (partial(select,k=i) for i in range(4))

def zoom(g,n):
    return g.repeat(n,0).repeat(n,1)

def prefix(g,n):
    if n and max(g.shape)*n<=30:
        return np.kron(np.arange(n*n).reshape(n,n)<np.count_nonzero(g),g)

def layouts(d):
    x,y=d[0]
    if x.size>=y.size:
        return
    # Rotation/reflection order per tile, repeated masks, and dynamic sizing.
    if all(len(g)==g.shape[1] for g,_ in d):
        yield lambda g:np.block([[g,np.rot90(g,-1)],[np.rot90(g),g[::-1,::-1]]])
    yield lambda g:np.block([[g[::-1,::-1],g[::-1]],[g[:,::-1],g],[g[::-1,::-1],g[::-1]]])
    yield lambda g:zoom(g,len(set(g.flat)-{0}))
    yield lambda g:prefix(g,g.size-np.count_nonzero(g))
    for k in ("nonzero","mode","halves",*np.unique(x)):
        yield partial(expand__stamp,mask=k,mode="copy")

def choices(d):
    same=all(a.shape==b.shape for a,b in d)
    if not same:
        yield from spatial(d)
        if all(a.size>b.size for a,b in d):
            yield from reduce__rules(d)
    if all(a.shape[0]>=b.shape[0] and a.shape[1]>=b.shape[1] for a,b in d):
        yield from extract__programs(d)
    if same:
        yield from motifs_RULES
        yield from paths_RULES.values()
        yield from completion_RULES
        yield from dynamics__RULES
        yield from relations__rules(d)
        yield from structures__programs(d)
        yield from propagate__RULES
        yield from restore__rules(d)
    else:
        yield completion__frequent

    # Fixed grid operations and the fitted families.
    crop=objects_crop_foreground
    scale=lambda g:zoom(g,2)
    tile=lambda g:np.tile(g,(1,2))
    mirror=lambda g:np.vstack((g[::-1],g))
    flip=np.fliplr
    swap=patterns__swap
    yield from (flip,np.transpose,np.rot90,lambda g:g[::-1,::-1],scale,
        lambda g:zoom(g,3),tile,lambda g:np.hstack((g,g[:,::-1])),lambda g:np.vstack((g,g[::-1])),
        mirror,lambda g:np.pad(g,((0,len(g)),(0,g.shape[1])),mode="symmetric"),crop,
        lambda g:objects__extract(g,objects__colors(g),max),
        lambda g:objects__extract(g,objects__colors(g),min),
        lambda g:patterns__frequency(g,np.max,g.shape),patterns__compress,
        lambda g:patterns__gravity(g,0,True),lambda g:patterns__gravity(g,0,False))
    for family in (colors,draws,panels,cuts,selections):
        yield from family(d)

    # Restricted composition grammar. Each fitted ending learns from the
    # intermediate grids of this puzzle alone.
    for first,last in ((flip,crop),(scale,crop),(crop,tile),(crop,mirror),
                       (crop,swap),(crop,patterns__compress)):
        yield partial(spatial__then,first=first,second=last)
    for first,family in ((geometry__strip_border,colors),
        (crop,cuts),(swap,colors),
        (lambda g:swap(g,True),selections),
        (lambda g:patterns__frequency(objects_remove_isolated(g),np.min),colors)):
        yield from compose(d,first,family)
    yield from layouts(d)
    for family in (induce_objects_candidates,induce_candidates):
        yield from family(d).values()

def play(train,grid):
    d=[(np.array(e["input"]),np.array(e["output"])) for e in train]
    for f in choices(d):
        if all(np.array_equal(f(x),y) for x,y in d):
            z=f(np.array(grid))
            if z is not None:
                return z.tolist()

if __name__=="__main__":
    import json,sys
    def predict(task):
        return [play(task["train"],q["input"]) for q in task["test"]]
    data=json.load(sys.stdin)
    print(json.dumps(predict(data) if isinstance(data,dict) else list(map(predict,data))))
"""


class Link(ast.NodeTransformer):
    """Qualify top-level definitions and resolve the package imports statically."""

    def __init__(self, module, body):
        self.module = module
        self.names = {}
        for node in body:
            if isinstance(node, ast.FunctionDef):
                self.names[node.name] = module + "_" + node.name
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    self.names[target.id] = module + "_" + target.id
            if isinstance(node, ast.ImportFrom) and node.level and node.module:
                for alias in node.names:
                    self.names[alias.asname or alias.name] = (
                        node.module + "_" + alias.name
                    )

    def visit_Name(self, node):
        node.id = self.names.get(node.id, node.id)
        return node

    def visit_FunctionDef(self, node):
        node.name = self.names.get(node.name, node.name)
        return self.generic_visit(node)

    def visit_For(self, node):
        # These loops no longer need the human-readable rule descriptions.
        if (
            isinstance(node.target, ast.Tuple)
            and isinstance(node.iter, ast.Tuple)
            and all(
                isinstance(pair, ast.Tuple) and len(pair.elts) == 2
                for pair in node.iter.elts
            )
            and ast.unparse(node.target) == "(name, fn)"
            and self.module in {"relations", "restore"}
        ):
            node.target = node.target.elts[1]
            node.iter.elts = [pair.elts[1] for pair in node.iter.elts]
        return self.generic_visit(node)

    def visit_Assign(self, node):
        # The reduction generator no longer emits its formatted labels.
        if self.module == "reduce" and ast.unparse(node.targets[0]) == "params":
            return None
        return self.generic_visit(node)

    def visit_Yield(self, node):
        if self.module in (
            "extract",
            "reduce",
            "relations",
            "restore",
            "structures",
        ) and isinstance(node.value, ast.Tuple):
            node.value = node.value.elts[-1]
        return self.generic_visit(node)

    def visit_YieldFrom(self, node):
        if self.module == "structures" and isinstance(node.value, ast.Call):
            node.value = ast.Tuple(node.value.func.value.values, ast.Load())
        return self.generic_visit(node)


def link():
    imports = {}
    statements = []
    for module in MODULES:
        body = ast.parse((ROOT / (module + ".py")).read_text()).body
        qualify = Link(module, body)
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not getattr(node, "level", 0):
                    if isinstance(node, ast.ImportFrom) and node.module in imports:
                        target = imports[node.module]
                        existing = {n.name for n in target.names}
                        target.names.extend(
                            n for n in node.names if n.name not in existing
                        )
                    else:
                        imports[getattr(node, "module", ast.unparse(node))] = node
            elif not isinstance(node, ast.Expr) or isinstance(node.value, ast.Call):
                statements.append(qualify.visit(node))
    statements.extend(ast.parse(DRIVER).body)
    return ast.Module([*imports.values(), *statements], type_ignores=[])


def prune(tree):
    """Drop unreferenced helpers, registries and their transitive dependencies."""
    while True:
        uses = {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }

        def keep(n):
            if isinstance(n, ast.FunctionDef):
                return n.name in uses or n.name == "play"
            if isinstance(n, ast.Assign):
                return n.targets[0].id in uses
            return True

        kept = list(filter(keep, tree.body))
        if len(kept) == len(tree.body):
            return tree
        tree.body = kept


class ArrayOps(ast.NodeTransformer):
    """Use the shorter shared NumPy functions in place of array methods."""

    def visit_Call(self, node):
        fn = node.func
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr
            in ("min", "max", "all", "any", "argmax", "argmin", "copy", "sum", "ravel")
            and not (isinstance(fn.value, ast.Name) and fn.value.id == "np")
        ):
            node.args.insert(0, fn.value)
            fn.value = ast.Name("np", ast.Load())
        if isinstance(fn, ast.Attribute) and fn.attr == "sliding_window_view":
            node.func = ast.Name("sliding_window_view", ast.Load())
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr
            in (
                "any",
                "all",
                "min",
                "max",
                "argmax",
                "argmin",
                "sum",
                "count_nonzero",
                "repeat",
                "concatenate",
                "split",
                "stack",
                "take",
                "sort",
                "argsort",
            )
            and node.keywords
            and node.keywords[0].arg == "axis"
        ):
            node.args.append(node.keywords.pop(0).value)
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if node.attr == "shape":
            return ast.Call(
                ast.Attribute(ast.Name("np", ast.Load()), "shape", ast.Load()),
                [node.value],
                [],
            )
        return node

    def visit_FunctionDef(self, node):
        # The minifier keeps public positional argument names intact.
        names = {v.id for v in ast.walk(node) if isinstance(v, ast.Name)}
        for before, after in (("grid", "g"), ("demos", "d")):
            if after not in names and any(a.arg == before for a in node.args.args):
                for n in ast.walk(node):
                    if isinstance(n, ast.arg) and n.arg == before:
                        n.arg = after
                    if isinstance(n, ast.Name) and n.id == before:
                        n.id = after
        return self.generic_visit(node)


def shorten(tree):
    ArrayOps().visit(tree)
    # Factor repeated NumPy attribute lookups out of individual rules.
    uses = Counter(
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "np"
    )
    shared = [k for k, count in uses.items() if count >= 3]

    class Alias(ast.NodeTransformer):
        def visit_Attribute(self, n):
            if (
                isinstance(n.value, ast.Name)
                and n.value.id == "np"
                and n.attr in shared
            ):
                return ast.Name("numpy_" + n.attr, ast.Load())
            return self.generic_visit(n)

    Alias().visit(tree)
    index = next(
        i
        for i, n in enumerate(tree.body)
        if not isinstance(n, (ast.Import, ast.ImportFrom))
    )
    tree.body[index:index] = ast.parse(
        "\n".join("numpy_" + k + "=np." + k for k in shared)
    ).body
    return tree


def build():
    source = ast.unparse(ast.fix_missing_locations(shorten(prune(link()))))
    return python_minifier.minify(
        source,
        rename_globals=True,
        preserve_globals=["play"],
        remove_literal_statements=True,
        remove_asserts=True,
    )


if __name__ == "__main__":
    output = build()
    compile(output, "golf.py", "exec")
    # Keep formatters from expanding the deliberately dense generated source.
    header = "# fmt: off\n# ruff: noqa: E401,E402,E701,E702,E731,E741,F402\n"
    data = (header + output).encode()
    (ROOT / "golf.py").write_bytes(data)
    archive = ROOT / "golf.pyz"
    with ZipFile(archive, "w") as z:
        z.writestr(ZipInfo("__main__.py"), data, ZIP_DEFLATED, compresslevel=9)
    print(f"golf.py {len(data)} bytes, golf.pyz {archive.stat().st_size} bytes")
