"""Specialize only fixed substitutions in the pinned IPA implementation. No result cache."""

import ast, inspect, re, hashlib
from pathlib import Path


def compiled_ipa(fn):
    if (
        hashlib.sha256(Path(inspect.getfile(fn)).read_bytes()).hexdigest()
        != "81731fc798405a31b8568fa5e1f7a3252bdeaff662debabc96485560487d84ec"
    ):
        raise RuntimeError("Unverified IPA version")
    scope = dict(fn.__globals__)
    tree = ast.parse(inspect.getsource(fn))
    env = {k: scope[k] for k in ("ACUTE", "GRAVE")}

    def value(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return value(node.left) + value(node.right)
        if isinstance(node, ast.Dict):
            return dict(zip(map(value, node.keys), map(value, node.values)))
        if isinstance(node, ast.List):
            return list(map(value, node.elts))
        raise KeyError(type(node))

    for x in tree.body[0].body:
        if isinstance(x, ast.AnnAssign):
            try:
                env[x.target.id] = value(x.value)
            except KeyError:
                pass

    def operation(pattern, rep, t):
        if isinstance(rep, str) and re.escape(pattern) == pattern and "\\" not in rep:
            return ast.Call(
                ast.Attribute(t, "replace", ast.Load()),
                [ast.Constant(pattern), ast.Constant(rep)],
                [],
            )
        name = "_rule" + str(len(scope))
        scope[name] = re.compile(pattern).sub
        return ast.Call(
            ast.Name(name, ast.Load()),
            [ast.Constant(rep) if isinstance(rep, str) else rep, t],
            [],
        )

    class Inline(ast.NodeTransformer):
        def visit_For(self, node):
            key = ast.unparse(node.iter)
            if key == "phonetic_chars_map":
                items = [v for row in env[key] for v in row.items()]
            elif key == "orthographic_replacements.items()":
                items = env["orthographic_replacements"].items()
            elif key == "voicing.items()":
                items = [
                    (a + "(" + env["voiced_obstruent"] + "+)", b + r"\1")
                    for a, b in env["voicing"].items()
                ]
            else:
                return self.generic_visit(node)
            return [
                ast.Assign(
                    [ast.Name("phonetic", ast.Store())],
                    operation(p, r, ast.Name("phonetic", ast.Load())),
                )
                for p, r in items
            ]

        def visit_Call(self, node):
            if (
                ast.unparse(node.func) == "re.sub"
                and len(node.args) == 3
                and not node.keywords
            ):
                try:
                    pattern = value(node.args[0])
                except KeyError:
                    return self.generic_visit(node)
                try:
                    rep = value(node.args[1])
                except KeyError:
                    rep = node.args[1]
                return operation(pattern, rep, node.args[2])
            return self.generic_visit(node)

    tree = ast.fix_missing_locations(Inline().visit(tree))
    exec(compile(tree, "<pinned IPA substitutions>", "exec"), scope)
    return scope[fn.__name__]
