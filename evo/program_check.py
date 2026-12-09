"""The syntax check of agent-written code (a skill program, a practice world), the same in Sim2Sim
and Sim2Real: the imports, names and attributes such code may use.

This is a FIRST LINE, for clear refusal messages, and it is not tight (tests/test_program_check.py
lists what it is known to let through). Files and the network are kept out of reach by the sandboxed
process the code runs in (sandbox.py). The simulator's true state is too in Sim2Sim, where that
process does not hold it (sim2sim/boxed/; tests/sim2sim/test_sandbox.py runs refused programs all
the same). In Sim2Real a program shares its process with the simulation: there this check is the
only barrier between a program and the true state."""

import ast
import re

IMPORTS = (
    "math",
    "numpy",
    "scipy",
    "cv2",
    "itertools",
    "functools",
    "collections",
    "dataclasses",
    "typing",
    "heapq",
    "bisect",
    "statistics",
    "random",
    "time",
    "copy",
    "enum",
    "operator",
    "numbers",
    "abc",
    "__future__",
)
_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "exit",
    "quit",
    "memoryview",
    "__builtins__",
    "getattr",
    "setattr",
    "delattr",
}
_ATTRS = {
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "load",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "tofile",
    "memmap",
    "imread",
    "imwrite",
    "imshow",
    "waitKey",
    "VideoCapture",
    "VideoWriter",
    "FileStorage",
    "ctypeslib",
    "DataSource",
}
# (modules that the allowed libraries carry along: cv2.os, cv2.sys, ...)
_MODULE_ATTRS = {"os", "sys", "subprocess", "builtins", "importlib", "ctypes"}


def _refused_attr(name, own=False):
    """own: an attribute of self or cls, where a private name is the class's own."""
    private = name.startswith("_") and not own and name != "__init__"
    return name in _ATTRS or name in _MODULE_ATTRS or private


def _missing(tree, needs):
    """What the code must define and does not: a program's run, or a world's functions."""
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not needs:
        return [] if "run" in defined else ["it does not define run(robot, task)"]
    bad, has = [], defined & set(needs)
    if not has:
        bad.append(
            "it defines none of scene(scene, rng), robot(robot, rng, kit), goal(scene, rng) "
            "and success(state)"
        )
    if "goal" in needs and ("goal" in has) != ("success" in has):
        bad.append(
            "goal(scene, rng) and success(state) come together: a task of the world's own has "
            "its text and its check"
        )
    return bad


def check_program(code, needs=None):
    """-> the reasons this program is not run (none: []): it must parse, define run(robot, task) and
    keep the rules. needs: a world file's code instead, which defines at least one of these
    functions (and, where a world can have a task of its own, goal and success together)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"line {e.lineno}: syntax error: {e.msg}"]
    bad = _missing(tree, needs)
    for n in ast.walk(tree):
        at = f"line {getattr(n, 'lineno', '?')}: "
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            if isinstance(n, ast.ImportFrom) and n.level:
                bad.append(at + "relative import")
            bad += [at + f"import of {m}" for m in mods if m.split(".")[0] not in IMPORTS]
            if isinstance(n, ast.ImportFrom):  # (from numpy import load: the attribute rules)
                bad += [at + f".{a.name} is not allowed" for a in n.names if _refused_attr(a.name)]
        elif isinstance(n, ast.Name) and n.id in _NAMES:
            bad.append(at + f"{n.id} is not allowed")
        elif (
            isinstance(n, ast.Name)
            and n.id in ("self", "cls")
            and isinstance(n.ctx, (ast.Store, ast.Del))
        ):
            bad.append(at + f"{n.id} cannot be assigned to (it is a method's first argument only)")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and any(
            a.arg in ("self", "cls")
            for a in (n.args.posonlyargs + n.args.args)[1:]
            + n.args.kwonlyargs
            + [x for x in (n.args.vararg, n.args.kwarg) if x]
        ):
            bad.append(at + "self / cls can only be a function's first argument")
        elif isinstance(n, ast.Attribute):
            own = isinstance(n.value, ast.Name) and n.value.id in ("self", "cls")
            if _refused_attr(n.attr, own):
                bad.append(at + f".{n.attr} is not allowed")
        elif (
            isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and re.fullmatch(r"__\w+__", n.value)
        ):
            bad.append(at + f"the string {n.value!r} is not allowed")
    return bad[:12]
