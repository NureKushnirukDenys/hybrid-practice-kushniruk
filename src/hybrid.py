"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer

Implemented parts:
    1. FORMALIZER_PROMPT - general modelling rules + two worked examples on puzzles that are NOT in any set;
    2. validate_ir()      - structural checks, a dry build with ir_solver.build() and a coverage check
                            against the answer format;
    3. solve()            - ONE retry with the error messages fed back to the model;
    4. run_solver()       - enumerates up to two solutions, so "unique" and "multiple" can be told apart;
    5. present()          - deterministic mapping of the solver assignment to the answer format for the
                            common answer shapes; the LLM-based translation is only a fallback.

See docs/ir.md for the IR format.
"""
import ast
import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none").
    `trace` keeps the attempts, so that failed runs can be analysed too."""

    def __init__(self, message: str, trace: Optional[dict] = None):
        super().__init__(message)
        self.trace = trace


class IRModel(BaseModel):
    """The IR itself (docs/ir.md)."""
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None


class Condition(BaseModel):
    condition: str = Field(max_length=300)   # the condition restated (one numbered condition or one hidden fact)
    expression: str = Field(max_length=600)  # its encoding in the expression language


class FormalizerOutput(BaseModel):
    """What the formalizer returns. Conditions come as (text, expression) pairs, so that the model translates
    the puzzle one condition at a time and every constraint stays traceable to the sentence it encodes.
    Field order matters: the model generates the fields in this order."""
    # Upper bounds are passed to Ollama as part of the JSON schema: they stop the small model from looping
    # (repeating the same condition until the 2048-token limit), which otherwise ends the run with an error.
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list, max_length=12)
    conditions: list[Condition] = Field(default_factory=list, max_length=40)
    objective: Optional[dict[str, str]] = None

    def to_ir(self) -> dict:
        ir = {"variables": self.variables, "all_different": self.all_different,
              "constraints": [c.expression for c in self.conditions]}
        if self.objective:
            ir["objective"] = self.objective
        return ir


# Compact IR description for the model. Kept consistent with ir_solver.py.
# Compact description of the formalizer output. The expression language is the one of ir_solver.py.
IR_SPEC = """Output format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},   integer variables and their domains
  "all_different": [["<name>", ...], ...],                               groups whose values must all differ
  "conditions": [{"condition": "<one condition in your own words>", "expression": "<expression>"}, ...],
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems
}
Every expression must be true. Expressions may use: integer numbers, variable names, + - * // %,
== != < <= > >=, and, or, not, abs(), parentheses. Nothing else (no strings, no if, no lists, no other functions).
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Variable names must be identifiers: letters, digits and underscores only, no spaces."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

# General modelling rules. Nothing here refers to a concrete puzzle of any problem set.
MODELLING_RULES = """How to encode:
- Name variables after the things in the answer format (spaces and dashes become "_"). Every name listed in
  the answer format must be a variable; for tables with keys "1", "2", ... every listed VALUE is a variable
  whose value is its row number.
- Positions, places, slots, days, times and orders are numbers 1..n in the natural order
  (Monday=1 ... Friday=5; front / left / first / earliest / lowest = 1).
- If the answer is a word from a list, number the words 1..n in the order they are listed in the answer format.
- Put every group of items that cannot share a value into "all_different" (all names, all drinks, ...).
  Never put 0/1 variables into "all_different".
- Wording -> expression:
  "A before / left of / in front of / earlier than / lower than B"  -> A < B
  "A after / right of / behind / later than / higher than B"        -> A > B
  "A immediately (directly, just) before / left of / in front of B" -> A + 1 == B
  "A immediately after / right of / directly behind B"              -> A == B + 1
  "next to / adjacent / neighbouring"                               -> abs(A - B) == 1
  "NOT next to"                                                     -> abs(A - B) != 1
  "exactly k people/things between A and B"                         -> abs(A - B) == k + 1
  "A is the largest / heaviest / oldest / last"                     -> A > B and A > C and ...
  "the person who has X has Y" / "X owner is Y" (same person)       -> X == Y
  "A and B must be on different days / places"                     -> A != B
  "A is not X" -> A != X;  "A is either X or Y" -> (A == X) or (A == Y);  "twice as old as" -> A == 2 * B
  "P or Q" -> (P) or (Q), never a sum;  "at least one" -> sum >= 1 (not == 1);  "at most two" -> sum <= 2;  "all of them" -> sum == n
- Only create variables for the things named in the answer format (plus helper variables if really needed).
- Values are always integers. Never write words or quotes in domains or expressions: use the numbers.
- Seats around a round table numbered 1..n: "next to" -> (A - B) % n == 1 or (B - A) % n == 1,
  "opposite" -> abs(A - B) == n // 2 (write the number), "immediately clockwise of B" -> A == B % n + 1.
- Two slots per day (morning, afternoon): slots are numbered 1..2*days in time order; the day of slot s is
  (s + 1) // 2 and morning means s % 2 == 1.
- Truth-tellers / liars (knights / knaves): one 0/1 variable per person, 1 = truth-teller. A statement S said
  by X becomes  X == (S). Count people with sums written out in full (there is no "sum" variable):
  "exactly two of us are knights" -> A + B + C == 2, "at most two of us are knaves" -> (1-A) + (1-B) + (1-C) <= 2,
  "if P then Q" -> (not (P)) or (Q),
  "all of us are knaves" -> A + B + C == 0, "A and B are of the same kind" -> A == B.
- Choosing items: one 0/1 variable per item (1 = chosen); "if A then B" -> A <= B; "not both" -> A + B <= 1.
- Digit puzzles: one variable per letter 0..9, all different; write each number as 1000*A + 100*B + 10*C + D.
- Facts everybody knows but the text does not state (the working week is Monday..Friday, the day before the
  weekend is Friday, month lengths, "the last one" is the largest number) must be added as conditions.
- If only some numbers are possible (listed years, ages, sizes), use {"values": [...]} with exactly those numbers.
- Use "objective" only if the question asks for the best, smallest, largest, minimum or maximum.
  "Smallest number of different values (colours, frequencies, rooms)": add a variable K, the condition X <= K
  for every variable X, and {"minimize": "K"}.
- Do not solve the puzzle, only encode it. Write one condition for every numbered condition of the puzzle."""

FEW_SHOT = """Example 1.
Puzzle: Three cats - Tom, Kit and Max - sit on steps 1 to 3 (step 1 is the lowest), one cat per step.
1. Max sits on the step directly below Kit. 2. Tom is not on the top step.
Answer format: map each of "Tom", "Kit", "Max" to its step (integer).
Output:
{"variables": {"Tom": [1, 3], "Kit": [1, 3], "Max": [1, 3]},
 "all_different": [["Tom", "Kit", "Max"]],
 "conditions": [{"condition": "Max is directly below Kit, so Max + 1 equals Kit", "expression": "Max + 1 == Kit"},
                {"condition": "Tom is not on step 3", "expression": "Tom != 3"}]}

Example 2.
Puzzle: On an island truth-tellers always tell the truth and liars always lie. Ann says: "Bob is a liar."
Bob says: "Exactly one of us two is a truth-teller."
Answer format: map each of "Ann", "Bob" to "truth-teller" or "liar".
Output:
{"variables": {"Ann": [0, 1], "Bob": [0, 1]},
 "all_different": [],
 "conditions": [{"condition": "Ann says Bob is a liar", "expression": "Ann == (Bob == 0)"},
                {"condition": "Bob says exactly one of the two is a truth-teller", "expression": "Bob == (Ann + Bob == 1)"}]}

Example 3 (a table: every listed value is a variable whose value is its row).
Puzzle: Three friends live in flats 1 to 3. Each has a different name and pet.
1. Ola lives next to the person who has a fish. 2. The person who has a dog lives in flat 1.
3. Ivo has a cat. 4. Pia lives somewhere to the left of Ivo.
Answer format: keys "1", "2", "3", values are objects with the keys "Name", "Pet". Use exactly these values -
Name: "Ola", "Ivo", "Pia"; Pet: "dog", "cat", "fish".
Output:
{"variables": {"Ola": [1, 3], "Ivo": [1, 3], "Pia": [1, 3], "dog": [1, 3], "cat": [1, 3], "fish": [1, 3]},
 "all_different": [["Ola", "Ivo", "Pia"], ["dog", "cat", "fish"]],
 "conditions": [{"condition": "Ola is next to the fish owner", "expression": "abs(Ola - fish) == 1"},
                {"condition": "the dog owner is in flat 1", "expression": "dog == 1"},
                {"condition": "Ivo and the cat owner are the same person", "expression": "Ivo == cat"},
                {"condition": "Pia is left of Ivo", "expression": "Pia < Ivo"}]}"""

FORMALIZER_PROMPT = """Translate the puzzle below into constraints. Do not solve the puzzle.

{ir_spec}

{rules}

{examples}

Now the real task.
Puzzle:
{text}
Answer format: {answer_format}
{feedback}
Return only the JSON."""


def _fill(template: str, **kw) -> str:
    # str.format() would choke on the JSON braces in the examples, so substitute placeholders explicitly.
    for k, v in kw.items():
        template = template.replace("{" + k + "}", v)
    return template


def formalize(problem: dict, feedback: Optional[str] = None) -> tuple:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt.
    Returns (ir, conditions) - the conditions keep the model's restatement next to each expression."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems and encode the puzzle again.\n" \
        if feedback else ""
    prompt = _fill(FORMALIZER_PROMPT, ir_spec=IR_SPEC, rules=MODELLING_RULES, examples=FEW_SHOT,
                   text=problem["text"], answer_format=problem.get("answer_format", ""), feedback=fb)
    parsed, raw = llm.ask_json(prompt, FormalizerOutput, system=SYSTEM)
    return parsed.to_ir(), [c.model_dump() for c in parsed.conditions]


# ---------------------------------------------------------------- answer-format parsing (generic)
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _key(s: str) -> str:
    """Normalised name used to match answer-format names with IR variable names."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _quoted(s: str) -> list:
    return re.findall(r'"([^"]+)"', s)


def parse_answer_format(fmt: str) -> dict:
    """Recognise the common answer shapes. Returns {"kind": ...} with the details, or {"kind": "other"}.

    kinds:
      "map"   - maps each of "<entity>", ... to an integer or to one of the listed words;
      "grid"  - keys "1".."n", each an object of attributes with listed values;
      "set"   - {"build": [...]} selection of items (left to the LLM fallback).
    """
    if "whose keys are" in fmt and "Use exactly these values" in fmt:
        head, values_part = fmt.split("Use exactly these values", 1)
        positions = _quoted(head.split("whose keys are", 1)[1].split("whose values are")[0])
        attrs = {}
        for m in re.finditer(r'(\w[\w ]*?):\s*((?:"[^"]+"(?:,\s*)?)+)', values_part):
            attrs[m.group(1).strip()] = _quoted(m.group(2))
        if positions and attrs:
            return {"kind": "grid", "positions": positions, "attrs": attrs}
    m = re.search(r"maps each (?:of )?(.*?) to (.*)$", fmt, re.S)
    if m:
        entities = _quoted(m.group(1))
        target = m.group(2)
        labels = _quoted(target)
        if entities:
            return {"kind": "map", "entities": entities, "labels": labels}
    if '"build"' in fmt:
        return {"kind": "set"}
    return {"kind": "other"}


# ---------------------------------------------------------------- deterministic repair
# Wording of a question that asks for an optimum (not "the largest digit" inside a condition).
OPTIMISATION_WORDS = re.compile(r"maximi[sz]|minimi[sz]|smallest number|largest number|fewest|as few as|"
                                r"as many as possible|\bbest\b|optimal|highest total|lowest total", re.I)


def normalize_ir(ir: dict, problem: dict) -> tuple:
    """Deterministic repair of frequent, purely syntactic slips of the small model.

    Only rewrites with an unambiguous meaning are made, every one is reported in the trace:
      * names that are not identifiers ("sci-fi", "Design review") are renamed (sci_fi, Design_review);
      * words instead of numbers: a domain of words becomes [1, n]; a quoted or bare answer word in an
        expression becomes its number (position in the answer-format list; knight/knave -> 1/0 on 0/1 variables);
      * a plain list of integers as a domain becomes {"values": [...]};
      * X == max(...) / X == min(...) ("X is the largest") is expanded into comparisons, sum([...]) into
        an addition;
      * all_different groups of one name are dropped; an objective is dropped when the puzzle does not
        ask for an optimum;
      * n answer items on exactly n positions without any all_different get the forgotten all_different;
      * a reference that differs from a declared variable only in case or "_" is mapped to that variable;
      * all_different over three or more 0/1 variables (always contradictory) is dropped.
    Returns (ir, notes)."""
    fmt = parse_answer_format(problem.get("answer_format", ""))
    labels = [_key(x) for x in fmt.get("labels") or []]
    numbering = {}
    notes = []
    variables = {}
    renames = {}
    for name in ir.get("variables", {}):
        if not _IDENT.match(name):                      # "sci-fi", "Design review", "1st" -> identifiers
            ident = re.sub(r"\W+", "_", name).strip("_") or "v"
            if ident[0].isdigit():
                ident = "v_" + ident
            renames[name] = ident
    for name, dom in ir.get("variables", {}).items():
        name = renames.get(name, name)
        vals = dom.get("values") if isinstance(dom, dict) else dom
        if isinstance(vals, list) and vals and all(isinstance(v, str) for v in vals) \
                and len(labels) == 2 and sorted(_key(v) for v in vals) == sorted(labels):
            numbering = {labels[0]: 1, labels[1]: 0}        # two-word answers (knight/knave) are 0/1 variables
            variables[name] = [0, 1]
            notes.append(f"domain of {name}: words {vals} -> [0, 1] ({fmt['labels'][0]} = 1)")
        elif isinstance(vals, list) and vals and all(isinstance(v, str) for v in vals):
            words = [_key(v) for v in vals]
            ref = labels if labels and all(w in labels for w in words) else words
            for i, w in enumerate(ref, 1):
                numbering.setdefault(w, i)
            idx = sorted(ref.index(w) + 1 for w in words)
            variables[name] = [idx[0], idx[-1]] if idx == list(range(idx[0], idx[-1] + 1)) else {"values": idx}
            notes.append(f"domain of {name}: words {vals} -> {variables[name]}")
        else:
            variables[name] = dom
    if len(labels) == 2 and variables and all(d == [0, 1] for d in variables.values()):
        numbering = {labels[0]: 1, labels[1]: 0}          # yes/no answers on 0/1 variables (knight=1, knave=0)
    for i, w in enumerate(labels, 1):
        numbering.setdefault(w, i)

    def repl(m):
        k = _key(m.group(2))
        return str(numbering[k]) if k in numbering else m.group(0)

    def rename(c):
        for old in sorted(renames, key=len, reverse=True):
            c = re.sub(r"(?<![\w-])" + re.escape(old) + r"(?![\w-])", renames[old], c)
        return c

    constraints = []
    for c in ir.get("constraints", []):
        new = re.sub(r"(['\"])(.*?)\1", repl, c) if isinstance(c, str) else c
        new = rename(new) if isinstance(new, str) else new
        if new != c:
            notes.append(f"{c} -> {new}")
        constraints.append(new)
    for old, ident in renames.items():
        notes.append(f"variable {old!r} renamed to {ident}")
    # A domain written as a plain list of more than two integers is an explicit value list.
    for name, dom in list(variables.items()):
        if isinstance(dom, list) and len(dom) > 2 and all(_is_int(v) for v in dom):
            variables[name] = {"values": sorted(set(dom))}
            notes.append(f"domain of {name}: {dom} -> values list")
    # "X == max(...)" / "X == min(...)" is not in the expression language, but it has an exact rewrite;
    # so has sum(...) of a list of variables.
    constraints = [_expand_min_max(_expand_sum(c, notes), notes) for c in constraints]

    # A reference that differs from a declared variable only in case or "_" (Teacher / teacher) means it.
    keymap = {}
    for name in variables:
        keymap.setdefault(_key(name), name)

    def fix_name(m):
        w = m.group(0)
        if w in variables or w in ("and", "or", "not", "abs", "min", "max"):
            return w
        if _key(w) in keymap:
            return keymap[_key(w)]
        if _key(w) in numbering:                         # a bare answer word (Kyiv) instead of its number
            return str(numbering[_key(w)])
        return w
    fixed = []
    for c in constraints:
        new = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", fix_name, c) if isinstance(c, str) else c
        if new != c:
            notes.append(f"{c} -> {new}")
        fixed.append(new)
    constraints = fixed
    groups_fixed = [[keymap.get(_key(renames.get(g, g)), g) if isinstance(g, str) else g for g in grp]
                    if isinstance(grp, list) else grp
                    for grp in ir.get("all_different", [])]

    # n answer items that each take one of exactly n positions (1..n) with no all_different at all:
    # the "one per place" condition was forgotten (it is part of every such puzzle), so add it.
    ents = [keymap.get(_key(e)) for e in fmt.get("entities", [])] if fmt["kind"] == "map" else []
    if ents and None not in ents and not groups_fixed and len(ents) > 2 \
            and (not fmt.get("labels") or len(fmt["labels"]) == len(ents)) \
            and all(variables[e] == [1, len(ents)] for e in ents):
        groups_fixed = [ents]
        notes.append(f"added all_different {ents}: {len(ents)} items on {len(ents)} positions")

    # 0/1 variables (yes/no, knight/knave) can never be pairwise different in groups of three or more:
    # such a group is a misuse of all_different, not a condition of the puzzle.
    groups = []
    for grp in groups_fixed:
        if isinstance(grp, list) and len(grp) > 2 and all(variables.get(g) == [0, 1] for g in grp):
            notes.append(f"dropped all_different {grp}: 0/1 variables cannot all differ")
        elif isinstance(grp, list) and len(grp) < 2:
            notes.append(f"dropped all_different {grp}: a group of one says nothing")
        else:
            groups.append(grp)
    out = dict(ir, variables=variables, all_different=groups, constraints=constraints)
    obj = ir.get("objective")
    if obj and not OPTIMISATION_WORDS.search(problem.get("text", "")):
        notes.append(f"dropped objective {obj}: the puzzle does not ask for a best/smallest/largest solution")
        out.pop("objective", None)
        obj = None
    if isinstance(obj, dict) and len(obj) == 1 and isinstance(next(iter(obj.values())), str):
        (sense, expr), = obj.items()
        new = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", fix_name, _expand_sum(rename(expr), notes))
        if new != expr:
            notes.append(f"objective {expr} -> {new}")
        out["objective"] = {sense: new}
    return out, notes


def _expand_sum(c, notes: list):
    """Rewrite  sum([a, b, c])  or  sum(a, b, c)  into  (a + b + c)."""
    if not isinstance(c, str) or "sum(" not in c:
        return c
    try:
        tree = ast.parse(c, mode="eval")
    except SyntaxError:
        return c

    class T(ast.NodeTransformer):
        def visit_Call(self, n):
            self.generic_visit(n)
            if isinstance(n.func, ast.Name) and n.func.id == "sum" and n.args:
                items = n.args[0].elts if len(n.args) == 1 and isinstance(n.args[0], (ast.List, ast.Tuple, ast.Set)) \
                    else n.args
                expr = items[0]
                for it in items[1:]:
                    expr = ast.BinOp(left=expr, op=ast.Add(), right=it)
                return expr
            return n
    new = ast.unparse(T().visit(tree))
    if new != c:
        notes.append(f"{c} -> {new}")
    return new


def _expand_min_max(c, notes: list):
    """Rewrite  X == max(a, b, ...)  into  X >= a and X >= b and ... (X is the largest); same for min.

    Works on the whole condition and on each part of a top-level "and". The model uses max/min to say
    "X is the largest/smallest", so the comparisons are kept and X need not be one of the arguments."""
    if not isinstance(c, str) or not re.search(r"\b(max|min)\(", c):
        return c
    try:
        tree = ast.parse(c, mode="eval").body
    except SyntaxError:
        return c

    def expand(node):
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)):
            return None
        l, r = node.left, node.comparators[0]
        if isinstance(l, ast.Call):
            l, r = r, l
        if not (isinstance(r, ast.Call) and isinstance(r.func, ast.Name) and r.func.id in ("max", "min") and r.args):
            return None
        x = ast.unparse(l)
        op = ">=" if r.func.id == "max" else "<="
        args = r.args[0].elts if len(r.args) == 1 and isinstance(r.args[0], (ast.List, ast.Tuple, ast.Set)) else r.args
        parts = [f"{x} {op} ({ast.unparse(a)})" for a in args if ast.unparse(a) != x]
        return " and ".join(parts) if parts else None

    parts = tree.values if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.And) else [tree]
    out, changed = [], False
    for p in parts:
        e = expand(p)
        changed |= e is not None
        out.append(e if e is not None else ast.unparse(p))
    if not changed:
        return c
    new = " and ".join(f"({o})" if len(parts) > 1 else o for o in out)
    notes.append(f"{c} -> {new}")
    return new


# ---------------------------------------------------------------- validation
def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_ir(ir: dict, problem: Optional[dict] = None) -> list:
    """Return a list of human-readable error messages; an empty list means the IR is valid.

    Checks: domains, names used in all_different / constraints / objective, allowed syntax (via a dry
    ir_solver build) and - when the problem is given - that every name from the answer format has a variable.
    """
    errors = []
    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        return ['"variables" must be a non-empty object {name: domain}.']

    for name, dom in variables.items():
        if not _IDENT.match(name):
            errors.append(f'Variable name "{name}" is not an identifier (use letters, digits, "_").')
        if isinstance(dom, dict):
            vals = dom.get("values")
            if not isinstance(vals, list) or not vals or not all(_is_int(v) for v in vals):
                errors.append(f'Domain of "{name}" must be {{"values": [integers]}}, got {json.dumps(dom)}.')
        elif isinstance(dom, list):
            if len(dom) != 2 or not all(_is_int(v) for v in dom):
                errors.append(f'Domain of "{name}" must be [lo, hi] with two integers, got {json.dumps(dom)}.')
            elif dom[0] > dom[1]:
                errors.append(f'Domain of "{name}" is empty: lo {dom[0]} > hi {dom[1]}.')
        else:
            errors.append(f'Domain of "{name}" must be [lo, hi] or {{"values": [...]}}, got {json.dumps(dom)}.')

    for grp in ir.get("all_different", []):
        if not isinstance(grp, list) or len(grp) < 2:
            errors.append(f"all_different group {json.dumps(grp)} must list at least two variable names.")
            continue
        for g in grp:
            if g not in variables:
                errors.append(f'all_different uses "{g}", which is not a declared variable.')

    for i, c in enumerate(ir.get("constraints", [])):
        if not isinstance(c, str) or not c.strip():
            errors.append(f"Constraint #{i + 1} must be a non-empty string expression.")

    obj = ir.get("objective")
    if obj is not None and (not isinstance(obj, dict) or len(obj) != 1
                            or next(iter(obj)) not in ("maximize", "minimize")):
        errors.append('objective must be {"maximize": "<expr>"} or {"minimize": "<expr>"}.')

    if errors:
        return errors

    # Dry build: every constraint must parse and use only declared variables / allowed syntax.
    try:
        _, _, conv = ir_solver.build({"variables": variables})
    except Exception as e:  # noqa: BLE001
        return [f"Cannot build the variables: {e}"]
    exprs = [("Constraint", c) for c in ir.get("constraints", [])]
    if obj:
        exprs.append(("Objective", next(iter(obj.values()))))
    for what, c in exprs:
        try:
            conv(ast.parse(c, mode="eval"))
        except SyntaxError:
            errors.append(f'{what} "{c}" is not a valid expression.')
        except Exception as e:  # noqa: BLE001
            errors.append(f'{what} "{c}": {e}.')

    if errors:
        return errors

    # Semantic checks that need no answer key.
    def dom_values(name):
        d = variables[name]
        return set(d["values"]) if isinstance(d, dict) else set(range(d[0], d[1] + 1))
    for grp in ir.get("all_different", []):
        union = set().union(*(dom_values(g) for g in grp))
        if len(union) < len(grp):
            errors.append(f"all_different {json.dumps(grp)} has {len(grp)} variables but only {len(union)} "
                          "possible values. Remove this group or fix the domains.")
    for c in ir.get("constraints", []):
        for node in ast.walk(ast.parse(c, mode="eval")):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
                l, r = node.left, node.comparators[0]
                if isinstance(r, ast.Name) and isinstance(l, ast.Constant):
                    l, r = r, l
                if isinstance(l, ast.Name) and isinstance(r, ast.Constant) and _is_int(r.value) \
                        and r.value not in dom_values(l.id):
                    errors.append(f'Constraint "{c}": {r.value} is not a possible value of {l.id} '
                                  f'(domain {json.dumps(variables[l.id])}).')

    # Coverage: the answer must be readable from the variables.
    if problem is not None:
        fmt = parse_answer_format(problem.get("answer_format", ""))
        names = {_key(v) for v in variables}
        if fmt["kind"] == "map":
            missing = [e for e in fmt["entities"] if _key(e) not in names]
        elif fmt["kind"] == "grid":
            missing = [v for vals in fmt["attrs"].values() for v in vals if _key(v) not in names]
        else:
            missing = []
        if missing:
            errors.append("These names from the answer format have no variable: " + ", ".join(missing) +
                          ". Declare one variable for each of them.")
    return errors


# ---------------------------------------------------------------- solving
def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR. Returns {"status": ..., "solutions": [...], "objective": ...}.

    Two solutions are enough to tell "unique" from "multiple": after the first solution the solver adds
    "not this assignment" and searches again; if it finds another one, the answer is not unique.
    """
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def _label(value: int, labels: list, domain) -> Optional[str]:
    """Map a solver value to a listed word. 0/1 domains with two words: 1 -> first word, 0 -> second."""
    if domain == [0, 1] and len(labels) == 2:
        return labels[0] if value == 1 else labels[1]
    if 1 <= value <= len(labels):
        return labels[value - 1]
    return None


def present_deterministic(problem: dict, ir: dict, sol: dict) -> Optional[dict]:
    """Map the assignment to the answer format without the LLM. Returns None if the shape is not recognised."""
    fmt = parse_answer_format(problem.get("answer_format", ""))
    by_key = {_key(k): k for k in sol}
    if fmt["kind"] == "map":
        out = {}
        for ent in fmt["entities"]:
            var = by_key.get(_key(ent))
            if var is None:
                return None
            if fmt["labels"]:
                lab = _label(sol[var], fmt["labels"], ir["variables"].get(var))
                if lab is None:
                    return None
                out[ent] = lab
            else:
                out[ent] = sol[var]
        return out
    if fmt["kind"] == "grid":
        out = {p: {} for p in fmt["positions"]}
        for attr, vals in fmt["attrs"].items():
            for v in vals:
                var = by_key.get(_key(v))
                if var is None:
                    return None
                k = sol[var]
                rows = fmt["positions"]
                pos = str(k) if str(k) in out else (rows[k - 1] if 1 <= k <= len(rows) else None)
                if pos is None or attr in out[pos]:
                    return None
                out[pos][attr] = v
        if any(len(row) != len(fmt["attrs"]) for row in out.values()):
            return None
        return out
    if fmt["kind"] == "set":
        # Items are listed in the text as "- <name> (<short name>): ..."; chosen items are 0/1 variables = 1.
        items = {}
        for line in problem["text"].splitlines():
            m = re.match(r"\s*[-*]\s*([^:]+):", line)
            if m:
                name = m.group(1).strip()
                items[_key(name)] = name
                for alias in re.findall(r"\(([^)]+)\)", name):
                    items.setdefault(_key(alias), name)
                items.setdefault(_key(re.sub(r"\s*\([^)]*\)", "", name)), name)
        chosen = []
        for var, val in sol.items():
            if ir["variables"].get(var) != [0, 1] or val != 1:
                continue
            k = _key(var[2:] if var.startswith("v_") else var)
            if k not in items:
                return None
            chosen.append(items[k])
        return {"build": chosen} if items else None
    return None


def present(problem: dict, ir: dict, result: dict) -> tuple:
    """Turn the solver result into the required answer format. Returns (answer, how).

    Deterministic mapping first; the LLM translation is a fallback for shapes the code does not recognise.
    Status and objective are always taken from the solver, never from the model.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump(), "deterministic"
    sol = result["solutions"][0]
    det = present_deterministic(problem, ir, sol)
    if det is not None:
        return Answer(status=status, solution=det, objective=result.get("objective")).model_dump(), "deterministic"
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(ir, ensure_ascii=False),
                                   assignment=json.dumps(sol, ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump(), "llm"


def _attempt(problem: dict, feedback: Optional[str]) -> dict:
    try:
        ir, conditions = formalize(problem, feedback)
    except llm.LLMError as e:
        return {"ir": None, "errors": [f"The output was not valid JSON in the required format: {e}"],
                "raw": e.raw}
    ir, notes = normalize_ir(ir, problem)
    att = {"ir": ir, "conditions": conditions, "errors": validate_ir(ir, problem)}
    if notes:
        att["repairs"] = notes
    return att


def conflicting_conditions(ir: dict) -> list:
    """For an unsatisfiable IR: a small set of constraints that cannot hold together (Z3 unsat core)."""
    import z3
    zv, _, conv = ir_solver.build({"variables": ir["variables"]})
    s = z3.Solver()
    s.set(":core.minimize", True)
    s.add(*ir_solver.build({"variables": ir["variables"], "all_different": ir.get("all_different", [])})[1])
    tracked = {}
    for i, c in enumerate(ir.get("constraints", [])):
        p = z3.Bool(f"c{i}")
        tracked[str(p)] = c
        s.assert_and_track(ir_solver._as_bool(conv(ast.parse(c, mode="eval"))), p)
    if s.check() != z3.unsat:
        return []
    return [tracked[str(p)] for p in s.unsat_core() if str(p) in tracked]


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced.

    At most ONE retry is made, either because the IR is invalid, or because it is contradictory (no solution
    at all): an encoding mistake is far more frequent than a puzzle without a solution, so the model is asked
    to re-check the conflicting conditions once. If the second encoding is contradictory too, "none" stands.
    """
    trace = {"attempts": []}

    att = _attempt(problem, None)
    trace["attempts"].append(att)
    if att["errors"]:                                   # retry because the IR is invalid
        att = _attempt(problem, "\n".join(f"- {e}" for e in att["errors"]))
        trace["attempts"].append(att)
        if att["errors"]:
            raise HybridError("invalid IR: " + "; ".join(att["errors"]), trace)

    try:
        result = run_solver(att["ir"])
        if result["status"] == "none" and len(trace["attempts"]) == 1:   # retry because the IR is contradictory
            core = conflicting_conditions(att["ir"])
            fb = ("- The conditions contradict each other, so there is no solution. Re-check that every "
                  "expression says exactly what the puzzle says." +
                  ("".join(f"\n- These cannot all be true together: {c}" for c in core) if core else ""))
            retry = _attempt(problem, fb)
            retry["reason"] = "the first IR had no solution: " + "; ".join(core)
            trace["attempts"].append(retry)
            if not retry["errors"]:
                att = retry
                result = run_solver(att["ir"])
    except ValueError as e:                      # the solver rejected the IR
        raise HybridError(f"solver rejected the IR: {e}", trace) from e
    ir = att["ir"]
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None}

    answer, how = present(problem, ir, result)
    trace["presentation"] = how
    return {"answer": answer, "trace": trace}
