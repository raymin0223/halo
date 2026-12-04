"""Audit concrete, already executed edit and patch evidence in published SWE prefixes."""

import ast
import re
import shlex
from collections import defaultdict
from pathlib import PurePosixPath

import pyarrow.parquet as pq


def patch_signature(text):
    """Compare changed paths and lines, ignoring only context and hunk offsets."""
    changed = []
    for line in text.splitlines():
        if (
            line.startswith(("diff --git ", "new file mode ", "deleted file mode ", "old mode ", "new mode "))
            or line.startswith(("+", "-"))
            and not line.startswith(("+++", "---"))
        ):
            changed.append(line)
    return changed if any(line.startswith(("diff --git ",)) for line in changed) else []


def concrete_write(cmd, files):
    """Recognize unconditional Python write-open or direct edit invocation and its actual target."""

    def path_value(expr, values):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name):
            return values.get(expr.id)
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "Path"
            and len(expr.args) == 1
        ):
            return path_value(expr.args[0], values)
        return None

    def matched(path):
        return isinstance(path, str) and str(PurePosixPath(path.removeprefix("/testbed/"))) in files

    # Match an executed interpreter heredoc, never a code example inside echo/cat/grep.
    m = re.search(
        r"(?:^|&&\s*|;\s*|\n\s*)python(?:[\d.]*)\s+(?:-\s+)?<<\s*['\"]?(\w+)['\"]?\s*\n(.*?)\n\1(?:\n|$)", cmd, re.S
    )
    if m and not re.search(r"\bcd\s+(?!/testbed(?:\s|$))\S+", cmd[: m.start()]):
        try:
            tree = ast.parse(m[2])
        except SyntaxError:
            return False
        values = {}
        for statement in tree.body:
            if isinstance(statement, ast.Assign):
                val = path_value(statement.value, values)
                for dst in statement.targets:
                    if isinstance(dst, ast.Name):
                        values[dst.id] = val
            if isinstance(statement, ast.With):
                exprs = [item.context_expr for item in statement.items]
            elif isinstance(statement, ast.Expr):
                exprs = [statement.value]
            else:
                continue
            for expr in exprs:
                if not isinstance(expr, ast.Call):
                    continue
                fn = expr.func
                if (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in ("write_text", "write_bytes")
                    and matched(path_value(fn.value, values))
                ):
                    return True
                if isinstance(fn, ast.Name) and fn.id == "open" and expr.args:
                    mode = next(
                        (k.value for k in expr.keywords if k.arg == "mode"),
                        expr.args[1] if len(expr.args) > 1 else None,
                    )
                    if (
                        isinstance(mode, ast.Constant)
                        and isinstance(mode.value, str)
                        and any(v in mode.value for v in "wax")
                    ) and matched(path_value(expr.args[0], values)):
                        return True
    first = cmd.removeprefix("cd /testbed && ").strip()
    if first.startswith(("sed ", "perl ")):
        try:
            parts = shlex.split(first)
        except ValueError:
            return False
        if any(k.startswith("-") and "i" in k for k in parts[1:3]) and parts and matched(parts[-1]):
            return True
    return False


def attach(rows, shard):
    """Verify immutable source patches only for selected rows. Never expose them to the model."""
    targets = defaultdict(dict)
    for row in rows:
        targets[(row["upstream_harness"] == "mini-swe-agent", row["source_shard"])][row["source_row"]] = row
    for (mini, idx), wanted in targets.items():
        parquet = pq.ParquetFile(shard(idx, mini))
        offset = 0
        for batch in parquet.iter_batches(batch_size=256, columns=["metadata.model_patch", "trajectory_id"]):
            for rownum in wanted.keys() & range(offset, offset + len(batch)):
                row = wanted[rownum]
                raw = batch.slice(rownum - offset, 1).to_pylist()[0]
                if raw["trajectory_id"] != row["id"]:
                    raise ValueError("Trajectory provenance mismatch")
                patch = raw["metadata"]["model_patch"]["patch"] or ""
                sig = patch_signature(patch)
                files = set(re.findall(r"^\+\+\+ b/([^\n\t]+)", patch, re.M))
                exact = []
                writes = []
                selected = set(row["supervised_assistant_turns"])
                actions = {}
                turn = -1
                for m in row["messages"]:
                    if m["role"] == "assistant":
                        turn += 1
                        actions = {c["id"]: c["function"] for c in m["tool_calls"]}
                    elif m["role"] == "tool":
                        act = actions[m["tool_call_id"]]
                        if act["name"] != "terminal" or not m["content"].startswith("Exit code: 0\n"):
                            continue
                        cmd = act["arguments"]["command"]
                        if turn in selected and concrete_write(cmd, files):
                            writes.append(turn)
                        if (
                            re.fullmatch(r"(?:cd /testbed && )?git diff(?: --no-color)?(?: HEAD)?", cmd.strip())
                            and sig
                            and patch_signature(m["content"]) == sig
                        ):
                            exact.append(turn)
                row["successful_edit_pattern_turns"] = row.get(
                    "successful_edit_pattern_turns", row["supervised_edit_turns"]
                )
                row["supervised_edit_turns"] = sorted(set(writes))
                row["observed_resolved_diff_turns"] = sorted(set(exact))
            offset += len(batch)
