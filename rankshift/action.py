"""GitHub entry point. Run in isolated Python and never echo input data."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rankshift.checks import blocked, evaluate


def workspace_file(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError
    target = (root / path).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError
    return target


def main():
    env = os.environ
    try:
        root = Path(env["GITHUB_WORKSPACE"]).resolve(strict=True)
        files = [workspace_file(root, env["RS_" + key]) for key in ("QRELS", "BASELINE", "CANDIDATE")]
        required = env.get("RS_EVIDENCE")
        policy = env["RS_POLICY"]
        complete = env["RS_COMPLETE"]
        if policy not in ("regression", "loss", "either", "none") or complete not in ("true", "false"):
            raise ValueError
        report = evaluate(files, int(env["RS_K"]), complete == "true",
                          workspace_file(root, required) if required else None)
    except (OSError, KeyError, ValueError, RuntimeError, OverflowError):
        print("::error::Invalid Rankshift inputs. Check paths, policy and run files locally.")
        return 2

    counts = {
        "queries": report["queries"],
        "regressions": report["regressions"],
        "lost-pairs": report["lost_pairs"],
        "missing-required": report["missing_required"],
        "missing-baseline": report["missing"]["before"],
        "missing-candidate": report["missing"]["after"],
    }
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for key, count in counts.items():
            print(f"{key}={count}", file=output)
    summary = f"### Rankshift · top {report['k']}\n\n" + "\n".join(
        f"- {key.replace('-', ' ').capitalize()} — {value}" for key, value in counts.items()
    )
    print(summary)
    with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
        print(summary, file=output)
    if blocked(report, regression=policy in ("regression", "either"), loss=policy in ("loss", "either")):
        print("::error::Retrieval gate failed. Inspect lost and required evidence locally with Rankshift.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
