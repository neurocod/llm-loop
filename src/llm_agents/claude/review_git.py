"""Review-only Bash PreToolUse hook. Leave approvals to Claude and the host gate."""
import json
import re
import shlex
import sys

SNAPSHOT_READS = (
    "Use `git cat-file blob HASH:path` for raw contents or "
    "`git blame --no-textconv -L 10,20 HASH -- path` for annotated lines."
)

# Read by the reviewer and, through the denial summary, by its caller. The
# summary cuts the middle of a reason past 300 characters, so keep it short.
EXPERIMENT = (
    "If a finding needs an experiment, describe it in the report. The caller can run it "
    "with `--profile configured` in a separate clone or free worktree."
)


def _split_with_operators(command: str, operators: str) -> list[str]:
    # Treating operators as whitespace changes the split only outside quotes and escapes.
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.whitespace += operators
    return list(lexer)


def reminder(command: str) -> str:
    # Prefer a short denylist over a growing allowlist. Remind cooperative
    # reviewers how to follow the workflow (e.g. how changes land on master).
    # Deliberate attempts to bypass these reminders are outside their scope.
    usage = "Use one read-only Git command per call, or use Read, Glob or Grep."
    try:
        words = shlex.split(command)
        if _split_with_operators(command, ";&|<>") != words:
            # For advice only, treat logical OR like AND. Preserve escapes
            # first so a literal bar followed by a pipe stays a pipe.
            hint_input = re.sub(r"(\\.)|\|\|", lambda m: m[1] or "&&", command)
            if (words[:1] == ["git"]
                    and _split_with_operators(hint_input, "|<>") != shlex.split(hint_input)):
                return usage + " " + SNAPSHOT_READS
            return usage
    except ValueError:
        return usage
    if words and words[0] != "git":
        return usage + " " + EXPERIMENT
    if not words or "\n" in command.strip():
        return usage
    args = words[1:]
    while args and args[0].startswith("-"):
        args = args[2:] if args[0] in ("-C", "-c", "--git-dir", "--work-tree") else args[1:]
    if not args:
        return ""
    verb, *options = args
    if "--" in options:
        options = options[:options.index("--")]
    if verb in {"push", "merge", "rebase", "pull", "cherry-pick"}:
        return "Leave publication and landing to the orchestrator using the project's landing process."
    if verb == "worktree" and options[:1] != ["list"]:
        advice = "Use git worktree list and leave checkout management to the orchestrator."
        return advice + " " + EXPERIMENT if options[:1] == ["add"] else advice
    if verb == "stash" and options[:1] not in (["list"], ["show"]):
        return "Inspect changes with git diff and leave the working tree intact."
    if verb in {"branch", "tag"} and set(options) & {"-d", "-D", "-m", "-M", "-f", "--delete", "--move"}:
        return "Use git branch --list or git tag --list to inspect refs without changing them."
    if verb in {"add", "commit", "am", "apply", "checkout", "switch", "restore",
                "reset", "revert", "clean", "rm", "mv", "clone", "init", "fetch"}:
        return ("Review only. Report the proposed change and leave edits and commits to the author. "
                + EXPERIMENT)
    if "--textconv" in options:
        return "Avoid --textconv because it can launch a helper. " + SNAPSHOT_READS
    if any(opt == "--output" or opt.startswith("--output=") or opt == "--ext-diff"
           or verb == "grep" and opt.startswith(("-O", "--open-files-in-pager")) for opt in options):
        return "Read Git output directly without writing files or launching helpers."
    return ""


if __name__ == "__main__":
    reason = reminder(json.load(sys.stdin.buffer)["tool_input"]["command"])
    if reason:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse", "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }}))
