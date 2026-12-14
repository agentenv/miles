"""Remote shell for exact-PID status and stop of a PRM-V6 ``torchrun`` (never pkill / pgrep / killall)."""

from __future__ import annotations

import dataclasses
import shlex

# A live torchrun must have started within this window before its pid file was written.
PIDFILE_START_SLACK_S = 300
STOP_REFUSED_RC = 3


@dataclasses.dataclass(frozen=True)
class NodeStatus:
    host: str
    node_rank: int
    state: str  # running | stopped | stale | unreachable | unknown
    detail: str = ""
    pid: int | None = None


def _remote_verify_prelude(pidfile: str, run_tag: str, node_rank: int, proc_root: str = "/proc") -> str:
    """Shell that sets ``pid``/``tst`` only for this run's live torchrun, else prints ``STATE=`` and exits.

    Checks, in order: a numeric PID in the pid file; ``/proc/<pid>`` exists; its argv has ``torchrun``, the
    exact argument ``--node_rank=<r>`` and the exact run tag argument; and its start time
    (``btime + starttime / CLK_TCK``) lies within ``[mtime - PIDFILE_START_SLACK_S, mtime + 5]`` of the pid
    file, which the process wrote itself right after it started. A recycled PID fails the last check.
    ``proc_root`` is ``/proc`` on a node; tests point it at a fake tree.
    """
    return (
        f"pf={shlex.quote(pidfile)}; tag={shlex.quote(run_tag)}; want={shlex.quote(f'--node_rank={node_rank}')}; "
        f"P={shlex.quote(proc_root.rstrip('/') or '/')}; "
        # /proc/<pid>/stat: field 22 is the start time, field 5 the process group; comm may hold spaces.
        'st() { sed "s/.*) //" "$P/$1/stat" 2>/dev/null | cut -d" " -f20; }; '
        'pgid_of() { sed "s/.*) //" "$P/$1/stat" 2>/dev/null | cut -d" " -f3; }; '
        'pid=$(cat "$pf" 2>/dev/null || true); '
        'case "$pid" in ""|*[!0-9]*) echo "STATE=stopped no pid in $pf"; exit 0;; esac; '
        'if [ ! -r "$P/$pid/cmdline" ]; then echo "STATE=stopped pid=$pid not running"; exit 0; fi; '
        "args=$(tr '\\0' '\\n' < \"$P/$pid/cmdline\"); "
        'if ! printf "%s\\n" "$args" | grep -q torchrun; then '
        f'echo "STATE=stale pid=$pid is not torchrun; refusing"; exit {STOP_REFUSED_RC}; fi; '
        'if ! printf "%s\\n" "$args" | grep -qxF -- "$want"; then '
        f'echo "STATE=stale pid=$pid is not $want; refusing"; exit {STOP_REFUSED_RC}; fi; '
        'if ! printf "%s\\n" "$args" | grep -qxF -- "$tag"; then '
        f'echo "STATE=stale pid=$pid is another run (no $tag); refusing"; exit {STOP_REFUSED_RC}; fi; '
        'tst=$(st "$pid"); hz=$(getconf CLK_TCK); btime=$(awk "/^btime/{print \\$2}" "$P/stat"); '
        'mt=$(date -r "$pf" +%s); start=$(( btime + tst / hz )); '
        f'if [ "$start" -gt $(( mt + 5 )) ] || [ $(( mt - start )) -gt {PIDFILE_START_SLACK_S} ]; then '
        'echo "STATE=stale pid=$pid started at $start, pid file written at $mt (PID reused); refusing"; '
        f"exit {STOP_REFUSED_RC}; fi; "
    )


def render_remote_status_script(pidfile: str, run_tag: str, node_rank: int, proc_root: str = "/proc") -> str:
    return _remote_verify_prelude(pidfile, run_tag, node_rank, proc_root) + 'echo "STATE=running pid=$pid"'


def render_remote_stop_script(
    pidfile: str, run_tag: str, node_rank: int, wait_s: int, proc_root: str = "/proc"
) -> str:
    """Verify (see :func:`_remote_verify_prelude`), ``SIGTERM`` that one PID, wait ``wait_s``, then ``SIGKILL``.

    torchrun's direct children (the trainer ranks, each leading its own session) are recorded with their start
    times before the ``SIGTERM``; escalation hits torchrun and each recorded rank only while it is still the
    same process (same start time), by its process group when it leads one, by PID otherwise.
    """
    return _remote_verify_prelude(pidfile, run_tag, node_rank, proc_root) + (
        'kids=""; for c in $(ps -o pid= --ppid "$pid" 2>/dev/null); do s=$(st "$c"); '
        'if [ -n "$s" ]; then kids="$kids $c:$s"; fi; done; '
        'same_proc() { [ -n "$2" ] && kill -0 "$1" 2>/dev/null && [ "$(st "$1")" = "$2" ]; }; '
        'any_alive() { if same_proc "$pid" "$tst"; then return 0; fi; '
        'for k in $kids; do if same_proc "${k%%:*}" "${k#*:}"; then return 0; fi; done; return 1; }; '
        'kill_hard() { if ! same_proc "$1" "$2"; then return 0; fi; '
        'if [ "$(pgid_of "$1")" = "$1" ]; then kill -KILL -- "-$1" 2>/dev/null || kill -KILL "$1" 2>/dev/null || true; '
        'else kill -KILL "$1" 2>/dev/null || true; fi; }; '
        'echo "SIGTERM pid=$pid ranks:$kids"; kill -TERM "$pid" 2>/dev/null || true; '
        f'i=0; while [ "$i" -lt {int(wait_s)} ] && any_alive; do sleep 1; i=$((i+1)); done; '
        'kill_hard "$pid" "$tst"; for k in $kids; do kill_hard "${k%%:*}" "${k#*:}"; done; '
        'echo "STATE=stopped pid=$pid after ${i}s"'
    )


def parse_status_line(host: str, node_rank: int, stdout: str) -> NodeStatus:
    line = next((ln for ln in reversed(stdout.splitlines()) if ln.startswith("STATE=")), "")
    if not line:
        return NodeStatus(host, node_rank, "unknown", stdout.strip()[-200:])
    head, _, detail = line[len("STATE=") :].partition(" ")
    pid = None
    if detail.startswith("pid="):
        token = detail[4:].split(" ", 1)[0]
        pid = int(token) if token.isdigit() else None
    return NodeStatus(host, node_rank, head, detail, pid)
