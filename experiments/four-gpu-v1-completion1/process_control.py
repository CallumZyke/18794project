import os
from pathlib import Path
import signal
import subprocess
import time
ACTIVE_CHILDREN={}
PROC_ROOT=Path("/proc")
def live_group_members(pgid):
    """Read Linux process state; an exited leader says nothing about its group."""
    members = []
    for directory in PROC_ROOT.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            stat = (directory / 'stat').read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue  # A process can disappear during this read-only scan.
        # comm can contain spaces and closing parentheses; fields after its final
        # ')' start with state (field 3), ppid (4), pgrp (5), and session (6).
        fields = stat.rsplit(')', 1)[1].split()
        if int(fields[2]) == pgid and fields[0] != 'Z':
            members.append(int(directory.name))
    return sorted(members)

def stop_owned(child):
    if ACTIVE_CHILDREN.get(child.pid) is not child:
        raise ValueError('Refusing to signal an unregistered process group')
    # The leader can exit while a scoring descendant remains in its owned group.
    # Always address that registered PGID, never infer group liveness from poll().
    deadline = time.monotonic() + 15
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=min(1, max(0, deadline - time.monotonic())))
    except subprocess.TimeoutExpired:
        pass
    if live_group_members(child.pid):
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    while True:
        leader_exited = child.poll() is not None  # Reap a zombie group leader.
        members = live_group_members(child.pid)
        if not members and leader_exited:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('Owned process group did not stop within 15 seconds: '
                               + str(child.pid) + '; active members=' + str(members))
        time.sleep(min(0.05, remaining))
