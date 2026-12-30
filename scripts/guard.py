"""Keeps a benchmark from starving macOS of memory, and the Mac from sleeping during it.

Wired GPU memory cannot be swapped out. If a process wires nearly all RAM, watchdogd stops running and the kernel
panics after about 90 seconds. That happened twice with MLX, whose buffer cache is unlimited by default.

Usage: python3 scripts/guard.py run COMMAND...   (or guard.start() from Python)
"""
import ctypes, os, signal, subprocess, sys, time

MIN_FREE_PERCENT = 12  # about 6 GB of 48


def free_percent():
    value, size = ctypes.c_int(), ctypes.c_size_t(4)
    if ctypes.CDLL(None).sysctlbyname(b"kern.memorystatus_level", ctypes.byref(value), ctypes.byref(size), None, 0):
        raise OSError("cannot read kern.memorystatus_level")
    return value.value


def start(min_free=MIN_FREE_PERCENT):
    """Starts a separate process that kills this one when free memory falls below min_free percent."""
    if free_percent() < min_free:
        sys.exit(f"only {free_percent()}% of memory is free, not starting")
    # This Mac idle-sleeps after a minute, also in the middle of GPU work. caffeinate ends with this process.
    subprocess.Popen(["/usr/bin/caffeinate", "-is", "-w", str(os.getpid())])
    return subprocess.Popen([sys.executable, __file__, str(os.getpid()), str(min_free)])


def watch(pid, min_free):
    while os.getppid() == pid:  # the parent is gone once this changes
        level = free_percent()
        if level < min_free:
            os.kill(pid, signal.SIGKILL)
            print(f"guard: killed {pid}, only {level}% of memory was free", file=sys.stderr, flush=True)
            return
        time.sleep(0.05)


def run(command, min_free=MIN_FREE_PERCENT):
    if free_percent() < min_free:
        sys.exit(f"only {free_percent()}% of memory is free, not starting")
    child = subprocess.Popen(["/usr/bin/caffeinate", "-is", *command], start_new_session=True)
    try:
        while child.poll() is None:
            level = free_percent()
            if level < min_free:
                os.killpg(child.pid, signal.SIGKILL)
                sys.exit(f"guard: killed the command, only {level}% of memory was free")
            time.sleep(0.05)
    except BaseException:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
        raise
    return child.returncode


if __name__ == "__main__" and sys.argv[1] == "run":
    sys.exit(run(sys.argv[2:]))
elif __name__ == "__main__":
    watch(int(sys.argv[1]), int(sys.argv[2]))
