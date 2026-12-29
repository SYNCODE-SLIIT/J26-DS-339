"""Ask Windows not to slow this process down while it has no window (training only)."""
import ctypes, sys


def full_speed() -> bool:
    if sys.platform != "win32": return True
    class S(ctypes.Structure): _fields_ = [("v", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; h = ctypes.c_void_p(k.GetCurrentProcess()); s = S(1, 1, 0); a = k.SetPriorityClass(h, 0x8000); b = k.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s)); return bool(a and b)
