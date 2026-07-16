from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "Napkin Art"
ICON_DIR = Path(__file__).resolve().parent / "assets" / "icons"
FOLDED_NAPKIN_ART_ICON_PATH = Path(__file__).resolve().parent / "assets" / "branding" / "napkin-art-folded-icon.png"
WINDOWS_APP_ICON_PATH = ROOT / "launcher" / "windows" / "napkin-art.ico"
_native_app_icon_applied = False


def toolbar_icon_path(icon_name: str) -> Path:
    if icon_name == "assistant":
        return FOLDED_NAPKIN_ART_ICON_PATH
    return ICON_DIR / f"{icon_name}.png"


def native_icon_sizes_for_dpi(dpi: int) -> tuple[int, int]:
    """Return taskbar/Alt-Tab icon sizes, preserving Windows 11's 24 px taskbar glyph at 100%."""
    scale = max(96, int(dpi or 96)) / 96.0
    return round(48 * scale), round(24 * scale)


def _current_process_window(user32: ctypes.WinDLL, title: str) -> int:
    matches: list[int] = []
    process_id = os.getpid()
    enum_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @enum_callback
    def visit_window(hwnd: int, _lparam: int) -> bool:
        window_process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_process_id))
        if window_process_id.value != process_id:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, len(buffer))
        if buffer.value == title:
            matches.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(visit_window, 0)
    return matches[0] if matches else 0


def set_native_app_icon(window_title: str = APP_NAME) -> bool:
    """Apply Napkin Art's folded icon to the live Windows title-bar/taskbar window."""
    if os.name != "nt" or not WINDOWS_APP_ICON_PATH.is_file():
        return False

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    hwnd = _current_process_window(user32, window_title)
    if not hwnd:
        return False

    image_icon = 1
    load_from_file = 0x0010
    wm_seticon = 0x0080
    icon_small = 0
    icon_big = 1

    user32.LoadImageW.restype = wintypes.HANDLE
    user32.LoadImageW.argtypes = (
        wintypes.HINSTANCE,
        wintypes.LPCWSTR,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    )
    user32.SendMessageW.restype = wintypes.LPARAM
    user32.SendMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    dpi = 96
    get_dpi_for_window = getattr(user32, "GetDpiForWindow", None)
    if get_dpi_for_window is not None:
        get_dpi_for_window.restype = wintypes.UINT
        get_dpi_for_window.argtypes = (wintypes.HWND,)
        dpi = get_dpi_for_window(hwnd) or dpi
    big_size, small_size = native_icon_sizes_for_dpi(dpi)

    applied = False
    for icon_type, size in ((icon_big, big_size), (icon_small, small_size)):
        handle = user32.LoadImageW(
            None,
            str(WINDOWS_APP_ICON_PATH),
            image_icon,
            size,
            size,
            load_from_file,
        )
        if handle:
            user32.SendMessageW(hwnd, wm_seticon, icon_type, int(handle))
            applied = True
    return applied


def ensure_native_app_icon(window_title: str = APP_NAME) -> bool:
    """Retry until the native window exists, then avoid reloading icon handles."""
    global _native_app_icon_applied
    if not _native_app_icon_applied:
        _native_app_icon_applied = set_native_app_icon(window_title)
    return _native_app_icon_applied
