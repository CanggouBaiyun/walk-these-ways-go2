"""Crisp 2D replay information in a mouse-transparent X11 child window."""

import ctypes as ct
from collections import deque
import math
import os
import time
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont


class _XImage(ct.Structure):
    # Public XImage prefix from Xlib.h; its function table follows these fields.
    _fields_ = [
        ("width", ct.c_int), ("height", ct.c_int), ("xoffset", ct.c_int),
        ("format", ct.c_int), ("data", ct.c_void_p), ("byte_order", ct.c_int),
        ("bitmap_unit", ct.c_int), ("bitmap_bit_order", ct.c_int),
        ("bitmap_pad", ct.c_int), ("depth", ct.c_int),
        ("bytes_per_line", ct.c_int), ("bits_per_pixel", ct.c_int),
        ("red_mask", ct.c_ulong), ("green_mask", ct.c_ulong),
        ("blue_mask", ct.c_ulong),
    ]


class _XWindowAttributes(ct.Structure):
    _fields_ = [
        ("x", ct.c_int), ("y", ct.c_int), ("width", ct.c_int),
        ("height", ct.c_int), ("border_width", ct.c_int), ("depth", ct.c_int),
        ("visual", ct.c_void_p), ("root", ct.c_ulong), ("window_class", ct.c_int),
        ("bit_gravity", ct.c_int), ("win_gravity", ct.c_int), ("backing_store", ct.c_int),
        ("backing_planes", ct.c_ulong), ("backing_pixel", ct.c_ulong),
        ("save_under", ct.c_int), ("colormap", ct.c_ulong), ("map_installed", ct.c_int),
        ("map_state", ct.c_int), ("all_event_masks", ct.c_long),
        ("your_event_mask", ct.c_long), ("do_not_propagate_mask", ct.c_long),
        ("override_redirect", ct.c_int), ("screen", ct.c_void_p),
    ]


class ViewerHUD:
    def __init__(self):
        self._display = None
        self._image = None
        self._window = None
        self._last_update = 0.0
        self._key = None
        self._font = ImageFont.load_default(size=20)
        self._x = ct.CDLL("libX11.so.6")
        self._shape = ct.CDLL("libXext.so.6")
        self._libc = ct.CDLL(None)
        self._libc.malloc.argtypes = [ct.c_size_t]
        self._libc.malloc.restype = ct.c_void_p
        self._libc.free.argtypes = [ct.c_void_p]
        pointer, window, uint, integer = ct.c_void_p, ct.c_ulong, ct.c_uint, ct.c_int
        signatures = {
            "XOpenDisplay": (pointer, [ct.c_char_p]),
            "XDefaultRootWindow": (window, [pointer]),
            "XDefaultScreen": (integer, [pointer]),
            "XDefaultVisual": (pointer, [pointer, integer]),
            "XDefaultDepth": (integer, [pointer, integer]),
            "XQueryTree": (integer, [pointer, window, ct.POINTER(window), ct.POINTER(window), ct.POINTER(ct.POINTER(window)), ct.POINTER(uint)]),
            "XGetWindowAttributes": (integer, [pointer, window, ct.POINTER(_XWindowAttributes)]),
            "XInternAtom": (window, [pointer, ct.c_char_p, integer]),
            "XGetWindowProperty": (integer, [pointer, window, window, ct.c_long, ct.c_long, integer, window,
                                              ct.POINTER(window), ct.POINTER(integer), ct.POINTER(window),
                                              ct.POINTER(window), ct.POINTER(pointer)]),
            "XFree": (integer, [pointer]),
            "XCreateSimpleWindow": (window, [pointer, window, integer, integer, uint, uint, uint, window, window]),
            "XCreateGC": (pointer, [pointer, window, window, pointer]),
            "XMapRaised": (integer, [pointer, window]),
            "XResizeWindow": (integer, [pointer, window, uint, uint]),
            "XCreateImage": (ct.POINTER(_XImage), [pointer, pointer, uint, integer, integer, pointer, uint, uint, integer, integer]),
            "XPutImage": (integer, [pointer, window, pointer, ct.POINTER(_XImage), integer, integer, integer, integer, uint, uint]),
            "XDestroyImage": (integer, [ct.POINTER(_XImage)]),
            "XFlush": (integer, [pointer]),
            "XCloseDisplay": (integer, [pointer]),
        }
        for name, (result, args) in signatures.items():
            function = getattr(self._x, name)
            function.restype, function.argtypes = result, args
        self._shape.XShapeQueryExtension.argtypes = [pointer, ct.POINTER(integer), ct.POINTER(integer)]
        self._shape.XShapeCombineRectangles.argtypes = [pointer, window, integer, integer, integer, pointer, integer, integer, integer]
        self._shape.XShapeCombineRectangles.restype = None
        try:
            self._display = self._x.XOpenDisplay(None)
            if not self._display:
                raise RuntimeError("Cannot connect HUD to DISPLAY")
            event, error = integer(), integer()
            if not self._shape.XShapeQueryExtension(self._display, ct.byref(event), ct.byref(error)):
                raise RuntimeError("The X server has no SHAPE extension for the HUD")
            screen = self._x.XDefaultScreen(self._display)
            self._visual = self._x.XDefaultVisual(self._display, screen)
            self._depth = self._x.XDefaultDepth(self._display, screen)
            self._root = self._x.XDefaultRootWindow(self._display)
            self._pid_atom = self._x.XInternAtom(self._display, b"_NET_WM_PID", 0)
            self._clients_atom = self._x.XInternAtom(self._display, b"_NET_CLIENT_LIST", 0)
            # Capture existing windows BEFORE Isaac Gym creates this viewer.
            self._previous_windows = set(self._windows())
        except Exception:
            self.close()
            raise

    def _windows(self):
        pending = [(self._root, 0)]
        while pending:
            current, depth = pending.pop()
            root, parent = ct.c_ulong(), ct.c_ulong()
            children, count = ct.POINTER(ct.c_ulong)(), ct.c_uint()
            if self._x.XQueryTree(self._display, current, ct.byref(root), ct.byref(parent), ct.byref(children), ct.byref(count)):
                try:
                    for index in range(count.value):
                        child = int(children[index])
                        yield child
                        if depth < 8:
                            pending.append((child, depth + 1))
                finally:
                    if children:
                        self._x.XFree(children)

    def _property(self, window, atom):
        kind, count, remaining = ct.c_ulong(), ct.c_ulong(), ct.c_ulong()
        format_ = ct.c_int()
        data = ct.c_void_p()
        status = self._x.XGetWindowProperty(
            self._display, window, atom, 0, 4096, 0, 0,
            ct.byref(kind), ct.byref(format_), ct.byref(count),
            ct.byref(remaining), ct.byref(data),
        )
        try:
            if status != 0 or format_.value != 32 or not data.value:
                return ()
            # Xlib expands 32-bit properties into native unsigned longs.
            values = ct.cast(data, ct.POINTER(ct.c_ulong))
            return tuple(int(values[index]) for index in range(count.value))
        finally:
            if data.value:
                self._x.XFree(data)

    def _viewer_candidates(self, viewer_size):
        clients = set(self._property(self._root, self._clients_atom))
        visible = {}
        children_of = set()
        for window in self._windows():
            attributes = _XWindowAttributes()
            if not self._x.XGetWindowAttributes(self._display, window, ct.byref(attributes)):
                continue
            if attributes.window_class != 1 or attributes.map_state != 2:
                continue
            if attributes.width < 100 or attributes.height < 80:
                continue
            pid = self._property(window, self._pid_atom)
            visible[window] = (pid[0] if pid else None, (attributes.width, attributes.height))
        # GLFW can create/reuse its native window before create_viewer returns.
        # Match our process first, including windows present in the snapshot.
        owned = [window for window, (pid, _) in visible.items() if pid == os.getpid()]
        new_owned = [window for window in owned if window not in self._previous_windows]
        candidates = new_owned or owned or [window for window, (pid, _) in visible.items()
                                            if window not in self._previous_windows and pid is None]
        if viewer_size is not None:
            matching_size = [window for window in candidates if visible[window][1] == viewer_size]
            if matching_size:
                candidates = matching_size
        managed = [window for window in candidates if window in clients]
        if managed:
            candidates = managed
        # A WM frame and its client may have identical dimensions. Prefer the
        # innermost candidate, rather than attaching to the decoration frame.
        for window in candidates:
            root, parent = ct.c_ulong(), ct.c_ulong()
            children, count = ct.POINTER(ct.c_ulong)(), ct.c_uint()
            if self._x.XQueryTree(self._display, window, ct.byref(root), ct.byref(parent), ct.byref(children), ct.byref(count)):
                if parent.value in candidates:
                    children_of.add(parent.value)
                if children:
                    self._x.XFree(children)
        return [window for window in candidates if window not in children_of]

    def attach(self, viewer_size=None, poll_events=None):
        """Identify the process-owned client without assuming a window title."""
        deadline = time.monotonic() + 2.0
        candidates = []
        while time.monotonic() < deadline:
            if poll_events is not None:
                poll_events()
            candidates = self._viewer_candidates(viewer_size)
            if len(candidates) == 1:
                break
            time.sleep(0.02)
        if len(candidates) != 1:
            raise RuntimeError(
                f"Cannot identify viewer for HUD: pid={os.getpid()}, "
                f"size={viewer_size}, candidates={candidates}"
            )
        self._window = self._x.XCreateSimpleWindow(
            self._display, candidates[0], 16, 16, 450, 238, 0, 0, 0x101722,
        )
        self._gc = self._x.XCreateGC(self._display, self._window, 0, None)
        # Empty input shape: mouse movement/buttons/scroll reach the viewer.
        self._shape.XShapeCombineRectangles(self._display, self._window, 2, 0, 0, None, 0, 0, 0)
        self._x.XMapRaised(self._display, self._window)
        self._x.XFlush(self._display)

    def _render(self, rows):
        width = max(450, max(round(self._font.getlength(text)) for text, _ in rows) + 28)
        image = Image.new("RGB", (width, len(rows) * 30 + 28), "#101722")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, width - 1, image.height - 1), outline="#405168", width=1)
        for index, (text, color) in enumerate(rows):
            y = 14 + index * 30
            fill = tuple(round(channel * 255) for channel in color)
            if index == 3:
                for x, label in zip((170, 278, 386), ("VX", "VY", "WZ")):
                    draw.text((x, y), label, font=self._font, fill=fill, anchor="mt")
            elif index in (4, 5):
                label, *values = text.split()
                draw.text((14, y), label, font=self._font, fill=fill, anchor="lt")
                for x, value in zip((196, 304, 412), values):
                    draw.text((x, y), value, font=self._font, fill=fill, anchor="rt")
            else:
                draw.text((14, y), text, font=self._font, fill=fill, anchor="lt")
        return image

    def update(self, rows):
        now = time.monotonic()
        if now - self._last_update < 0.1:
            return
        key = tuple(rows)
        if key != self._key:
            image = self._render(rows)
            width, height = image.size
            if self._image is None or (self._image.contents.width, self._image.contents.height) != image.size:
                if self._image is not None:
                    self._x.XDestroyImage(self._image)
                    self._image = None
                data = self._libc.malloc(width * height * 4)
                if not data:
                    raise MemoryError("Cannot allocate HUD image")
                self._image = self._x.XCreateImage(self._display, self._visual, self._depth, 2, 0, data, width, height, 32, width * 4)
                if not self._image:
                    self._libc.free(data)
                    raise RuntimeError("Cannot create HUD image")
                info = self._image.contents
                if (info.bits_per_pixel, info.byte_order, info.red_mask, info.green_mask, info.blue_mask) != (32, 0, 0xFF0000, 0xFF00, 0xFF):
                    raise RuntimeError("HUD requires the standard little-endian X11 RGB visual")
                self._x.XResizeWindow(self._display, self._window, width, height)
            pixels = image.tobytes("raw", "BGRX")
            ct.memmove(self._image.contents.data, pixels, len(pixels))
            self._key = key
        if self._image is not None:
            info = self._image.contents
            self._x.XPutImage(self._display, self._window, self._gc, self._image, 0, 0, 0, 0, info.width, info.height)
            self._x.XFlush(self._display)
        self._last_update = now

    def close(self):
        if self._image is not None:
            self._x.XDestroyImage(self._image)
            self._image = None
        if self._display:
            # Closing this connection also frees its child window and GC.
            self._x.XCloseDisplay(self._display)
            self._display = None


class FootContactFrequency:
    """Single-leg cycle frequencies from debounced contacts, in SDK foot order."""

    def __init__(self, debounce_s=0.04, average_cycles=3, stale_after_s=2.0):
        self.debounce_s = debounce_s
        self.average_cycles = average_cycles
        self.stale_after_s = stale_after_s
        self.reset()

    def reset(self):
        self._contact: List[Optional[bool]] = [None] * 4
        self._candidate: List[Optional[bool]] = [None] * 4
        self._candidate_since = [0.0] * 4
        self._last_touchdown: List[Optional[float]] = [None] * 4
        self._periods = [deque(maxlen=self.average_cycles) for _ in range(4)]

    def update(self, time_s, contacts):
        # Contacts must persist for 40 ms on both edges. Timestamp the start of
        # the stable transition so debounce does not shift touchdown intervals.
        for foot, contact in enumerate(contacts):
            contact = bool(contact)
            if self._contact[foot] is None:
                # Initial ground contact is not a completed swing/landing.
                self._contact[foot] = self._candidate[foot] = contact
                self._candidate_since[foot] = time_s
            elif contact == self._contact[foot]:
                self._candidate[foot] = contact
                self._candidate_since[foot] = time_s
            else:
                if contact != self._candidate[foot]:
                    self._candidate[foot] = contact
                    self._candidate_since[foot] = time_s
                if time_s - self._candidate_since[foot] >= self.debounce_s - 1e-9:
                    self._contact[foot] = contact
                    if contact:
                        touchdown = self._candidate_since[foot]
                        previous = self._last_touchdown[foot]
                        if previous is not None:
                            self._periods[foot].append(touchdown - previous)
                        self._last_touchdown[foot] = touchdown

            previous = self._last_touchdown[foot]
            if previous is not None and time_s - previous > self.stale_after_s:
                self._last_touchdown[foot] = None
                self._periods[foot].clear()

        return [
            len(periods) / sum(periods) if periods else None
            for periods in self._periods
        ]


def replay_hud_rows(gait, commands, actual, height, gamepad, *, pitch=None,
                    body_height_reference=0.30, edit=None, buttons=None,
                    actual_frequency=None, gait_free=False):
    white, cyan, green = (0.92, 0.95, 1.0), (0.35, 0.85, 1.0), (0.45, 1.0, 0.65)
    amber = (1.0, 0.80, 0.35)
    selected = None if edit is None else edit["column"]
    pitch_actual = "--" if pitch is None else f"{-math.degrees(pitch):+.1f}"
    # The reference orientation reward uses -commands[:, 10] in its quaternion.
    # Display nose-up as positive for both command and measured Euler pitch.
    rows = [
        ("GO2 / " + ("GAMEPAD" if gamepad else "FIXED COMMAND"), cyan),
        ("          VX      VY      WZ", white),
        ("CMD   " + "  ".join(f"{v:+6.2f}" for v in commands[:3]), cyan),
        ("ACT   " + "  ".join(f"{v:+6.2f}" for v in actual), green),
        ("VX/VY: M/S   WZ: RAD/S", white),
    ]
    if gait_free:
        rows.insert(1, ("GAIT-FREE / VELOCITY ONLY", white))
        rows.extend((
            (f"BODY H ACT {height*100:.1f} CM", white),
            (f"PITCH UP+ ACT {pitch_actual} DEG", white),
        ))
    else:
        rows[1:1] = [
            (f"GAIT: {gait.upper()}  FREQ CMD: {commands[4]:.2f} HZ", amber if selected == 4 else white),
            (f"CMD WIDTH/LENGTH: {commands[12]*100:.1f} / {commands[13]*100:.1f} CM",
             amber if selected in (12, 13) else white),
        ]
        rows.extend((
            (f"BODY H CMD {(body_height_reference+commands[3])*100:.1f}  ACT {height*100:.1f} CM",
             amber if selected == 3 else white),
            (f"PITCH UP+ CMD {math.degrees(commands[10]):+.1f}  ACT {pitch_actual} DEG",
             amber if selected == 10 else white),
            (f"FOOT LIFT CMD {commands[9]*100:.1f} CM", amber if selected == 9 else white),
        ))
    if actual_frequency is not None:
        frequencies = " / ".join("--" if value is None else f"{value:.2f}" for value in actual_frequency)
        rows.extend((
            ("FREQ ACT FR / FL / RR / RL (HZ)", white),
            (frequencies, green),
        ))
    if gamepad:
        keys = buttons or dict(select="X", decrease="LB", increase="RB", slower="A", faster="B", reset="Y")
        if edit is not None:
            low, high = edit["bounds"]
            value = commands[edit["column"]]
            offset = body_height_reference if selected == 3 else 0.0
            scale, unit = (1.0, "HZ") if selected == 4 else (
                (180.0/math.pi, "DEG") if selected == 10 else (100.0, "CM")
            )
            value, low, high = ((v+offset)*scale for v in (value, low, high))
            rows.append((f"EDIT {edit['label']}: {value:.1f} [{low:.1f}..{high:.1f}] {unit}", amber))
            controls = f"{keys['decrease']}:-  {keys['increase']}:+"
            if keys.get("cycle", True):
                controls = f"{keys['select']}:NEXT  " + controls
            if keys.get("frequency", True):
                controls += f"  {keys['slower']}/{keys['faster']}:FREQ"
            rows.append((controls, cyan))
        footer = f"{keys['reset']}:RESET"
        if keys.get("gaits", True) and not gait_free:
            footer = "D-PAD:GAIT  " + footer
        rows.append((footer, white))
    return rows
