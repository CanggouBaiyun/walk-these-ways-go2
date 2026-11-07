"""Nonblocking Linux evdev gamepad input, using only the standard library."""

import argparse
import fcntl
import glob
import os
import struct


EV_SYN = 0
EV_KEY = 1
EV_ABS = 3
SYN_REPORT = 0
SYN_DROPPED = 3
ABS_Y = 1
BTN_GAMEPAD = 0x130
DPAD_BUTTONS = {"up": 0x220, "down": 0x221, "left": 0x222, "right": 0x223}
INPUT_EVENT = struct.Struct("@llHHi")
ABS_INFO = struct.Struct("=6i")


def _read_ioctl(fd, number, size):
    # Linux _IOC(_IOC_READ, 'E', number, size).
    request = (2 << 30) | (size << 16) | (ord("E") << 8) | number
    buffer = bytearray(size)
    fcntl.ioctl(fd, request, buffer, True)
    return bytes(buffer)


def _device_name(fd):
    return _read_ioctl(fd, 0x06, 256).split(b"\0", 1)[0].decode(
        "utf-8", errors="replace"
    )


def _available_axes(fd):
    supported = _read_ioctl(fd, 0x20 + EV_ABS, 8)
    axes = {}
    for code in range(0x40):
        if supported[code // 8] & (1 << (code % 8)):
            info = ABS_INFO.unpack(_read_ioctl(fd, 0x40 + code, ABS_INFO.size))
            if info[1] < info[2]:
                axes[code] = info[:3]
    return axes


def resolve_yaw_axis(device, excluded=()):
    """Choose a valid right-stick pair from common RX/RY and Z/RZ layouts."""
    fd = os.open(str(device), os.O_RDONLY | os.O_NONBLOCK)
    try:
        axes = _available_axes(fd)
    finally:
        os.close(fd)
    for horizontal, vertical in ((3, 4), (2, 5)):
        if horizontal in axes and vertical in axes and horizontal not in excluded:
            return horizontal
    raise ValueError(
        "cannot identify right-stick axis; usable ABS codes: {}. "
        "Select it with --gamepad-yaw-axis CODE".format(sorted(axes))
    )


def discover_gamepads():
    """Return readable (event-device path, name) pairs with gamepad buttons."""
    devices = []
    for path in sorted(glob.glob("/dev/input/event*")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            keys = _read_ioctl(fd, 0x20 + EV_KEY, 96)
            if keys[BTN_GAMEPAD // 8] & (1 << (BTN_GAMEPAD % 8)):
                devices.append((path, _device_name(fd)))
        except OSError:
            continue
        finally:
            os.close(fd)
    return devices


class GamepadDisconnected(ConnectionError):
    pass


class LinuxGamepad:
    """Read stick axes together; unchanged input remains valid between events."""

    def __init__(self, device, axis=ABS_Y, deadzone=0.08, invert=True, axes=None, buttons=(), dpad=False):
        self.axes = tuple(dict.fromkeys((axis,) if axes is None else (axis, *axes)))
        if any(not 0 <= code <= 0x3F for code in self.axes):
            raise ValueError("gamepad axis must be a Linux ABS code in [0, 63]")
        if not 0.0 <= deadzone < 1.0:
            raise ValueError("gamepad deadzone must be in [0, 1)")
        if any(not 0 <= code <= 0x2FF for code in buttons):
            raise ValueError("gamepad buttons must be Linux KEY codes in [0, 767]")

        self.axis = axis
        self.deadzone = deadzone
        self.invert = invert
        self._pending = bytearray()
        self._needs_resync = False
        self._axis_info = {}
        self._button_values = dict.fromkeys(buttons, False)
        self._pressed_buttons = set()
        self._dpad_pairs = {}
        self._dpad_states = {}
        self._fd = os.open(str(device), os.O_RDONLY | os.O_NONBLOCK)
        try:
            self.name = _device_name(self._fd)
            supported = None
            if dpad:
                supported = _read_ioctl(self._fd, 0x20 + EV_KEY, 96)
                available = _available_axes(self._fd)
                if 0x10 in available and 0x11 in available:
                    self._dpad_pairs = {
                        0x10: (DPAD_BUTTONS["left"], DPAD_BUTTONS["right"]),
                        0x11: (DPAD_BUTTONS["up"], DPAD_BUTTONS["down"]),
                    }
                    self.axes = tuple(dict.fromkeys((*self.axes, 0x10, 0x11)))
                elif all(
                    supported[code // 8] & (1 << (code % 8))
                    for code in DPAD_BUTTONS.values()
                ):
                    self._button_values.update(dict.fromkeys(DPAD_BUTTONS.values(), False))
                else:
                    raise ValueError("gamepad has no usable HAT0 or directional buttons")
            self._refresh_axes()
            if self._button_values:
                if supported is None:
                    supported = _read_ioctl(self._fd, 0x20 + EV_KEY, 96)
                for code in self._button_values:
                    if not supported[code // 8] & (1 << (code % 8)):
                        raise ValueError("gamepad does not expose button {}; set --gamepad-reset-button CODE".format(code))
                self._refresh_buttons()
        except Exception:
            self.close()
            raise

    def _refresh_axes(self):
        for axis in self.axes:
            info = ABS_INFO.unpack(
                _read_ioctl(self._fd, 0x40 + axis, ABS_INFO.size)
            )
            value, minimum, maximum = info[:3]
            if minimum >= maximum:
                raise ValueError("gamepad axis {} has no usable range".format(axis))
            self._axis_info[axis] = [value, minimum, maximum]
            if axis in self._dpad_pairs:
                self._update_dpad(axis, emit=False)

    def _update_dpad(self, axis, emit=True):
        value, minimum, maximum = self._axis_info[axis]
        center = 0.5 * (minimum + maximum)
        state = int(value > center) - int(value < center)
        previous = self._dpad_states.get(axis, 0)
        self._dpad_states[axis] = state
        if emit and state != previous and state != 0:
            self._pressed_buttons.add(self._dpad_pairs[axis][0 if state < 0 else 1])

    def _refresh_buttons(self):
        if self._button_values:
            held = _read_ioctl(self._fd, 0x18, 96)  # EVIOCGKEY
            for code in self._button_values:
                self._button_values[code] = bool(held[code // 8] & (1 << (code % 8)))

    def consume_press(self, code):
        """Consume a press edge; holding a button does not repeatedly trigger it."""
        pressed = code in self._pressed_buttons
        self._pressed_buttons.discard(code)
        return pressed

    def consume_dpad(self):
        """Return a single new direction; discard ambiguous diagonal presses."""
        directions = [
            direction for direction, code in DPAD_BUTTONS.items()
            if self.consume_press(code)
        ]
        return directions[0] if len(directions) == 1 else None

    def read_axes(self):
        """Drain events once; return selected axes in hardware direction, in [-1, 1]."""
        if self._fd is None:
            raise GamepadDisconnected("gamepad is closed")

        try:
            while True:
                try:
                    data = os.read(self._fd, INPUT_EVENT.size * 64)
                except BlockingIOError:
                    break
                if not data:
                    raise GamepadDisconnected("gamepad event stream ended")
                self._pending.extend(data)

                complete = len(self._pending) // INPUT_EVENT.size * INPUT_EVENT.size
                for offset in range(0, complete, INPUT_EVENT.size):
                    _, _, kind, code, value = INPUT_EVENT.unpack_from(
                        self._pending, offset
                    )
                    if kind == EV_SYN and code == SYN_DROPPED:
                        self._needs_resync = True
                        self._pressed_buttons.clear()
                    elif self._needs_resync:
                        if kind == EV_SYN and code == SYN_REPORT:
                            self._refresh_axes()
                            self._refresh_buttons()
                            self._needs_resync = False
                    elif kind == EV_ABS and code in self._axis_info:
                        self._axis_info[code][0] = value
                        if code in self._dpad_pairs:
                            self._update_dpad(code)
                    elif kind == EV_KEY and code in self._button_values:
                        if value == 1 and not self._button_values[code]:
                            self._pressed_buttons.add(code)
                        self._button_values[code] = value != 0
                del self._pending[:complete]
        except OSError as error:
            self.close()
            raise GamepadDisconnected(str(error)) from error

        if self._needs_resync:
            return dict.fromkeys(self.axes, 0.0)

        result = {}
        for axis, (raw, minimum, maximum) in self._axis_info.items():
            center = 0.5 * (minimum + maximum)
            half_range = 0.5 * (maximum - minimum)
            value = max(-1.0, min(1.0, (raw - center) / half_range))
            result[axis] = 0.0 if abs(value) <= self.deadzone else (
                (1.0 if value > 0.0 else -1.0)
                * (abs(value) - self.deadzone) / (1.0 - self.deadzone)
            )
        return result

    def read_normalized(self):
        """Single-axis compatibility API, including the configured inversion."""
        value = self.read_axes()[self.axis]
        return -value if self.invert else value

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def main():
    parser = argparse.ArgumentParser(description="Find Linux gamepad event devices")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="list readable gamepads")
    mode.add_argument("--find-device", action="store_true", help="print a single device path")
    args = parser.parse_args()
    devices = discover_gamepads()
    if not devices:
        parser.exit(1, "No readable gamepad found; connect it and check input-device permissions.\n")
    if args.find_device:
        if len(devices) != 1:
            listing = "\n".join("{}  {}".format(*item) for item in devices)
            parser.exit(1, "Multiple gamepads found; select one with --gamepad-device:\n" + listing + "\n")
        print(devices[0][0])
    else:
        for path, name in devices:
            print("{}  {}".format(path, name))


if __name__ == "__main__":
    main()
