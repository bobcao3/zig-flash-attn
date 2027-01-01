import errno
import hashlib
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import sysconfig
from contextlib import ExitStack
from email.parser import Parser
from pathlib import Path
from typing import BinaryIO

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).parent

_TARGET_RE = re.compile(
    r"^(?P<arch>[^-]+)-(?P<os>[^.-]+)(?:\.[^-]+)?"
    r"(?:-(?P<abi>[^.]+)(?:\.(?P<major>\d+)\.(?P<minor>\d+)(?:\.\d+)?)?)?$"
)


def package_version() -> str:
    release_version = (ROOT / "VERSION").read_text().strip()
    release_tag = os.environ.get("ZIGFA_RELEASE_VERSION")
    if release_tag is not None:
        if release_tag.removeprefix("v") != release_version:
            raise RuntimeError("ZIGFA_RELEASE_VERSION must match VERSION")
        return release_version
    metadata = ROOT / "PKG-INFO"
    if metadata.is_file() and Parser().parsestr(metadata.read_text())["Version"] == release_version:
        return release_version
    sources = [
        ROOT / name
        for name in (
            "VERSION",
            "LICENSE",
            "README.md",
            "MANIFEST.in",
            "pyproject.toml",
            "setup.py",
            "build.zig",
            "build.zig.zon",
        )
        if (ROOT / name).is_file()
    ]
    sources.extend(
        path
        for path in (ROOT / "python" / "zigfa").rglob("*.py")
        if path.name != "_output_allocators.py"
    )
    sources.extend((ROOT / "python" / "zigfa").rglob("py.typed"))
    sources.extend((ROOT / "src").rglob("*.zig"))
    digest = hashlib.sha256()
    for path in sorted(sources, key=lambda p: p.relative_to(ROOT).as_posix()):
        for part in (path.relative_to(ROOT).as_posix().encode(), path.read_bytes()):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return f"{release_version}.dev0+s{digest.hexdigest()[:16]}"


def normalize_tag(tag: str) -> str:
    return tag.lower().replace("-", "_").replace(".", "_").replace(" ", "_")


def platform_tag() -> str:
    target = os.environ.get("ZIGFA_TARGET", "").strip()
    host_arch = platform.machine().lower()
    if not target:
        if sys.platform == "linux":
            libc_name, _ = platform.libc_ver()
            if libc_name == "glibc":
                return normalize_tag(f"manylinux_2_34_{host_arch}")
            return normalize_tag(f"linux_{host_arch}")
        return normalize_tag(sysconfig.get_platform())

    if target == "native":
        if sys.platform == "linux":
            return normalize_tag(f"linux_{host_arch}")
        return normalize_tag(sysconfig.get_platform())

    match = _TARGET_RE.match(target)
    if match is None:
        raise RuntimeError(f"cannot derive wheel platform tag from ZIGFA_TARGET={target!r}")
    arch = host_arch if match.group("arch") == "native" else match.group("arch")
    os_name = match.group("os")
    abi = match.group("abi") or ""
    major = match.group("major")
    minor = match.group("minor")
    if os_name == "linux":
        if abi.startswith("gnu") and major and minor:
            return normalize_tag(f"manylinux_{major}_{minor}_{arch}")
        if abi.startswith("musl") and major and minor:
            return normalize_tag(f"musllinux_{major}_{minor}_{arch}")
        return normalize_tag(f"linux_{arch}")
    return normalize_tag(f"{os_name}_{arch}")


def zig_arguments() -> list[str]:
    arguments = ["build", "--summary", "all"]
    if os.environ.get("ZIGFA_VERBOSE") == "1":
        arguments.append("--verbose")
    for option, variable in (
        ("ptxas", "PTXAS"),
        ("target", "ZIGFA_TARGET"),
        ("cpu", "ZIGFA_CPU"),
    ):
        value = os.environ.get(variable, "").strip()
        if value:
            arguments.append(f"-D{option}={value}")
    for value in filter(None, (v.strip() for v in os.environ.get("ZIGFA_SM", "").split(","))):
        arguments.append(f"-Dsm={value}")
    return arguments


def relay_zig(master: int, terminal: BinaryIO) -> None:
    # std.Progress returns to the first row of each synchronized update.
    start, end = b"\x1b[?2026h", b"\x1b[?2026l"
    pending = b""
    before_log = b"\r\n"
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError as error:
            if error.errno == errno.EIO:  # Linux reports PTY EOF as EIO.
                return
            raise
        if not chunk:
            return
        pending += chunk
        while pending:
            if pending.startswith(start):
                frame, marker, rest = pending[len(start) :].partition(end)
                if not marker:
                    break
                terminal.write(start + b"\r\n" + frame + b"\x1b[A" + end)
                pending = rest
                before_log = b"\r\n"
            else:
                stop = pending.find(start)
                if stop < 0:
                    stop = pending.rfind(b"\x1b")
                    if stop < 0 or not start.startswith(pending[stop:]):
                        stop = len(pending)
                if not stop:
                    break
                terminal.write(before_log + pending[:stop])
                pending = pending[stop:]
                before_log = b""
        terminal.flush()


def run_zig(arguments: list[str]) -> None:
    command = [os.environ.get("ZIG", "zig"), *arguments]
    with ExitStack() as stack:
        try:
            terminal = stack.enter_context(open("/dev/tty", "wb"))
            import fcntl
            import termios
            import tty

            master, slave = os.openpty()
            stack.callback(os.close, master)
            output = stack.enter_context(os.fdopen(slave, "wb"))
            try:
                tty.setraw(slave)
            except termios.error as error:
                raise OSError(*error.args) from error

            def resize(*_args) -> None:
                width, height = os.get_terminal_size(terminal.fileno())
                installer_rows = 4
                size = struct.pack("HHHH", max(3, height - installer_rows), width, 0, 0)
                fcntl.ioctl(master, termios.TIOCSWINSZ, size)

            resize()
            previous = signal.signal(signal.SIGWINCH, resize)
            stack.callback(signal.signal, signal.SIGWINCH, previous)
        except (OSError, ImportError, ValueError):
            stack.close()
            subprocess.run(command, cwd=ROOT, check=True, stdout=sys.stderr, stderr=sys.stderr)
            return

        with subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=output) as child:
            try:
                output.close()
                relay_zig(master, terminal)
                status = child.wait()
            except BaseException:
                child.kill()
                raise
            if status:
                raise subprocess.CalledProcessError(status, command)


def declared_cubin_names(installed: Path) -> list[str]:
    names: set[str] = set()
    for line in (installed / "kernels.manifest").read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        names.add(stripped.split()[0])
    for line in (installed / "ops.manifest").read_text().splitlines():
        stripped = line.strip()
        if not stripped.startswith("# targets "):
            continue
        parts = stripped.split()
        if len(parts) >= 4:
            names.add(parts[2])
    names.discard("sol_bw")
    return sorted(names)


class NativeDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class BinaryWheel(bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        if self.plat_name_supplied and self.plat_name:
            return ("py3", "none", normalize_tag(self.plat_name))
        return ("py3", "none", platform_tag())


class BuildKernels(build_py):
    def run(self) -> None:
        run_zig(zig_arguments())
        super().run()
        installed = ROOT / "zig-out"
        package_dest = Path(self.build_lib) / "zigfa"
        package_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(installed / "lib" / "libzigfa.so", package_dest / "libzigfa.so")

        cubin_dest = package_dest / "cubin"
        shutil.rmtree(cubin_dest, ignore_errors=True)
        cubin_dest.mkdir(parents=True)
        for name in declared_cubin_names(installed):
            shutil.copy2(installed / "cubin" / f"{name}.cubin", cubin_dest / f"{name}.cubin")
        for listing in ("kernels.manifest", "ops.manifest"):
            shutil.copy2(installed / listing, cubin_dest / listing)


setup(
    version=package_version(),
    distclass=NativeDistribution,
    cmdclass={"build_py": BuildKernels, "bdist_wheel": BinaryWheel},
)
