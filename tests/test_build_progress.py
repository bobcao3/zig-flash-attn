import errno
import os
import runpy
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryFile
from unittest.mock import patch


with patch("setuptools.setup"):
    backend = runpy.run_path(str(Path(__file__).resolve().parents[1] / "setup.py"))


class BuildProgressTests(unittest.TestCase):
    def test_draw_below_installer_across_pty_reads(self):
        def relay(*reads):
            output = BytesIO()
            with patch("os.read", side_effect=reads):
                backend["relay_zig"](-1, output)
            return output.getvalue()

        start, end = b"\x1b[?2026h", b"\x1b[?2026l"
        tree = b"\x1b[J[1/2] steps\n\r\x1bM"
        summary = b"\x1b[JBuild Summary\n"
        stream = (start + tree + end) * 2 + summary
        expected = (start + b"\r\n" + tree + b"\x1b[A" + end) * 2 + b"\r\n" + summary
        for split in range(1, len(stream)):
            self.assertEqual(relay(stream[:split], stream[split:], b""), expected, f"split {split}")

        output = relay(b"diagnostic\n" + start + b"partial", OSError(errno.EIO, "PTY closed"))
        self.assertEqual(output, b"\r\ndiagnostic\n")

    def test_report_failure_without_a_terminal(self):
        with (
            patch.dict(os.environ, ZIG=sys.executable),
            patch("builtins.open", side_effect=OSError(errno.ENXIO, "No terminal")),
            TemporaryFile() as log,
            redirect_stderr(log),
        ):
            with self.assertRaises(subprocess.CalledProcessError) as error:
                backend["run_zig"](
                    ["-c", "import sys; print('error', file=sys.stderr); sys.exit(7)"]
                )
            self.assertEqual(error.exception.returncode, 7)
            log.seek(0)
            self.assertEqual(log.read(), b"error\n")
