"""Entry point for `python -m slm_sim.gui` and `slm-gui` console script."""

from __future__ import annotations

import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from .main_window import MainWindow
from .workers import configure_windows_gui_parallel


def main(argv: list[str] | None = None) -> int:
    configure_windows_gui_parallel()
    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    if win.has_last_session():
        QTimer.singleShot(0, win.prompt_recover_last_session)
    return int(app.exec())


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
