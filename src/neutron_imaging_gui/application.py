"""Application entry point."""

from __future__ import annotations

import argparse
import multiprocessing
import os
from pathlib import Path
import sys

from qtpy import QtCore, QtGui, QtWidgets

from .theme import apply_theme, saved_theme_mode


def _configure_high_dpi() -> None:
    if hasattr(QtCore.Qt, "AA_EnableHighDpiScaling"):
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    if hasattr(QtCore.Qt, "AA_UseHighDpiPixmaps"):
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Neutron imaging data reduction GUI")
    parser.add_argument("paths", nargs="*", help="Optional sample TIFF files or directories")
    parser.add_argument(
        "--classic", "--legacy", action="store_true", help="Open the existing processing interface"
    )
    parser.add_argument(
        "--empty", action="store_true", help="Start the new workspace without demo data"
    )
    parser.add_argument("--demo", action="store_true", help="Explore synthetic demo data")
    parser.add_argument("--project", help="Open a saved workspace JSON file")
    return parser


def main(argv=None) -> int:
    multiprocessing.freeze_support()
    # TomoPy can create a Manager even for single-core calls. Forking a
    # multithreaded Qt process can inherit locked native libraries.
    if multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method("spawn")
    args = build_parser().parse_args(argv)
    _configure_high_dpi()
    os.environ.setdefault("QT_STYLE_OVERRIDE", "Fusion")
    font_config = Path(sys.prefix) / "etc" / "fonts" / "fonts.conf"
    if font_config.is_file():
        os.environ.setdefault("FONTCONFIG_FILE", str(font_config))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("Neutron Imaging GUI")
    app.setOrganizationName("MIT-NRL")
    app.setStyle("Fusion")
    app.setWindowIcon(QtGui.QIcon())
    apply_theme(saved_theme_mode())

    if args.classic:
        from .main_window import MainWindow

        window = MainWindow(initial_sample_paths=args.paths)
    else:
        from .live_workspace import LiveWorkspaceWindow

        window = LiveWorkspaceWindow(
            initial_sample_paths=args.paths,
            empty=args.empty or (not args.demo and not args.paths and not args.project),
            session_path=args.project,
        )
    window.show()
    return int(app.exec_())
