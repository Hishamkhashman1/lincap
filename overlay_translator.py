import argparse
import shutil
import subprocess
import sys
import threading
from datetime import datetime

import numpy as np
from faster_whisper import WhisperModel
from pykakasi import kakasi
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


def require_binary(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(
            f"Required system command not found: {name}\n"
            "Install PulseAudio/PipeWire user tools, then try again."
        )


def list_pulse_sources():
    require_binary("pactl")
    result = subprocess.run(
        ["pactl", "list", "short", "sources"],
        check=True,
        capture_output=True,
        text=True,
    )
    sources = []
    for raw_line in result.stdout.splitlines():
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        source = {
            "id": parts[0],
            "name": parts[1],
            "driver": parts[2] if len(parts) > 2 else "",
            "spec": parts[3] if len(parts) > 3 else "",
            "state": parts[4] if len(parts) > 4 else "",
        }
        sources.append(source)
    return sources


def list_monitor_sources() -> None:
    for source in list_pulse_sources():
        if ".monitor" in source["name"]:
            print(
                f'{source["id"]}: {source["name"]} '
                f'({source["driver"]}, {source["spec"]}, {source["state"]})'
            )


def resolve_source(source_arg):
    sources = list_pulse_sources()
    monitor_sources = [source for source in sources if ".monitor" in source["name"]]
    if source_arg is None:
        if monitor_sources:
            return monitor_sources[0]["name"]
        raise SystemExit(
            "No PulseAudio/PipeWire monitor source was found.\n"
            "Run with --list-sources to inspect available sources."
        )

    needle = source_arg.lower()
    for source in monitor_sources:
        if needle == source["id"] or needle in source["name"].lower():
            return source["name"]

    raise SystemExit(
        f"Could not find monitor source matching: {source_arg}\n"
        "Run with --list-sources to inspect available monitor sources."
    )


class TranscriptionWorker(QThread):
    result_ready = pyqtSignal(str, bool)
    status_ready = pyqtSignal(str)
    error_ready = pyqtSignal(str)

    def __init__(
        self,
        source_name,
        model_name,
        chunk_seconds=0.75,
        window_seconds=4.0,
        sample_rate=16000,
        parent=None,
    ):
        super().__init__(parent)
        self.source_name = source_name
        self.model_name = model_name
        self.chunk_seconds = chunk_seconds
        self.window_seconds = window_seconds
        self.sample_rate = sample_rate
        self._kakasi = kakasi()
        self._stop_event = threading.Event()
        self._process = None

    def stop(self):
        self._stop_event.set()
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()

    def _transcribe(self, model, audio):
        segments, _info = model.transcribe(
            audio,
            language="ja",
            task="transcribe",
            beam_size=5,
            vad_filter=True,
            without_timestamps=True,
            condition_on_previous_text=True,
        )
        return "".join(segment.text for segment in segments).strip()

    def _log_result(self, caption):
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}]")
        print(caption)
        print()
        sys.stdout.flush()

    def _to_romaji(self, text: str) -> str:
        pieces = []
        for item in self._kakasi.convert(text):
            pieces.append(item.get("hepburn") or item.get("orig") or "")
        return " ".join("".join(pieces).split())

    def _is_final_caption(self, text: str) -> bool:
        return text.endswith(("。", "！", "？", ".", "!", "?"))

    def _should_emit_display(self, full_text: str, last_display_text: str) -> bool:
        if not full_text or full_text == last_display_text:
            return False
        if self._is_final_caption(full_text):
            return True
        if len(full_text) < 8:
            return False
        if full_text.startswith(last_display_text):
            return len(full_text) >= len(last_display_text) + 6
        return abs(len(full_text) - len(last_display_text)) >= 6

    def run(self):
        try:
            require_binary("parec")
            self.status_ready.emit("Loading model...")
            model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            frames_per_chunk = int(self.sample_rate * self.chunk_seconds)
            max_buffer_frames = int(self.sample_rate * self.window_seconds)
            bytes_per_chunk = frames_per_chunk * 2
            self.status_ready.emit(f"Capturing system audio from {self.source_name}")

            self._process = subprocess.Popen(
                [
                    "parec",
                    "--device",
                    self.source_name,
                    "--format=s16le",
                    "--rate",
                    str(self.sample_rate),
                    "--channels=1",
                    "--raw",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            rolling_audio = np.array([], dtype=np.float32)
            last_full_text = ""
            last_display_text = ""
            while not self._stop_event.is_set():
                audio_bytes = self._process.stdout.read(bytes_per_chunk)
                if not audio_bytes:
                    if self._process.poll() is not None:
                        stderr_output = self._process.stderr.read().decode("utf-8", errors="replace").strip()
                        raise RuntimeError(stderr_output or "parec stopped unexpectedly")
                    continue

                chunk_audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                if chunk_audio.size == 0:
                    continue
                if np.max(np.abs(chunk_audio)) < 0.006:
                    continue

                rolling_audio = np.concatenate((rolling_audio, chunk_audio))
                if rolling_audio.size > max_buffer_frames:
                    rolling_audio = rolling_audio[-max_buffer_frames:]

                try:
                    full_text = self._transcribe(model, rolling_audio)
                    if not full_text or full_text == last_full_text:
                        continue
                    last_full_text = full_text
                    romaji_text = self._to_romaji(full_text)
                    self._log_result(romaji_text)

                    if not self._should_emit_display(full_text, last_display_text):
                        continue

                    last_display_text = full_text
                    self.result_ready.emit(romaji_text, self._is_final_caption(full_text))
                except Exception as exc:
                    self.error_ready.emit(f"Transcription failed: {exc}")

        except Exception as exc:
            self.error_ready.emit(str(exc))
        finally:
            self.stop()
            self.status_ready.emit("Stopped")


class OverlayWindow(QMainWindow):
    def __init__(self, source_name, model_name):
        super().__init__()
        self.source_name = source_name
        self.model_name = model_name
        self.worker = None
        self.lines = []
        self.partial_line_active = False
        self.drag_pos = None

        self.setWindowTitle("Live CC Overlay")
        self.setWindowFlags(
            Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        self.panel = QWidget()
        self.panel.setObjectName("panel")
        panel_layout = QVBoxLayout(self.panel)
        panel_layout.setContentsMargins(18, 18, 18, 18)
        panel_layout.setSpacing(10)

        self.status_label = QLabel(f"Idle - source: {self.source_name}")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #9ad1ff;")

        self.text_label = QLabel("")
        self.text_label.setWordWrap(True)
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.text_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text_label.setStyleSheet("color: #f2f2f2;")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(self.text_label)
        scroll.setStyleSheet("background: transparent;")

        buttons = QWidget()
        button_layout = QHBoxLayout(buttons)
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.setSpacing(8)

        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        self.clear_button = QPushButton("Clear")
        self.quit_button = QPushButton("Quit")

        for button in (self.start_button, self.stop_button, self.clear_button, self.quit_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button_layout.addWidget(button)

        self.start_button.clicked.connect(self.start_capture)
        self.stop_button.clicked.connect(self.stop_capture)
        self.clear_button.clicked.connect(self.clear_text)
        self.quit_button.clicked.connect(self.close)

        panel_layout.addWidget(self.status_label)
        panel_layout.addWidget(scroll, 1)
        panel_layout.addWidget(buttons)
        root_layout.addWidget(self.panel)

        self.setCentralWidget(root)
        self.resize(560, 340)

        font = QFont()
        font.setPointSize(13)
        self.text_label.setFont(font)
        self.status_label.setFont(QFont("", 10))

        self.setStyleSheet(
            """
            QWidget#panel {
                background-color: rgba(18, 18, 18, 205);
                border: 1px solid rgba(255, 255, 255, 40);
                border-radius: 14px;
            }
            QPushButton {
                background-color: rgba(255, 255, 255, 18);
                color: #f4f4f4;
                border: 1px solid rgba(255, 255, 255, 35);
                border-radius: 8px;
                padding: 7px 12px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 30);
            }
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 12);
            }
            QScrollArea {
                background: transparent;
            }
            """
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self.drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self.drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self.drag_pos = None

    def append_result(self, caption, is_final):
        if self.partial_line_active and self.lines:
            self.lines[-1] = caption
        else:
            self.lines.append(caption)
        self.partial_line_active = not is_final
        self.lines = self.lines[-5:]
        self.text_label.setText("\n".join(self.lines))

    def clear_text(self):
        self.lines.clear()
        self.partial_line_active = False
        self.text_label.setText("")

    def start_capture(self):
        if self.worker and self.worker.isRunning():
            return
        self.worker = TranscriptionWorker(self.source_name, self.model_name)
        self.worker.result_ready.connect(self.append_result)
        self.worker.status_ready.connect(self.status_label.setText)
        self.worker.error_ready.connect(self.status_label.setText)
        self.worker.start()
        self.status_label.setText("Starting...")

    def stop_capture(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait(3000)
            self.worker = None

    def closeEvent(self, event):
        self.stop_capture()
        event.accept()


def parse_args():
    parser = argparse.ArgumentParser(description="Local live caption overlay for system audio")
    parser.add_argument(
        "--source",
        default=None,
        help="PulseAudio/PipeWire monitor source id or substring match",
    )
    parser.add_argument("--model", default="base", help="faster-whisper model name, e.g. tiny, base, small")
    parser.add_argument("--list-sources", action="store_true", help="List monitor sources and exit")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list_sources:
        list_monitor_sources()
        return

    source_name = resolve_source(args.source)
    app = QApplication(sys.argv)
    window = OverlayWindow(source_name=source_name, model_name=args.model)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
