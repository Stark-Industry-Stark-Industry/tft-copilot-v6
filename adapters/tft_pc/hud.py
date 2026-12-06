"""PyQt6 mouse-transparent HUD and the live three-process entry point."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from time import monotonic_ns

from adapters.tft_pc.decision_engine import LiveDecisionEngine
from adapters.tft_pc.vision_pipeline import (CaptureCardSource, ConfiguredReader, Regions, VideoFileSource,
                                            VisionPipeline, WGCWindowSource, find_game_window)
from core.interface.guardrails import TEMPO_ROUNDS
from core.interface.ipc import Hysteresis, RenderMessage, accept_epoch, run_processes
from core.interface.telemetry import Telemetry
from core.planner import decide
from core.schema.models import FsmState, RenderCmd, ShopHighlight


GUARDRAILS = {
    "LOCK_BOARD": "站位已锁定", "PIVOT_LOCK": "准备时间不足，暂缓转型", "CASHOUT": "注意收菜进度",
    "ROLL_STOP": "到达搜牌止损线", "FULL_BENCH": "备战席已满",
    "INTEREST_SELL": "出售闲置单卡可进利息档", "UNDERFIELD": "场上人口未上满",
    "SLAM_LOW_HP": "散件可合装止血", "DIRECT_UPGRADE": "有听牌可直接升星",
    **{"TEMPO_" + stage: text for stage, text in TEMPO_ROUNDS.items()},
}


def exclude_from_capture(hwnd: int) -> bool:
    import sys
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes
    library = ctypes.WinDLL("user32", use_last_error=True)
    setter = library.SetWindowDisplayAffinity
    setter.argtypes = (wintypes.HWND, wintypes.DWORD)
    setter.restype = wintypes.BOOL
    return bool(setter(hwnd, 0x11))


@dataclass(frozen=True, slots=True)
class LiveFrames:
    source: object
    vision: Path
    catalog: Path

    def __call__(self):
        return VisionPipeline(ConfiguredReader(self.vision, self.catalog)).run(self.source)


def reflex(state):
    plan = decide(state)
    return RenderCmd(**plan.model_dump())


def reflect(state):
    if state.fsm_state == FsmState.COMBAT_HOME:
        opponent = next(iter(state.eligible_opponents), None)
        detail = f"下一轮可留意 {opponent} 的站位。" if opponent else "留意对手前排与主输出的位置。"
        return RenderCmd(state_epoch=state.state_epoch, rationale_zh=("本轮战斗进行中，保留现有站位观察。", detail),
                         target_board_layout=state.board)
    return reflex(state)


def run_overlay(incoming, epoch, stop, done, *, telemetry: Path, geometry=None, require_affinity=True):
    from PyQt6.QtCore import QRect, Qt, QTimer
    from PyQt6.QtGui import QColor, QFont, QPainter, QPen
    from PyQt6.QtWidgets import QApplication, QWidget

    app = QApplication([])
    regions = Regions()
    journal = SimpleQueue()
    faults = SimpleQueue()

    def record():
        try:
            with Telemetry(telemetry) as output:
                while (message := journal.get()) is not None:
                    output.record(message)
        except Exception as exc:
            faults.put(exc)

    writer = Thread(target=record, name="telemetry-writer")
    writer.start()

    class HUD(QWidget):
        message = None
        def __init__(self):
            super().__init__()
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                                | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput
                                | Qt.WindowType.WindowDoesNotAcceptFocus)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setGeometry(QRect(*geometry) if geometry else app.primaryScreen().geometry())

        def paintEvent(self, _event):
            if self.message is None or not accept_epoch(self.message.command, epoch.value):
                return
            painter = QPainter(self)
            painter.setFont(QFont("Microsoft YaHei", 16))
            painter.setPen(QColor("#edfbff"))
            state, command = self.message.state, self.message.command
            x = max(20, self.width() // 4)
            if state.fsm_state == FsmState.PREP_HOME:
                action = command.atomic_next_action
                if action:
                    suffix = f" [{action.hotkey}]" if action.hotkey else ""
                    painter.drawText(x, 55, action.text_zh + suffix)
                for i, alert in enumerate(command.guardrail_alerts):
                    painter.drawText(x, 90 + 27 * i, GUARDRAILS.get(alert, alert))
                for value, rect in zip(command.shop_highlights,
                                       regions.pixels("shop_cards", self.width(), self.height()), strict=True):
                    if value == ShopHighlight.NONE:
                        continue
                    color = "#63f1ba" if value == ShopHighlight.BUY else "#ffd36b"
                    painter.setPen(QPen(QColor(color), 3))
                    x1, y1, x2, y2 = rect
                    painter.drawRect(x1, y1, x2 - x1, y2 - y1)
            elif state.fsm_state == FsmState.COMBAT_HOME and command.rationale_zh:
                for i, sentence in enumerate(command.rationale_zh):
                    painter.drawText(x, 55 + 30 * i, sentence)
            elif state.fsm_state == FsmState.CAROUSEL and command.carousel_ranking:
                painter.drawText(x, 55, "选秀优先  " + " / ".join(command.carousel_ranking[:3]))
            if command.positioning_tip:
                y = 260 if state.fsm_state == FsmState.PREP_HOME else 126
                painter.setPen(QColor("#edfbff"))
                painter.drawText(x, y, command.positioning_tip)
                if command.target_board_layout:
                    for side, layout in enumerate((state.board, command.target_board_layout)):
                        painter.drawText(x + side * 161, y + 22, "当前" if side == 0 else "建议")
                        for row in range(4):
                            for col in range(7):
                                cell = f"{row},{col}"
                                other = state.board if side else command.target_board_layout
                                color = "#435463"
                                if cell in layout:
                                    color = "#ffd36b" if layout[cell] != other.get(cell) else "#62dbb0"
                                painter.setBrush(QColor(color))
                                painter.drawEllipse(x + side * 161 + col * 16 + row % 2 * 8,
                                                    y + 28 + (3 - row) * 14, 10, 10)

    widget = HUD()
    widget.show()
    filter_ = Hysteresis()
    latest = None

    def tick():
        nonlocal latest
        if stop.is_set() or not faults.empty():
            app.quit()
            return
        try:
            while True:
                packet = incoming.get_nowait()
                if accept_epoch(packet.command, epoch.value):
                    journal.put(packet)
                    latest = packet
        except Empty:
            pass
        if latest is not None and accept_epoch(latest.command, epoch.value):
            widget.message = filter_.update(latest, monotonic_ns() // 1_000_000)
        else:
            widget.message = None
        widget.update()
        if done.is_set():
            app.quit()

    try:
        if require_affinity and not exclude_from_capture(int(widget.winId())):
            raise OSError("Windows could not exclude the HUD from capture")
        timer = QTimer()
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.timeout.connect(tick)
        timer.start(16)
        app.exec()
    finally:
        journal.put(None)
        writer.join()
    if not faults.empty():
        raise faults.get()


def main():
    from functools import partial
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--video", type=Path)
    choices.add_argument("--capture-card", type=int)
    parser.add_argument("--vision", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--rules", type=Path, help="Optional rule file for the same season as the catalog")
    parser.add_argument("--position-profiles", type=Path, help="Optional season-scoped combat role and ability profiles")
    parser.add_argument("--goat-source", type=Path, help="Pinned TFT_GOAT src directory for Set 18 only")
    parser.add_argument("--goat-raw", type=Path, help="Raw Set 18 CommunityDragon en_us.json")
    parser.add_argument("--telemetry", default=Path("runs/hud"), type=Path)
    args = parser.parse_args()
    geometry = None
    if args.video:
        source = VideoFileSource(args.video)
    elif args.capture_card is not None:
        source = CaptureCardSource(args.capture_card)
    else:
        hwnd, geometry = find_game_window()
        source = WGCWindowSource(hwnd)
    run_processes(LiveFrames(source, args.vision, args.catalog), reflex,
                  LiveDecisionEngine(args.catalog, args.rules, args.position_profiles, args.goat_source, args.goat_raw),
                  partial(run_overlay, telemetry=args.telemetry, geometry=geometry,
                          require_affinity=args.video is None and args.capture_card is None))


if __name__ == "__main__":
    main()
