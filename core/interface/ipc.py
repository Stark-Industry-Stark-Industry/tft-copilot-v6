"""Spawn-safe frame-to-render IPC with bounded queues and optimistic epochs."""
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from queue import Empty, Full
from time import monotonic, monotonic_ns

from core.schema.models import FsmState, GameState, RenderCmd


@dataclass(frozen=True, slots=True)
class RenderMessage:
    state: GameState
    command: RenderCmd
    slow: bool = False
    produced_ns: int = 0


def accept_epoch(command: RenderCmd, current: int) -> bool:
    return command.state_epoch == current


def offer_latest(channel, value) -> bool:
    try:
        channel.put_nowait(value)
        return True
    except Full:
        try:
            channel.get_nowait()
        except Empty:
            return False
        try:
            channel.put_nowait(value)
            return True
        except Full:
            return False


class Hysteresis:
    def __init__(self, delay_ms: int = 100):
        self.delay_ms = delay_ms
        self.current = None
        self.pending = None
        self.started = 0

    def update(self, message: RenderMessage, now_ms: int) -> RenderMessage:
        if self.current is None or self.current.state.fsm_state != message.state.fsm_state:
            self.current, self.pending = message, None
            return message
        identity = message.command.model_dump(exclude={"state_epoch"})
        if identity == self.current.command.model_dump(exclude={"state_epoch"}):
            self.current, self.pending = message, None
        elif message.command.guardrail_alerts != self.current.command.guardrail_alerts:
            self.current, self.pending = message, None
        elif self.pending != identity:
            self.pending, self.started = identity, now_ms
        elif now_ms - self.started >= self.delay_ms:
            self.current, self.pending = message, None
        # The old content must be cleared when its epoch is obsolete.
        if self.current.command.state_epoch != message.command.state_epoch:
            return RenderMessage(message.state, RenderCmd(state_epoch=message.state.state_epoch))
        return self.current


def _vision(source, states, epoch, stop, done):
    try:
        last = -1
        for state in source():
            if stop.is_set():
                break
            if state.state_epoch < last:
                continue
            last = state.state_epoch
            epoch.value = last
            offer_latest(states, state)
    finally:
        states.close()
        states.join_thread()
        done.set()


def _brain(fast, slow, states, renders, epoch, stop, vision_done, done):
    executor = ThreadPoolExecutor(max_workers=1)
    future = None
    pending = None
    last_slow = None
    poll = getattr(slow, 'poll', None)

    def publish(state, command, is_slow=False):
        if state.state_epoch == epoch.value and accept_epoch(command, epoch.value):
            offer_latest(renders, RenderMessage(state, command, is_slow, monotonic_ns()))

    try:
        while not stop.is_set():
            if future is not None and future.done():
                state, command = future.result()
                publish(state, command, True)
                last_slow = state, command
                future = None
            if poll is not None and last_slow is not None:
                polled_state, base = last_slow
                if polled_state.state_epoch == epoch.value:
                    correction = poll(polled_state, base)
                    if correction is not None:
                        publish(polled_state, correction, True)
                        last_slow = polled_state, correction
                else:
                    last_slow = None
            try:
                state = states.get(timeout=.02)
            except Empty:
                state = None
                if vision_done.is_set() and future is None and pending is None:
                    break
            if state is not None and state.state_epoch == epoch.value:
                publish(state, fast(state))
                if slow is not None and state.fsm_state in {FsmState.PREP_HOME, FsmState.PREP_SCOUTING,
                                                               FsmState.COMBAT_HOME, FsmState.CAROUSEL,
                                                               FsmState.AUGMENT_PICK, FsmState.LOBBY, FsmState.GAME_OVER}:
                    pending = state
                else:
                    pending = None
            if pending is not None and future is None:
                state, pending = pending, None
                future = executor.submit(_slow_result, slow, state)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        renders.close()
        renders.join_thread()
        done.set()


def _slow_result(slow, state):
    return state, slow(state)


def _overlay(sink, renders, epoch, stop, done):
    sink(renders, epoch, stop, done)


def run_processes(source: Callable[[], Iterable[GameState]], fast, slow, sink, *, timeout: float | None = None):
    context = mp.get_context("spawn")
    states, renders = context.Queue(4), context.Queue(8)
    epoch = context.Value("q", -1)
    stop, vision_done, brain_done = (context.Event() for _ in range(3))
    jobs = [
        context.Process(name="Proc-Vision", target=_vision, args=(source, states, epoch, stop, vision_done)),
        context.Process(name="Proc-Brain", target=_brain,
                        args=(fast, slow, states, renders, epoch, stop, vision_done, brain_done)),
        context.Process(name="Proc-Overlay", target=_overlay, args=(sink, renders, epoch, stop, brain_done)),
    ]
    started = []
    deadline = monotonic() + timeout if timeout is not None else None
    try:
        for process in reversed(jobs):
            process.start()
            started.append(process)
        while any(process.is_alive() for process in jobs):
            jobs[-1].join(.05)
            failed = next((process for process in jobs if process.exitcode not in (0, None)), None)
            if failed:
                raise RuntimeError(f"{failed.name} exited with {failed.exitcode}")
            if jobs[-1].exitcode == 0:
                stop.set()
                break
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("TFT processes exceeded their deadline")
    finally:
        stop.set()
        for process in started:
            process.join(1)
            if process.is_alive():
                process.terminate()
                process.join()
        for channel in (states, renders):
            channel.close()
