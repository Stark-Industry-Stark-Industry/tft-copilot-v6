"""Structured SQLite and JSONL event journal for rendered state."""
import json
import sqlite3
from pathlib import Path
from uuid import uuid4


class Telemetry:
    def __init__(self, directory: Path, set_number: int | None = None, match_id: str | None = None):
        self.directory = directory
        self.set_number = set_number
        self.match_id = match_id
        self.session_id = uuid4().hex

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / "telemetry.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, epoch INTEGER, payload TEXT)")
        self.jsonl = (self.directory / "telemetry.jsonl").open("a", encoding="utf-8")
        return self

    def record(self, message) -> None:
        self.record_event({"state": message.state.model_dump(mode="json"),
                           "command": message.command.model_dump(mode="json"), "slow": message.slow},
                          epoch=message.state.state_epoch)

    def record_event(self, row: dict, *, epoch: int | None = None) -> None:
        packet = json.dumps({"session_id": self.session_id, "set_number": self.set_number, "match_id": self.match_id, **row},
                            ensure_ascii=False, separators=(",", ":"))
        with self.db:
            self.db.execute("INSERT INTO events(epoch,payload) VALUES (?,?)", (epoch, packet))
        self.jsonl.write(packet + "\n")
        self.jsonl.flush()

    def __exit__(self, *exc):
        try:
            self.jsonl.close()
        finally:
            self.db.close()
