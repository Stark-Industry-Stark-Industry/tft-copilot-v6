"""Structured SQLite and JSONL event journal for rendered state."""
import json
import sqlite3
from pathlib import Path


class Telemetry:
    def __init__(self, directory: Path):
        self.directory = directory

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / "telemetry.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, epoch INTEGER, payload TEXT)")
        self.jsonl = (self.directory / "telemetry.jsonl").open("a", encoding="utf-8")
        return self

    def record(self, message) -> None:
        packet = json.dumps({"state": message.state.model_dump(mode="json"),
                             "command": message.command.model_dump(mode="json"), "slow": message.slow},
                            ensure_ascii=False, separators=(",", ":"))
        with self.db:
            self.db.execute("INSERT INTO events(epoch,payload) VALUES (?,?)", (message.state.state_epoch, packet))
        self.jsonl.write(packet + "\n")
        self.jsonl.flush()

    def __exit__(self, *exc):
        try:
            self.jsonl.close()
        finally:
            self.db.close()
