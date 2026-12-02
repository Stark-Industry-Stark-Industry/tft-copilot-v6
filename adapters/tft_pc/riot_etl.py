"""Collect ranked TFT match snapshots and construct placement comparisons."""
import argparse
import json
import os
import re
import sqlite3
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from itertools import combinations
from pathlib import Path
from threading import Lock
from time import monotonic, sleep, time
from typing import TypeVar


RANKED_TFT_QUEUE = 1100
DEFAULT_REGIONS = (("kr", "asia"), ("na1", "americas"), ("euw1", "europe"))
T = TypeVar("T")


class RiotRateLimiter:
    """Token buckets with per-token expiry, enforcing both rolling windows."""

    windows = ((20, 1.0), (100, 120.0))

    def __init__(self, clock: Callable[[], float] = monotonic, wait: Callable[[float], None] = sleep):
        self.clock = clock
        self.wait = wait
        self._used = (deque(), deque())
        self._blocked_until = 0.0
        self._lock = Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self.clock()
                delay = self._blocked_until - now
                for (capacity, period), used in zip(self.windows, self._used, strict=True):
                    while used and used[0] + period <= now:
                        used.popleft()
                    if len(used) >= capacity:
                        delay = max(delay, used[0] + period - now)
                if delay <= 0:
                    for used in self._used:
                        used.append(now)
                    return
            self.wait(delay)

    def defer(self, seconds: float) -> None:
        with self._lock:
            self._blocked_until = max(self._blocked_until, self.clock() + seconds)


def _retry_after(value: str | None, now: Callable[[], float]) -> float:
    if value is None:
        return 1.0
    if value.strip().isdecimal():
        return float(value)
    try:
        expires = parsedate_to_datetime(value)
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return max(0.0, expires.timestamp() - now())
    except (TypeError, ValueError, OverflowError):
        return 1.0


class RiotRequests:
    def __init__(self, limiter: RiotRateLimiter, retries: int = 3, wall_clock: Callable[[], float] = time):
        if retries < 0:
            raise ValueError("retries cannot be negative")
        self.limiter = limiter
        self.retries = retries
        self.wall_clock = wall_clock

    def send(self, call: Callable[..., T], *args, **kwargs) -> T:
        for attempt in range(self.retries + 1):
            self.limiter.acquire()
            try:
                return call(*args, **kwargs)
            except Exception as error:
                response = getattr(error, "response", None)
                if response is None or response.status_code != 429:
                    raise
                self.limiter.defer(_retry_after(response.headers.get("Retry-After"), self.wall_clock))
                if attempt == self.retries:
                    raise
        raise AssertionError("retry loop did not execute")


def _patch(value: str) -> tuple[int, int]:
    match = re.match(r"^(?:Version\s+)?(\d+)\.(\d+)(?=\.|\s|$)", value.strip(), re.IGNORECASE)
    if match is None:
        raise ValueError(f"invalid Riot game version {value!r}")
    return int(match[1]), int(match[2])


@dataclass(frozen=True, slots=True)
class PlacementPair:
    match_id: str
    puuid_a: str
    puuid_b: str
    last_round_a: int
    last_round_b: int
    level_a: int
    level_b: int
    a_won: bool


class MatchStore:
    def __init__(self, connection: sqlite3.Connection, game_version: str):
        self.db = connection
        self.patch = _patch(game_version)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS matches (
                match_id TEXT PRIMARY KEY NOT NULL,
                queue_id INTEGER NOT NULL,
                game_version TEXT NOT NULL,
                patch TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS match_snapshots (
                match_id TEXT PRIMARY KEY NOT NULL REFERENCES matches(match_id),
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS participants (
                match_id TEXT NOT NULL REFERENCES matches(match_id),
                puuid TEXT NOT NULL,
                placement INTEGER NOT NULL,
                last_round INTEGER NOT NULL,
                level INTEGER NOT NULL,
                PRIMARY KEY (match_id, puuid),
                UNIQUE (match_id, placement)
            );
        """)

    def contains(self, match_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM matches WHERE match_id = ?", (match_id,)).fetchone() is not None

    def insert(self, match_id: str, payload: dict) -> bool:
        info = payload["info"]
        if info.get("queue_id") != RANKED_TFT_QUEUE:
            return False
        version = info.get("game_version")
        if not isinstance(version, str):
            return False
        try:
            patch = _patch(version)
        except ValueError:
            return False
        if patch != self.patch:
            return False
        if payload["metadata"]["match_id"] != match_id:
            raise ValueError("returned match ID disagrees with requested match ID")
        players = info["participants"]
        if len(players) != 8:
            raise ValueError(f"expected eight ranked TFT participants in {match_id}")
        rows = []
        for player in players:
            puuid, placement, last_round, level = (
                player["puuid"], player["placement"], player["last_round"], player["level"]
            )
            if (not isinstance(puuid, str) or not puuid or type(placement) is not int or not 1 <= placement <= 8
                    or type(last_round) is not int or last_round < 0 or type(level) is not int or level < 1):
                raise ValueError(f"invalid ranked TFT participant in {match_id}")
            rows.append((match_id, puuid, placement, last_round, level))
        with self.db:
            inserted = self.db.execute(
                "INSERT INTO matches VALUES (?, ?, ?, ?) ON CONFLICT(match_id) DO NOTHING",
                (match_id, RANKED_TFT_QUEUE, version, self.patch_name),
            )
            if inserted.rowcount != 1:
                return False
            self.db.executemany("INSERT INTO participants VALUES (?, ?, ?, ?, ?)", rows)
            self.db.execute("INSERT INTO match_snapshots VALUES (?, ?)",
                            (match_id, json.dumps(info, ensure_ascii=False, separators=(",", ":"))))
        return True

    @property
    def patch_name(self) -> str:
        return ".".join(map(str, self.patch))

    def pairs(self) -> Iterator[PlacementPair]:
        matches = self.db.execute("SELECT match_id FROM matches WHERE patch = ? ORDER BY match_id", (self.patch_name,))
        for (match_id,) in matches:
            rows = self.db.execute(
                "SELECT puuid, placement, last_round, level FROM participants WHERE match_id = ? ORDER BY puuid",
                (match_id,),
            )
            for left, right in combinations(rows, 2):
                if abs(left[2] - right[2]) <= 3:
                    yield PlacementPair(match_id, left[0], right[0], left[2], right[2],
                                        left[3], right[3], left[1] < right[1])


def collect_ranked_matches(watcher, store: MatchStore, requests: RiotRequests, *, platform: str,
                           routing: str, players: int = 50, matches_per_player: int = 20) -> int:
    if players < 1 or not 1 <= matches_per_player <= 100:
        raise ValueError("players must be positive and matches-per-player must be between 1 and 100")
    puuids: dict[str, None] = {}
    for division in ("challenger", "grandmaster", "master"):
        league = requests.send(getattr(watcher.league, division), platform)
        for entry in sorted(league["entries"], key=lambda row: -row.get("leaguePoints", 0)):
            if isinstance(entry.get("puuid"), str) and entry["puuid"]:
                puuids[entry["puuid"]] = None
    if not puuids:
        raise ValueError("the master+ league responses contained no account PUUIDs")
    seen_matches = set()
    saved = 0
    for puuid in list(puuids)[:players]:
        ids = requests.send(watcher.match.by_puuid, routing, puuid, count=matches_per_player)
        for match_id in ids:
            if match_id in seen_matches or store.contains(match_id):
                continue
            seen_matches.add(match_id)
            payload = requests.send(watcher.match.by_id, routing, match_id)
            saved += store.insert(match_id, payload)
    return saved


def make_riotwatcher(api_key: str):
    from riotwatcher import TftWatcher
    from riotwatcher.RateLimiter import RateLimiter

    # The outer limiter owns waiting and retries for every SDK call.
    class PassThrough(RateLimiter):
        def wait_until(self, region, endpoint_name, method_name):
            return None

        def record_response(self, region, endpoint_name, method_name, status, headers):
            return None

    return TftWatcher(api_key, timeout=20, rate_limiter=PassThrough())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--platform", help="Single league platform. Defaults to KR, NA1 and EUW1.")
    parser.add_argument("--routing", help="Match routing for a single selected platform.")
    parser.add_argument("--game-version", required=True, help="Active TFT-MATCH-V1 game_version patch, such as 16.23")
    parser.add_argument("--players", type=int, default=50)
    parser.add_argument("--matches-per-player", type=int, default=20)
    args = parser.parse_args()
    if bool(args.platform) != bool(args.routing):
        parser.error("--platform and --routing must be supplied together")
    regions = ((args.platform, args.routing),) if args.platform else DEFAULT_REGIONS
    api_key = os.environ.get("RIOT_API_KEY")
    if not api_key:
        parser.error("set RIOT_API_KEY before starting a live collection")
    args.database.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.database)
    try:
        store = MatchStore(db, args.game_version)
        watcher = make_riotwatcher(api_key)
        requests = RiotRequests(RiotRateLimiter())
        saved = sum(collect_ranked_matches(watcher, store, requests, platform=platform, routing=routing,
                                          players=args.players, matches_per_player=args.matches_per_player)
                    for platform, routing in regions)
        pairs = sum(1 for _ in store.pairs())
        print(f"patch={store.patch_name} new_matches={saved} comparable_pairs={pairs}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
