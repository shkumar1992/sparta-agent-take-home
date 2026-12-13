"""Local, per-analyst conversation checkpoints."""

import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict
from typing_extensions import TypedDict


@dataclass
class PendingProductChoice:
    tool: str
    arguments: dict
    field: str
    candidates: list[str]


class DeskNote(TypedDict):
    vertical: str
    date: str
    commentary: str


class Conversation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    last_product: str | None = None
    last_benchmark: str | None = None
    last_date: str | None = None
    last_tool: str | None = None
    last_window: tuple[str, str] | None = None
    desk_note: DeskNote | None = None
    pending_choice: PendingProductChoice | None = None


class Session:
    def __init__(self, db: sqlite3.Connection, analyst: str, name: str):
        self.db = db
        self.key = (analyst, name)
        self.revision = 0

    def load(self) -> tuple[Conversation, str | None]:
        row = self.db.execute(
            "SELECT revision, context, reply FROM sessions WHERE analyst = ? AND name = ?", self.key
        ).fetchone()
        if row is None:
            self.revision = 0
            return Conversation(), None
        revision, context, reply = row
        conversation = Conversation.model_validate_json(context)
        self.revision = revision
        return conversation, reply

    def save(self, context: Conversation, reply: str) -> bool:
        """Commit the turn only if the user is still replying to the revision they saw."""
        payload = context.model_dump_json()
        with self.db:
            if self.revision == 0:
                changed = self.db.execute(
                    "INSERT INTO sessions (analyst, name, revision, context, reply) VALUES (?, ?, 1, ?, ?) "
                    "ON CONFLICT(analyst, name) DO NOTHING", (*self.key, payload, reply),
                )
            else:
                changed = self.db.execute(
                    "UPDATE sessions SET revision = revision + 1, context = ?, reply = ? "
                    "WHERE analyst = ? AND name = ? AND revision = ?", (payload, reply, *self.key, self.revision),
                )
        if changed.rowcount == 0:
            return False
        self.revision += 1
        return True


@contextmanager
def open_session(analyst: str, name: str):
    state_home = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    directory = Path(state_home) / "sparta-market-agent"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "sessions.sqlite3"
    os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS sessions (analyst TEXT NOT NULL, name TEXT NOT NULL, "
            "revision INTEGER NOT NULL, context TEXT NOT NULL, reply TEXT NOT NULL, PRIMARY KEY (analyst, name))"
        )
        yield Session(db, analyst, name)
