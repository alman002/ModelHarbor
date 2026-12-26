"""Transactional local deployment pointer and append-only event history."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone


class GateError(Exception):
    pass


def connect(home):
    con = sqlite3.connect(home / "deployment.db", timeout=10)
    con.row_factory = sqlite3.Row
    return con


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize(home):
    with closing(connect(home)) as c, c:
        c.execute(
            "CREATE TABLE IF NOT EXISTS serving (id INTEGER PRIMARY KEY CHECK(id=1), active TEXT NOT NULL, previous TEXT, revision INTEGER NOT NULL)"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS event (seq INTEGER PRIMARY KEY, action TEXT, old TEXT, new TEXT, stamp TEXT)"
        )
        if not c.execute("SELECT 1 FROM serving").fetchone():
            c.execute("INSERT INTO serving VALUES(1,'v1',NULL,1)")
            c.execute(
                "INSERT INTO event(action,old,new,stamp) VALUES('initialize',NULL,'v1',?)",
                (now(),),
            )


def state(home):
    with closing(connect(home)) as c:
        c.execute("BEGIN")
        row = dict(
            c.execute(
                "SELECT active,previous,revision FROM serving WHERE id=1"
            ).fetchone()
        )
        row["events"] = [
            dict(r) for r in c.execute("SELECT * FROM event ORDER BY seq DESC LIMIT 20")
        ]
        return row


def apply(home, report, action, expected):
    with closing(connect(home)) as c, c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT active,previous,revision FROM serving WHERE id=1"
        ).fetchone()
        old, prev, revision = row
        if revision != expected:
            raise GateError("Stale revision: refresh before trying again.")
        if action == "promote":
            new = report["selected"]
            if (
                new == old
                or report["validation_mae"][old] - report["validation_mae"][new] < 1.0
            ):
                raise GateError(
                    "Promotion requires the validation winner and at least 1.0 MAE improvement."
                )
            previous = old
        elif action == "rollback":
            if prev is None:
                raise GateError("No previous deployment.")
            new, previous = prev, None
        else:
            raise ValueError("unknown action")
        c.execute(
            "UPDATE serving SET active=?,previous=?,revision=? WHERE id=1",
            (new, previous, revision + 1),
        )
        c.execute(
            "INSERT INTO event(action,old,new,stamp) VALUES(?,?,?,?)",
            (action, old, new, now()),
        )
    return state(home)
