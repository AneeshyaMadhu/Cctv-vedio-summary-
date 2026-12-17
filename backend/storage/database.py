from contextlib import closing
import json
import os
import sqlite3


class GroupDatabase:
    """Stores detected group events and timestamps in SQLite (and optional Firebase)."""

    def __init__(
        self,
        db_path="backend/storage/cctv_events.db",
        firebase_manager=None,
    ):
        self.db_path = db_path
        self.firebase_manager = firebase_manager

        parent_dir = os.path.dirname(self.db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self._init_db()

    def _connect(self):
        return closing(sqlite3.connect(self.db_path))

    def _init_db(self):
        with self._connect() as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS group_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        group_id INTEGER NOT NULL,
                        event TEXT NOT NULL,
                        person_count INTEGER NOT NULL,
                        person_ids TEXT NOT NULL,
                        duration REAL NOT NULL,
                        timestamp TEXT NOT NULL
                    )
                    """
                )

    def save_group_event(self, event_data):
        """Insert a detected group event with its timestamp and optionally sync."""
        person_ids_json = json.dumps(list(event_data.get("person_ids", [])))

        with self._connect() as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO group_events (
                        group_id,
                        event,
                        person_count,
                        person_ids,
                        duration,
                        timestamp
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(event_data.get("group_id", 0)),
                        str(event_data.get("event", "Group Forming")),
                        int(event_data.get("person_count", 0)),
                        person_ids_json,
                        float(event_data.get("duration", 0.0)),
                        str(event_data.get("timestamp", "")),
                    ),
                )
                row_id = cursor.lastrowid

        if self.firebase_manager is not None:
            self.firebase_manager.save_group_event(event_data)

        return row_id

    def get_group_events(self, limit=50):
        """Return recent stored group events ordered newest-first."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, group_id, event, person_count, person_ids, duration, timestamp
                FROM group_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "id": row["id"],
                "group_id": row["group_id"],
                "event": row["event"],
                "person_count": row["person_count"],
                "person_ids": json.loads(row["person_ids"]),
                "duration": row["duration"],
                "timestamp": row["timestamp"],
            }
            for row in rows
        ]
