import os
import tempfile
import unittest
from unittest.mock import MagicMock

from backend.storage.database import GroupDatabase
from backend.storage.firebase_manager import FirebaseManager


class TestGroupStorage(unittest.TestCase):
    def test_sqlite_saves_and_reads_group_event_with_timestamp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "events.db")
            mock_firebase = MagicMock()
            db = GroupDatabase(db_path=db_path, firebase_manager=mock_firebase)

            event = {
                "event": "Group Forming",
                "group_id": 2,
                "person_count": 4,
                "person_ids": [1, 3, 5, 7],
                "duration": 3.4,
                "timestamp": "2026-12-17 15:00:00",
            }

            row_id = db.save_group_event(event)
            self.assertEqual(row_id, 1)

            stored = db.get_group_events()
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0]["group_id"], 2)
            self.assertEqual(stored[0]["event"], "Group Forming")
            self.assertEqual(stored[0]["person_count"], 4)
            self.assertEqual(stored[0]["person_ids"], [1, 3, 5, 7])
            self.assertEqual(stored[0]["duration"], 3.4)
            self.assertEqual(stored[0]["timestamp"], "2026-12-17 15:00:00")

            mock_firebase.save_group_event.assert_called_once_with(event)

    def test_firebase_manager_handles_missing_credentials(self):
        manager = FirebaseManager(credentials_path="nonexistent_key.json")
        self.assertFalse(manager.enabled)
        self.assertIsNone(
            manager.save_group_event({
                "event": "Group Forming",
                "group_id": 1,
                "person_count": 3,
                "person_ids": [1, 2, 3],
                "duration": 3.0,
                "timestamp": "2026-12-17 15:00:00",
            })
        )

    def test_firebase_manager_writes_to_collection_when_enabled(self):
        manager = FirebaseManager(credentials_path="nonexistent_key.json")
        mock_doc_ref = MagicMock()
        mock_doc_ref.id = "doc_123"
        mock_collection = MagicMock()
        mock_collection.add.return_value = (None, mock_doc_ref)
        mock_db = MagicMock()
        mock_db.collection.return_value = mock_collection

        manager.db = mock_db
        manager.enabled = True

        doc_id = manager.save_group_event({
            "event": "Group Forming",
            "group_id": 1,
            "person_count": 3,
            "person_ids": [10, 11, 12],
            "duration": 4.2,
            "timestamp": "2026-12-17 15:01:00",
        })

        self.assertEqual(doc_id, "doc_123")
        mock_db.collection.assert_called_once_with("group_events")
        saved_payload = mock_collection.add.call_args[0][0]
        self.assertEqual(saved_payload["group_id"], 1)
        self.assertEqual(saved_payload["timestamp"], "2026-12-17 15:01:00")
        self.assertEqual(saved_payload["person_ids"], [10, 11, 12])


if __name__ == "__main__":
    unittest.main()
