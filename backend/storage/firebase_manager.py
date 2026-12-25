import glob
import os

import firebase_admin
from firebase_admin import credentials, firestore


class FirebaseManager:
    """Persists CCTV group events to Cloud Firestore when credentials exist."""

    def __init__(self, credentials_path=None, collection_name="group_events"):
        self.collection_name = collection_name
        self.credentials_path = self._resolve_credentials_path(credentials_path)
        self.db = None
        self.enabled = False
        self._init_app()

    def _resolve_credentials_path(self, credentials_path):
        if credentials_path:
            return credentials_path

        env_path = os.environ.get("FIREBASE_CREDENTIALS")
        if env_path:
            return env_path

        if os.path.exists("serviceAccountKey.json"):
            return "serviceAccountKey.json"

        matches = sorted(glob.glob("firebase-adminsdk*.json"))
        if matches:
            return matches[0]

        return None

    def _init_app(self):
        if not self.credentials_path or not os.path.exists(self.credentials_path):
            print(
                "Firebase credentials not found; "
                "using local SQLite database only."
            )
            return

        try:
            try:
                app = firebase_admin.get_app()
            except ValueError:
                cred = credentials.Certificate(self.credentials_path)
                app = firebase_admin.initialize_app(cred)

            self.db = firestore.client(app=app)
            self.enabled = True
            print("Firebase Firestore connected.")
        except Exception as exc:
            print(f"Firebase initialization failed: {exc}")
            self.db = None
            self.enabled = False

    def save_group_event(self, event_data):
        """Store a detected group event with its timestamp in Firestore."""
        if not self.enabled or self.db is None:
            return None

        payload = {
            "event": event_data.get("event", "Group Forming"),
            "group_id": event_data.get("group_id"),
            "person_count": event_data.get("person_count"),
            "person_ids": list(event_data.get("person_ids", [])),
            "duration": event_data.get("duration"),
            "timestamp": event_data.get("timestamp"),
            "created_at": firestore.SERVER_TIMESTAMP,
        }

        try:
            _, doc_ref = self.db.collection(self.collection_name).add(payload)
            return getattr(doc_ref, "id", None)
        except Exception as exc:
            print(f"Failed to store group event in Firebase: {exc}")
            return None
