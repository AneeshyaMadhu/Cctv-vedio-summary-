
import firebase_admin
from firebase_admin import credentials, firestore
from pathlib import Path


class FirebaseManager:

    def __init__(self):
        key_path = (
            Path(__file__).resolve().parents[2]
            / "serviceAccountKey.json"
        )

        if not firebase_admin._apps:
            cred = credentials.Certificate(str(key_path))
            firebase_admin.initialize_app(cred)

        self.db = firestore.client()

    def save_event(self, event_data):
        self.db.collection("cctv_events").add(event_data)
        print("Event saved successfully!")



if __name__ == "__main__":
    firebase = FirebaseManager()

    test_event = {
        "camera_id": "camera_01",
        "event_type": "Unauthorized Entry",
        "description": "Person entered restricted zone",
        "timestamp": firestore.SERVER_TIMESTAMP,
        "status": "detected"
    }

    firebase.save_event(test_event)
