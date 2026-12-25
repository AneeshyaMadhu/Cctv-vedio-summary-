from collections import deque
from datetime import datetime
import math
import time

import cv2


class GroupDetector:
    """Detects people gathering into groups over time using tracked person boxes."""

    def __init__(
        self,
        min_group_size=2,
        distance_ratio=1.8,
        distance_threshold=None,
        min_duration=1.5,
        grace_period=1.5,
        cooldown=5.0,
        min_confidence=0.40,
    ):
        self.min_group_size = min_group_size
        self.distance_ratio = distance_ratio
        self.distance_threshold = distance_threshold
        self.min_duration = min_duration
        self.grace_period = grace_period
        self.cooldown = cooldown
        self.min_confidence = min_confidence

        self.tracked_groups = {}
        self._next_group_id = 1

    def _extract_persons(self, results):
        if results is None or results.boxes is None or results.boxes.id is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)
        conf_attr = getattr(results.boxes, "conf", None)
        confs = (
            conf_attr.cpu().numpy()
            if conf_attr is not None
            else [1.0] * len(track_ids)
        )

        persons = []
        for box, track_id, class_id, conf in zip(boxes, track_ids, classes, confs):
            if results.names[class_id] != "person":
                continue
            if float(conf) < self.min_confidence:
                continue

            x1, y1, x2, y2 = map(int, box)
            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)
            height = max(1, y2 - y1)

            persons.append({
                "track_id": int(track_id),
                "bbox": (x1, y1, x2, y2),
                "point": (foot_x, foot_y),
                "height": height,
            })

        return persons

    def _are_close(self, person_a, person_b):
        ax, ay = person_a["point"]
        bx, by = person_b["point"]
        distance = math.hypot(ax - bx, ay - by)

        if self.distance_threshold is not None:
            return distance <= self.distance_threshold

        avg_height = (person_a["height"] + person_b["height"]) / 2.0
        return distance <= avg_height * self.distance_ratio

    def _find_clusters(self, persons):
        count = len(persons)
        if count < self.min_group_size:
            return []

        adjacency = [[] for _ in range(count)]
        for i in range(count):
            for j in range(i + 1, count):
                if self._are_close(persons[i], persons[j]):
                    adjacency[i].append(j)
                    adjacency[j].append(i)

        visited = [False] * count
        clusters = []

        for start in range(count):
            if visited[start]:
                continue

            queue = deque([start])
            visited[start] = True
            component = []

            while queue:
                idx = queue.popleft()
                component.append(persons[idx])
                for neighbor in adjacency[idx]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

            if len(component) >= self.min_group_size:
                clusters.append(component)

        return clusters

    def _match_clusters(self, clusters):
        """Match current clusters one-to-one with existing tracked groups."""
        candidates = []
        for cluster_idx, members in enumerate(clusters):
            member_ids = {m["track_id"] for m in members}
            for group_id, group in self.tracked_groups.items():
                overlap = len(member_ids & group["member_ids"])
                min_required = max(
                    1,
                    (min(len(member_ids), len(group["member_ids"])) + 1) // 2,
                )
                if overlap >= min_required:
                    candidates.append((overlap, cluster_idx, group_id))

        candidates.sort(key=lambda item: item[0], reverse=True)

        cluster_to_group = {}
        used_groups = set()
        for _, cluster_idx, group_id in candidates:
            if cluster_idx in cluster_to_group or group_id in used_groups:
                continue
            cluster_to_group[cluster_idx] = group_id
            used_groups.add(group_id)

        return cluster_to_group

    def update(self, results, current_time=None):
        """Update group tracking state and return (active_groups, events)."""
        now = time.time() if current_time is None else current_time
        persons = self._extract_persons(results)
        clusters = self._find_clusters(persons)
        cluster_to_group = self._match_clusters(clusters)

        active_group_ids = set()
        active_groups = []
        events = []

        for cluster_idx, members in enumerate(clusters):
            member_ids = {m["track_id"] for m in members}
            group_id = cluster_to_group.get(cluster_idx)

            if group_id is None:
                group_id = self._next_group_id
                self._next_group_id += 1
                self.tracked_groups[group_id] = {
                    "group_id": group_id,
                    "member_ids": member_ids,
                    "first_seen": now,
                    "last_seen": now,
                    "last_event_time": None,
                    "confirmed": False,
                }
            else:
                group = self.tracked_groups[group_id]
                group["member_ids"] = member_ids
                group["last_seen"] = now

            active_group_ids.add(group_id)
            group = self.tracked_groups[group_id]
            duration = now - group["first_seen"]

            if duration >= self.min_duration:
                group["confirmed"] = True
                if (
                    group["last_event_time"] is None
                    or now - group["last_event_time"] >= self.cooldown
                ):
                    events.append({
                        "event": "Group Forming",
                        "group_id": group_id,
                        "person_count": len(member_ids),
                        "person_ids": sorted(member_ids),
                        "duration": round(duration, 1),
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })
                    group["last_event_time"] = now

            x1 = min(m["bbox"][0] for m in members)
            y1 = min(m["bbox"][1] for m in members)
            x2 = max(m["bbox"][2] for m in members)
            y2 = max(m["bbox"][3] for m in members)

            active_groups.append({
                "group_id": group_id,
                "bbox": (x1, y1, x2, y2),
                "points": [m["point"] for m in members],
                "person_count": len(member_ids),
                "person_ids": sorted(member_ids),
                "duration": round(duration, 1),
                "confirmed": group["confirmed"],
            })

        # Expire groups that have dispersed past the grace period
        stale_ids = [
            gid
            for gid, group in self.tracked_groups.items()
            if gid not in active_group_ids
            and now - group["last_seen"] > self.grace_period
        ]
        for gid in stale_ids:
            del self.tracked_groups[gid]

        return active_groups, events

    def draw_groups(
        self,
        frame,
        active_groups,
        formed_color=(255, 200, 0),
        gathering_color=(0, 165, 255),
    ):
        """Draw bounding boxes and status labels for detected groups on a frame."""
        for group in active_groups:
            x1, y1, x2, y2 = group["bbox"]
            confirmed = group["confirmed"]
            color = formed_color if confirmed else gathering_color
            status = "GROUP FORMING" if confirmed else "GATHERING"
            label = (
                f"{status} #{group['group_id']}: "
                f"{group['person_count']} people ({group['duration']:.1f}s)"
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label_y = max(25, y1 - 8)
            cv2.putText(
                frame,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            points = group["points"]
            for i in range(len(points) - 1):
                cv2.line(frame, points[i], points[i + 1], color, 1)
