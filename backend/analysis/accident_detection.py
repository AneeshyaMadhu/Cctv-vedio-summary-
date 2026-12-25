import math
import threading
import time
from collections import deque
from datetime import datetime

import cv2


VEHICLE_CLASSES = {"car", "motorcycle", "motorbike", "bus", "truck", "bicycle"}
PERSON_CLASS = "person"


def _compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _union_bbox(box_a, box_b):
    return (
        int(min(box_a[0], box_b[0])),
        int(min(box_a[1], box_b[1])),
        int(max(box_a[2], box_b[2])),
        int(max(box_a[3], box_b[3])),
    )


def _box_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _box_size(box):
    return (max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1]))


class AccidentDetector:
    """Multi-signal CCTV accident detector with strict false-positive guards.

    Detects four accident patterns:
      1. Vehicle-to-vehicle collision (kinetic approach + overlap + sudden stop/turn)
      2. Vehicle-to-person impact (moving high-confidence vehicle overlapping person)
      3. Vehicle rollover / severe tilt (sharp aspect ratio shift while decelerating)
      4. Fallen person (sustained upright posture -> sharp vertical collapse -> horizontal)
    """

    def __init__(
        self,
        collision_iou=0.22,
        person_impact_iou=0.16,
        deceleration_ratio=0.45,
        min_speed_fraction=0.02,
        overlap_hold_seconds=0.35,
        fall_aspect_ratio=1.35,
        fall_confirm_seconds=2.0,
        upright_aspect_ratio=0.78,
        min_upright_frames=2,
        fall_height_drop_ratio=0.20,
        fall_center_drop_ratio=0.12,
        bottom_edge_margin=6,
        rollover_ratio_change=0.60,
        motion_spike_threshold=20.0,
        min_person_conf=0.50,
        min_vehicle_conf=0.55,
        min_track_frames=3,
        sensitivity=1.0,
        cooldown_seconds=15.0,
        active_display_seconds=6.0,
        stale_track_seconds=3.0,
        history_len=14,
    ):
        self.collision_iou = collision_iou
        self.person_impact_iou = person_impact_iou
        self.deceleration_ratio = deceleration_ratio
        self.min_speed_fraction = min_speed_fraction
        self.overlap_hold_seconds = overlap_hold_seconds
        self.fall_aspect_ratio = fall_aspect_ratio
        self.fall_confirm_seconds = fall_confirm_seconds
        self.upright_aspect_ratio = upright_aspect_ratio
        self.min_upright_frames = min_upright_frames
        self.fall_height_drop_ratio = fall_height_drop_ratio
        self.fall_center_drop_ratio = fall_center_drop_ratio
        self.bottom_edge_margin = bottom_edge_margin
        self.rollover_ratio_change = rollover_ratio_change
        self.motion_spike_threshold = motion_spike_threshold
        self.min_person_conf = min_person_conf
        self.min_vehicle_conf = min_vehicle_conf
        self.min_track_frames = min_track_frames
        self.sensitivity = max(0.5, min(2.0, float(sensitivity)))
        self.cooldown_seconds = cooldown_seconds
        self.active_display_seconds = active_display_seconds
        self.stale_track_seconds = stale_track_seconds
        self.history_len = history_len

        self._lock = threading.Lock()
        self._tracks = {}
        self._pair_overlap_since = {}
        self._alert_cooldowns = {}
        self._active_accidents = {}
        self._recent_motion = deque(maxlen=10)
        self._visual_confirmation = {
            "frames": 0,
            "last_bbox": None,
            "last_confidence": 0.0,
        }

    def reset(self):
        with self._lock:
            self._tracks.clear()
            self._pair_overlap_since.clear()
            self._alert_cooldowns.clear()
            self._active_accidents.clear()
            self._recent_motion.clear()
            self._visual_confirmation = {
                "frames": 0,
                "last_bbox": None,
                "last_confidence": 0.0,
            }

    def set_sensitivity(self, sensitivity):
        with self._lock:
            self.sensitivity = max(0.5, min(2.0, float(sensitivity)))

    def update(
        self,
        results,
        motion_percentage=0.0,
        frame_shape=None,
        current_time=None,
        visual_accidents=None,
    ):
        """Process tracked YOLO results and return (active_accidents, new_events)."""
        with self._lock:
            return self._update(
                results,
                motion_percentage,
                frame_shape,
                current_time,
                visual_accidents,
            )

    def _extract_objects(self, results):
        if results is None or results.boxes is None or results.boxes.id is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        conf_attr = getattr(results.boxes, "conf", None)
        confs = (
            conf_attr.cpu().numpy()
            if conf_attr is not None
            else [1.0] * len(track_ids)
        )

        objects = []
        for box, track_id, class_id, conf in zip(boxes, track_ids, class_ids, confs):
            raw_name = results.names[int(class_id)]
            name = str(raw_name).lower()
            is_vehicle = name in VEHICLE_CLASSES
            if not is_vehicle and name != PERSON_CLASS:
                continue

            min_conf = self.min_vehicle_conf if is_vehicle else self.min_person_conf
            if float(conf) < min_conf:
                continue

            x1, y1, x2, y2 = (float(v) for v in box)
            objects.append({
                "track_id": int(track_id),
                "class_name": name,
                "is_vehicle": is_vehicle,
                "confidence": float(conf),
                "bbox": (x1, y1, x2, y2),
            })
        return objects

    def _infer_frame_scale(self, objects, frame_shape):
        if frame_shape is not None and len(frame_shape) >= 2:
            return max(1.0, float(min(frame_shape[0], frame_shape[1])))
        if objects:
            max_coord = max(max(o["bbox"][2], o["bbox"][3]) for o in objects)
            return max(100.0, max_coord)
        return 480.0

    def _update_track(self, obj, now, scale):
        tid = obj["track_id"]
        bbox = obj["bbox"]
        cx, cy = _box_center(bbox)
        w, h = _box_size(bbox)
        aspect = w / h

        state = self._tracks.get(tid)
        if state is None or now - state["last_seen"] > self.stale_track_seconds:
            upright = aspect < self.upright_aspect_ratio
            state = {
                "track_id": tid,
                "class_name": obj["class_name"],
                "is_vehicle": obj["is_vehicle"],
                "confidence": obj["confidence"],
                "bbox": bbox,
                "frames": 1,
                "history": deque(maxlen=self.history_len),
                "speeds": deque(maxlen=self.history_len),
                "aspects": deque(maxlen=self.history_len),
                "upright_frames": 1 if upright else 0,
                "upright_heights": deque(maxlen=8),
                "upright_centers_y": deque(maxlen=8),
                "fallen_since": None,
                "last_seen": now,
                "peak_speed": 0.0,
                "current_speed": 0.0,
                "direction_change": 0.0,
            }
            if upright:
                state["upright_heights"].append(h)
                state["upright_centers_y"].append(cy)
            state["history"].append((now, cx, cy))
            state["aspects"].append(aspect)
            self._tracks[tid] = state
            return state

        prev_t, prev_x, prev_y = state["history"][-1]
        dt = max(1e-3, now - prev_t)
        vx = (cx - prev_x) / dt
        vy = (cy - prev_y) / dt
        speed = math.hypot(vx, vy) / scale

        dir_change = 0.0
        if len(state["history"]) >= 2:
            p2_t, p2_x, p2_y = state["history"][-2]
            dt2 = max(1e-3, prev_t - p2_t)
            pvx = (prev_x - p2_x) / dt2
            pvy = (prev_y - p2_y) / dt2
            pspeed = math.hypot(pvx, pvy) / scale
            cur_mag = math.hypot(vx, vy)
            prev_mag = math.hypot(pvx, pvy)
            if cur_mag > 1e-3 and prev_mag > 1e-3 and pspeed > self.min_speed_fraction * 0.5:
                cos_angle = max(-1.0, min(1.0, (vx * pvx + vy * pvy) / (cur_mag * prev_mag)))
                dir_change = math.degrees(math.acos(cos_angle))

        state["bbox"] = bbox
        state["class_name"] = obj["class_name"]
        state["confidence"] = obj["confidence"]
        state["frames"] += 1
        state["last_seen"] = now
        state["history"].append((now, cx, cy))
        state["speeds"].append(speed)
        state["aspects"].append(aspect)
        state["current_speed"] = speed
        state["peak_speed"] = max(state["speeds"]) if state["speeds"] else speed
        state["direction_change"] = dir_change
        if aspect < self.upright_aspect_ratio:
            state["upright_frames"] += 1
            state["upright_heights"].append(h)
            state["upright_centers_y"].append(cy)
            state["fallen_since"] = None
        return state

    def _can_alert(self, key, now):
        last = self._alert_cooldowns.get(key)
        return last is None or (now - last) >= self.cooldown_seconds

    def _register_event(
        self,
        key,
        accident_type,
        severity,
        confidence,
        track_ids,
        labels,
        bbox,
        now,
    ):
        event = {
            "event": "Accident Detected",
            "accident_type": accident_type,
            "severity": severity,
            "confidence": round(min(0.99, max(0.45, confidence)), 2),
            "track_ids": sorted(int(t) for t in track_ids),
            "labels": list(labels),
            "bbox": tuple(int(v) for v in bbox),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._alert_cooldowns[key] = now
        self._active_accidents[key] = {
            **event,
            "expires_at": now + self.active_display_seconds,
        }
        return event

    def _update(
        self,
        results,
        motion_percentage,
        frame_shape,
        current_time,
        visual_accidents,
    ):
        now = time.monotonic() if current_time is None else current_time
        self._recent_motion.append(float(motion_percentage or 0.0))

        inv_sens = 1.0 / self.sensitivity
        col_iou_thresh = self.collision_iou * max(0.6, min(1.3, inv_sens))
        person_iou_thresh = self.person_impact_iou * max(0.6, min(1.3, inv_sens))
        min_speed_thresh = self.min_speed_fraction * max(0.6, min(1.3, inv_sens))
        hold_thresh = self.overlap_hold_seconds * max(0.5, min(1.4, inv_sens))

        frame_height = (
            float(frame_shape[0])
            if frame_shape is not None and len(frame_shape) >= 2
            else None
        )

        objects = self._extract_objects(results)
        scale = self._infer_frame_scale(objects, frame_shape)

        current_states = [self._update_track(obj, now, scale) for obj in objects]
        vehicles = [s for s in current_states if s["is_vehicle"]]
        persons = [s for s in current_states if not s["is_vehicle"]]

        events = []
        seen_pairs = set()

        motion_avg = (
            sum(self._recent_motion) / len(self._recent_motion)
            if self._recent_motion
            else 0.0
        )
        motion_spike = (
            float(motion_percentage or 0.0) >= self.motion_spike_threshold * inv_sens
            or (
                motion_avg > 1.5
                and float(motion_percentage or 0.0) >= motion_avg * 2.4
                and float(motion_percentage or 0.0) >= 10.0
            )
        )

        # 1) Vehicle-to-Vehicle collision (requires real kinetic evidence)
        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                va, vb = vehicles[i], vehicles[j]
                if va["frames"] < self.min_track_frames or vb["frames"] < self.min_track_frames:
                    continue

                iou = _compute_iou(va["bbox"], vb["bbox"])
                pair_key = ("vv", min(va["track_id"], vb["track_id"]), max(va["track_id"], vb["track_id"]))
                if iou < col_iou_thresh:
                    continue

                # Ignore extreme foreground/background size mismatches (perspective occlusion)
                area_a = _box_size(va["bbox"])[0] * _box_size(va["bbox"])[1]
                area_b = _box_size(vb["bbox"])[0] * _box_size(vb["bbox"])[1]
                if max(area_a, area_b) > max(1.0, min(area_a, area_b)) * 8.0:
                    continue

                seen_pairs.add(pair_key)
                if pair_key not in self._pair_overlap_since:
                    self._pair_overlap_since[pair_key] = now
                overlap_duration = now - self._pair_overlap_since[pair_key]

                a_moving = va["peak_speed"] >= min_speed_thresh
                b_moving = vb["peak_speed"] >= min_speed_thresh
                a_decel = a_moving and va["current_speed"] <= va["peak_speed"] * self.deceleration_ratio
                b_decel = b_moving and vb["current_speed"] <= vb["peak_speed"] * self.deceleration_ratio
                abrupt_turn = (
                    (va["direction_change"] >= 65.0 and a_moving)
                    or (vb["direction_change"] >= 65.0 and b_moving)
                )

                signal_score = 0.0
                if a_decel or b_decel:
                    signal_score += 0.45
                if a_decel and b_decel:
                    signal_score += 0.25
                if abrupt_turn:
                    signal_score += 0.25
                if motion_spike and (a_moving or b_moving):
                    signal_score += 0.20
                if iou >= col_iou_thresh * 1.35:
                    signal_score += 0.15

                triggered = (
                    overlap_duration >= hold_thresh
                    and (a_moving or b_moving)
                    and (
                        a_decel
                        or b_decel
                        or abrupt_turn
                        or (motion_spike and iou >= col_iou_thresh * 1.15)
                    )
                )
                if triggered and self._can_alert(pair_key, now):
                    severity = "CRITICAL" if signal_score >= 0.65 or (a_decel and b_decel) else "HIGH"
                    events.append(self._register_event(
                        pair_key,
                        "Vehicle Collision",
                        severity,
                        0.45 + signal_score * 0.50,
                        [va["track_id"], vb["track_id"]],
                        [va["class_name"], vb["class_name"]],
                        _union_bbox(va["bbox"], vb["bbox"]),
                        now,
                    ))

        # 2) Vehicle-to-Person impact (requires moving high-confidence vehicle)
        for vehicle in vehicles:
            if vehicle["frames"] < self.min_track_frames:
                continue
            for person in persons:
                if person["frames"] < 2:
                    continue
                iou = _compute_iou(vehicle["bbox"], person["bbox"])
                pair_key = ("vp", vehicle["track_id"], person["track_id"])
                if iou < person_iou_thresh:
                    continue
                seen_pairs.add(pair_key)
                if pair_key not in self._pair_overlap_since:
                    self._pair_overlap_since[pair_key] = now
                overlap_duration = now - self._pair_overlap_since[pair_key]

                v_moving = vehicle["peak_speed"] >= min_speed_thresh
                v_decel = v_moving and vehicle["current_speed"] <= vehicle["peak_speed"] * self.deceleration_ratio
                pw, ph = _box_size(person["bbox"])
                person_fallen = (pw / ph) >= self.fall_aspect_ratio

                if (
                    overlap_duration >= hold_thresh * 0.85
                    and v_moving
                    and (v_decel or person_fallen or vehicle["current_speed"] >= min_speed_thresh * 1.2)
                    and self._can_alert(pair_key, now)
                ):
                    confidence = 0.58 + (0.20 if person_fallen else 0.0) + (0.15 if v_decel else 0.0)
                    events.append(self._register_event(
                        pair_key,
                        "Vehicle-Person Impact",
                        "CRITICAL",
                        confidence,
                        [vehicle["track_id"], person["track_id"]],
                        [vehicle["class_name"], person["class_name"]],
                        _union_bbox(vehicle["bbox"], person["bbox"]),
                        now,
                    ))

        # 3) Vehicle rollover / sharp aspect-ratio flip
        for vehicle in vehicles:
            if vehicle["frames"] < 5 or len(vehicle["aspects"]) < 5:
                continue
            baseline_aspects = list(vehicle["aspects"])[:-2]
            avg_baseline = sum(baseline_aspects) / len(baseline_aspects)
            current_aspect = vehicle["aspects"][-1]
            if avg_baseline <= 0:
                continue
            ratio_change = abs(current_aspect - avg_baseline) / avg_baseline
            key = ("roll", vehicle["track_id"])
            if (
                ratio_change >= self.rollover_ratio_change * max(0.7, min(1.3, inv_sens))
                and vehicle["peak_speed"] >= min_speed_thresh * 0.8
                and vehicle["current_speed"] <= max(min_speed_thresh * 0.5, vehicle["peak_speed"] * 0.45)
                and self._can_alert(key, now)
            ):
                events.append(self._register_event(
                    key,
                    "Vehicle Rollover",
                    "CRITICAL",
                    0.55 + min(0.35, ratio_change * 0.35),
                    [vehicle["track_id"]],
                    [vehicle["class_name"]],
                    vehicle["bbox"],
                    now,
                ))

        # 4) Fallen person detection (guards against cropped webcam/sitting users)
        for person in persons:
            x1, y1, x2, y2 = person["bbox"]
            pw, ph = _box_size(person["bbox"])
            _, cy = _box_center(person["bbox"])
            aspect = pw / ph
            key = ("fall", person["track_id"])

            # Skip upper-body shots clipped by the bottom edge of the camera frame
            if frame_height is not None and y2 >= frame_height - self.bottom_edge_margin:
                person["fallen_since"] = None
                continue

            if (
                aspect >= self.fall_aspect_ratio
                and person["upright_frames"] >= self.min_upright_frames
                and person["upright_heights"]
            ):
                base_h = sum(person["upright_heights"]) / len(person["upright_heights"])
                base_cy = sum(person["upright_centers_y"]) / len(person["upright_centers_y"])
                height_dropped = (base_h - ph) / max(1.0, base_h) >= self.fall_height_drop_ratio
                center_dropped = (cy - base_cy) / max(1.0, base_h) >= self.fall_center_drop_ratio

                if not (height_dropped or center_dropped):
                    person["fallen_since"] = None
                    continue

                if person["fallen_since"] is None:
                    person["fallen_since"] = now
                fallen_for = now - person["fallen_since"]
                if fallen_for >= self.fall_confirm_seconds and self._can_alert(key, now):
                    events.append(self._register_event(
                        key,
                        "Person Fallen",
                        "HIGH",
                        0.62 + min(0.30, (aspect - self.fall_aspect_ratio) * 0.25),
                        [person["track_id"]],
                        [person["class_name"]],
                        person["bbox"],
                        now,
                    ))
            else:
                person["fallen_since"] = None

        # Cleanup stale pair overlaps
        for pair_key in list(self._pair_overlap_since.keys()):
            if pair_key not in seen_pairs:
                del self._pair_overlap_since[pair_key]

        visual_event = self._visual_accident_event(
            visual_accidents,
            now,
        )
        if not events and visual_event is not None:
            events.append(visual_event)

        # Cleanup stale tracks
        for tid in list(self._tracks.keys()):
            if now - self._tracks[tid]["last_seen"] > self.stale_track_seconds:
                del self._tracks[tid]

        # Cleanup expired active alerts
        active_list = []
        for key in list(self._active_accidents.keys()):
            entry = self._active_accidents[key]
            if now > entry["expires_at"]:
                del self._active_accidents[key]
            else:
                active_list.append({
                    k: v for k, v in entry.items() if k != "expires_at"
                })

        return active_list, events

    def _visual_accident_event(self, visual_accidents, now):
        best = None
        for detection in visual_accidents or []:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < 0.35:
                continue
            if best is None or confidence > best["confidence"]:
                best = {
                    "bbox": detection["bbox"],
                    "confidence": confidence,
                }

        state = self._visual_confirmation
        if best is None:
            state["frames"] = 0
            return None

        state["frames"] += 1
        state["last_bbox"] = best["bbox"]
        state["last_confidence"] = best["confidence"]
        if state["frames"] < 2:
            return None

        key = ("visual", "fine_tuned")
        if not self._can_alert(key, now):
            state["frames"] = 0
            return None

        state["frames"] = 0
        bbox = tuple(int(value) for value in state["last_bbox"])
        return self._register_event(
            key,
            "Fine-Tuned Visual Accident",
            "CRITICAL",
            state["last_confidence"],
            [],
            ["fine-tuned accident model"],
            bbox,
            now,
        )

    def draw_accidents(self, frame, active_accidents):
        """Draw high-visibility red accident alert overlays on the video frame."""
        for accident in active_accidents:
            x1, y1, x2, y2 = accident["bbox"]
            severity = accident.get("severity", "HIGH")
            acc_type = accident.get("accident_type", "Accident")
            conf_pct = int(round(accident.get("confidence", 0.7) * 100))
            color = (40, 40, 255) if severity == "CRITICAL" else (30, 100, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            corner = min(22, max(10, (x2 - x1) // 4, (y2 - y1) // 4))
            for cx, cy, dx, dy in (
                (x1, y1, corner, corner),
                (x2, y1, -corner, corner),
                (x1, y2, corner, -corner),
                (x2, y2, -corner, -corner),
            ):
                cv2.line(frame, (cx, cy), (cx + dx, cy), (255, 255, 255), 2)
                cv2.line(frame, (cx, cy), (cx, cy + dy), (255, 255, 255), 2)

            label = f"ACCIDENT: {acc_type} ({conf_pct}%)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            label_y = max(th + 10, y1 - 8)
            cv2.rectangle(
                frame,
                (x1, label_y - th - 8),
                (x1 + tw + 12, label_y + 4),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 6, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
