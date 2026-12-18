# CCTV Video Summary

## Desktop application

Run the single-camera desktop monitoring window:

```bash
python -m backend.app
```

The supplied CCTV artwork is used for the desktop window and shortcut icon.

The interface provides one live camera feed, a camera list, playback controls,
event status, and start/stop controls. The CCTV view shows the camera channel,
live date/time overlay, continuously updating system clock, and elapsed live
session timer. Object detection uses the existing YOLO model when available.

### Scheduled summaries

Open **Settings** to choose a summary interval from 1 to 24 hours, enable or
disable the 24-hour merge, and select an output folder. During live monitoring,
the app records motion/event clips and writes a timestamped report at each
interval. When enabled, it merges the interval videos and reports at the end of
each 24-hour monitoring cycle. Settings are saved in
`backend/storage/summary_settings.json`; output defaults to
`Videos/CCTV Summaries` in your home folder. Keep live view running for
scheduled summaries; setting changes apply the next time live view starts.

### Illegal parking alerts

Start the live view, choose **Draw zone**, and click at least three points around
the no-parking area in the video. Choose **Save zone** to store it. A tracked car,
motorcycle, bus, or truck that remains stationary in that area for 15 seconds
raises an alert. Use **Undo point** while drawing or **Remove last** to edit the
saved zones. Zones are saved in
`backend/analysis/no_parking_zones.json`.

### Group-forming alerts

The live view highlights groups of three or more people who remain close
together, shows the current group count in the system status panel, and adds
group-forming events to Recent Events. Events are stored locally in
`backend/storage/cctv_events.db`.