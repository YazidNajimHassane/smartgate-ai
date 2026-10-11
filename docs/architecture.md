# Architecture

SmartGate AI is split into two independent parts that communicate only
through the database.

## Backend (command line, no web server)

Runs as a normal Python program:

    python process_video.py entry_video.mp4

Steps:
1. Read the video frame by frame (OpenCV)
2. Detect the plate (YOLOv8)
3. Select the best frame per vehicle (sharpness, plate size, confidence)
4. Read the plate (OCR), clean the text, vote across frames
5. Write the event to SQLite as soon as a plate is read
6. Apply rules: payment match, flagged list, uncertain reading, anomalies

## Database (SQLite, WAL mode)

| Table | Written by | Purpose |
|---|---|---|
| passages | backend | plate, entry time, exit time, confidence |
| payments | simulated cashier | plate, amount, payment time |
| flagged_plates | script (fictional list) | plates to check |
| alerts | backend rules | type, plate, time, status |

The backend never edits `payments`: it only reads it, as with a real cashier system.

## Frontend (separate application)

A dashboard for the parking operator that reads the database every
1-2 seconds: vehicles present, history, payment status, alerts, statistics.
It has no vision code.

## Demo flow

1. Open the dashboard (empty)
2. Run the backend on an entry video
3. The vehicle appears in the dashboard within a few seconds
4. Insert a payment with `simulate_payment.py`
5. Run the exit video: duration is computed, payment is checked

## Deployment (final step)

Docker Compose with two services (backend, frontend) sharing the database
through a volume.
