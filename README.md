# CS 441 Final Project: Predicting CUMTD Bus Delays

Saksham Aggarwal and Miraya Jain, CS 441 Applied Machine Learning, Fall 2026, UIUC.

We predict how late a CUMTD bus will reach a campus stop 15, 30 and 45 minutes ahead of its scheduled arrival.

## Data collection
`mtd_logger.py` polls MTD's developer API and saves the raw responses:
- every 30 s: positions of all buses (`getvehicles`)
- every 60 s: MTD's expected departures at 7 campus stops (`getdeparturesbystop`, 60-minute preview)
- every 15 min: current weather in Champaign (Open-Meteo)
- once a day: MTD's GTFS schedule

It runs on GitHub Actions (`.github/workflows/logger.yml`) in ~6-hour chunks, and each chunk commits its data to `data/YYYY-MM-DD/`. Run `python check_data.py` to see how many records have been logged per day.
