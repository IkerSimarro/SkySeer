---
name: first-light
description: Guide the SkySeer station's first nights on the real Raspberry Pi and record what it measured. Works out which step of docs/first-light.md the author is on, pulls each night's numbers from the station's dashboard API (plate solve, satellites named, meteors, the Moon, cut-off nights), lists named satellites to check against Heavens-Above, and appends the results to docs/first-light-results.md. Use this whenever the author is building or running the station, or says "first light", "the station is up", "last night's results", "how did the station do", "fill in the table", "check the Pi", or brings numbers from the Pi, even if they don't name the skill.
---

# First light

The plan is [docs/first-light.md](../../../docs/first-light.md) (phases A-D and the "What to
write down" table). This skill runs it with the author and keeps the measurements honest.
Results go in `docs/first-light-results.md` (create it from the template below the first
time); that file is what the README's real-sky results are later written from.

## 1. Find where we are

Ask, or work it out from what the author says: parts arrived? (A) installed and tested on
the desk? (B) first night outside? (C) the morning after? (D) a week of nights? Then do
only that phase's steps from docs/first-light.md, one at a time, explaining each in plain
English.

## 2. Reach the station (read-only)

The dashboard API answers on the home network; nothing here changes the Pi:

```
curl -s http://skyseer.local:8000/api/health          # running? mode, Sun, Moon, GPS, errors
curl -s http://skyseer.local:8000/api/sessions        # every night; meta holds the details
curl -s http://skyseer.local:8000/api/sessions/ID/report
curl -s "http://skyseer.local:8000/api/events?session_id=ID&label=Satellite&limit=500"
```

If `skyseer.local` doesn't answer, ask for the Pi's IP address. Commands that run *on* the
Pi (pytest, `tools/perf_station.py`, `chronyc tracking`, `vcgencmd measure_temp`,
`journalctl -u skyseer`) are run by the author over SSH, who pastes the output. Use
`ssh` yourself only if they have set up key-based login; never type or ask for a password.

## 3. What to pull from a night

From the night's session `meta` and its report:
- **Plate solve:** `meta.calibration`: `stars_matched`, `rms_px`, `fov_h` x `fov_v`
  (predicted 55° x 43° for the 6 mm lens), `meta.pointing`.
- **Throughput and health:** `meta.frames`, the hours observed, `meta.interrupted`
  (a cut-off night), `/api/health` temperature and disk.
- **Objects:** the report's `counts`, `identified_satellites`, `showers`, `rejected`.
- **The Moon:** `meta.moon` (phase, hours up, minutes in the picture) and the report's
  `near_moon`; open those events and ask the author whether each is real or glare.

## 4. Check satellite names independently

SkySeer's names come from CelesTrak orbits, so checking them against the same orbits
proves nothing. List up to 10 named passes as a table (time UTC, name, NORAD ID, from
alt/az to alt/az, magnitude) and have the author compare them with
[Heavens-Above](https://heavens-above.com) for the station's location and that night:
time, direction and rough brightness. Record checked / right / wrong. A wrong name is a
bug: keep the event's id and investigate it, never just drop it from the count.

## 5. Record it

Append one dated section per night to `docs/first-light-results.md`:

```markdown
## 2027-01-03 night (Madrid, Quadrantids peak)

Conditions: clear until 02:00, then cloud; Moon 13%, up 2 h.

| Measurement | Result | Source |
|---|---|---|
| Plate solve | 74 stars, 0.9 px, FOV 54.8° x 41.2° | run.json calibration |
| Satellites | 31 named; 10 checked on Heavens-Above, 10 right | report + author's check |
| ...
```

Rules, as everywhere in this project: only numbers that were measured, with where each
came from; say what went wrong as plainly as what went right; note the conditions
(cloud, Moon, haze), because they explain the counts. A missing measurement stays `__`,
not a guess.

## 6. When a phase is done

Fill the matching rows of the table in docs/first-light.md, commit (message with the
measured effect), and when there are real-sky results worth showing, suggest the
`portfolio-update` skill to rewrite the README's results and limitations from them.
