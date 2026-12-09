# Five-minute AERIS demonstration

<!-- DEMO-START -->
[Watch the narrated AERIS demonstration](<system_demo.mp4>). It covers startup, inference, feedback, backend evidence, monitoring and input rejection.
<!-- DEMO-END -->

## Before recording

1. Finish the [full local setup](../README.md). Run **python deployment/demo.py proof** and confirm the learner and scrape are up. Use separate browser profiles for administrator, technician and occupant.
2. Sign in to Grafana privately. Open [operations](http://127.0.0.1:3001/d/aeris-operations), [feedback](http://127.0.0.1:3001/d/aeris-feedback) and [learning](http://127.0.0.1:3001/d/aeris-learning). Select test and the last 15 minutes. Open [targets](http://127.0.0.1:9091/targets) and [Prometheus query](http://127.0.0.1:9091/query). Execute **aeris_requests_total{cohort="test"}** in table view and note the starting count.
3. Open the samples folder. Practice the cooling-valve file once. Keep the demonstration cohort selected. Use Unsure without a confirmed condition or independent inspection claim.
4. Stop only the app with **python deployment/demo.py pause-app**. This preserves the database and monitoring. Server restart invalidates browser sessions. Plan a recording pause or cut for private sign-in after starting it again.
5. Close personal applications, notifications, password managers, login files, account menus and unrelated tabs. Never show Docker environment inspection, Supabase keys, Studio home, raw logs, cookies, private notes or terminal history. Use a clean terminal in the repository. Test a short recording for readable text and microphone audio.

## Run and narrate

| Time | Show | Suggested narration |
|---|---|---|
| 0:00–0:35 | Run **python deployment/demo.py start**, then **python deployment/demo.py status**. | “I’m starting the AERIS application in our local Docker deployment. The Python service handles predictions. A separate learner handles updates. Prometheus collects metrics and Grafana displays them. Supabase provides authentication and PostgreSQL.” |
| Private cut | Pause or stop recording. Sign in again in each profile. Close all login views. Resume on the admin workspace. | Never include the sign-in interval in the published video. |
| 0:35–1:30 | Admin → Live input & prediction → Demonstration → CoolingSeason → Upload or paste CSV → choose 03_AERIS_Cooling_Valve_Fault.csv → Run prediction now. Show review status, confidence and stage comparison. | “This recorded example contains fifteen minutes of ten channels. The active model suggests a cooling-valve fault. The review decision remains separate from confidence. V0 learned from source data, V1 added confident guesses, and V2 added simulated reviewed labels. Each stage sees the same input.” |
| 1:30–2:10 | Technician feedback → refresh → newest case → Unsure. Leave confirmed condition empty. Add “Demonstration only. Inspection pending.” Save feedback. Switch to occupant Area overview. | “A technician can preserve uncertainty without creating a training label. The occupant sees a general assessment for the assigned area. The administrator has access to model details.” |
| 2:10–2:50 | Run **python deployment/demo.py proof**. Point to the newest case, stage count and reviewed flag. | “This is a read-only query against the PostgreSQL case ledger. It joins the prediction, stored comparisons and feedback. The latest case has three comparisons. The review flag records a response. It does not establish a verified diagnosis.” |
| 2:50–3:55 | Show the UP scrape target. Execute the same Prometheus query again. Compare with the starting count. Refresh Grafana operations, feedback and learning. | “Prometheus scrapes every five seconds. The test request count has changed. Operations shows health and review workload. Feedback separates responses from verified labels. Learning shows worker and promotion state. A healthy scrape alone says nothing about diagnostic accuracy.” |
| 3:55–4:30 | Return to admin. Select 05_AERIS_Bad_Input_14_Rows.csv. Show the validation message. If enabled, click Run. | “This input has only fourteen rows. The interface requires fifteen and rejects it before issuing a new diagnosis. A client-side rejection may never reach the backend counter.” |
| 4:30–5:00 | Show the administrator V0 / V1 / V2 retrospective comparison. | “On 1,136 retrospective target windows, macro F1 rose from 0.2131 to 0.2573, below our 0.70 goal. The review labels were simulated. The system supports supervised research and cannot control equipment.” |

Describe what actually appears. If a count has not moved, wait for a scrape and refresh. If the review flag is false, check the case and cohort. Never invent a successful check.

## Recording settings

[OBS Studio](https://obsproject.com/) works well on Windows. In Settings → Video choose 1920 × 1080 and 30 fps. Add Display Capture on a clean display, confirm Mic/Aux moves when speaking, and mute Desktop Audio. In Output use H.264 and MKV. File → Remux Recordings creates an MP4. If Pause is unavailable, record separate clips and join them in a video editor, excluding all sign-in footage. Watch the exported MP4 from beginning to end, including transitions. Check the actual audio and the final file size.

For a file below 95 MB use videos/system_demo.mp4 and link it here and in the root README. For a larger file, use a viewer-accessible hosted link in both places. Test playback signed out. A five-minute 1080p file can exceed the limit. For an optional smaller copy with FFmpeg, run this in the recording directory and inspect the result for legibility.

~~~powershell
ffmpeg -i recording.mp4 -c:v libx264 -b:v 2100k -maxrate 2200k -bufsize 4200k -c:a aac -b:a 96k -movflags +faststart system_demo.mp4
~~~

If compression makes labels hard to read, keep the high-quality original and use a hosted link. Re-record any exposed secret and rotate it before distribution.
