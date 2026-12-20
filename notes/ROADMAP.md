# Roadmap (approved by Rehaan, 2026-12-20)
1. Lock the final candidate: Stage D v2 + Option A (vehicle accounting recall).
   Re-run final hold-out on NEVER-USED seeds. Test correlated sensor failure.
   Freeze, hash, tag. STATUS: frozen as v3-final-candidate (awaiting owner review)
2. Real Chandigarh map: 6 connected signalised junctions around Sector 33
   (known signals: 32/33, 33/34, 33/45 Shanti Path; other 3 chosen from
   OpenStreetMap). Build the SUMO network from OSM, then check lanes, turn
   lanes and signal layout by hand. User approves the junction list first.
3. Real traffic numbers + calibration (the hardest step): phone-video counts
   (morning and evening, 15 min bins), mixed traffic (two-wheelers, autos,
   buses). Validate simulation against reality (queues, jam times, Google
   typical travel times). No claims without this.
4. Retune and test on Chandigarh: retune Stage D on the real layout, add
   pedestrians, sensor failure, AI-outage fallback, 24-hour run, emergency
   vehicle priority. Compare against current real-world timing (fixed-time)
   AND actuated, and state clearly which one each claim is against.
5. 3D demo (last): Three.js replay, side by side, live counters, 20-30 min.
   Call it a "validated simulation prototype" until step 3 is done properly.

Known risks: gain over actuated is small (~4-5% clean, ~2% with 10% invisible
vehicles). SUMO models lane-less Indian traffic poorly. Option A assumes
upstream counters still see a car when the stop-bar detector misses it.
