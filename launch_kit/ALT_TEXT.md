# Carousel Alt Text (`gridsmith_carousel.pdf`)

Minimum body text size: `38 px` (`28.5 pt`) on `1080×1350` slides. All numbers generated from `docs/data/claims.json`.

1. **Slide 1 (Hook):** Dark cover slide titled "Same traffic. Two signal systems." asking whether adaptive traffic-signal control beats a well-tuned fixed-time plan. States simulation only using Chandigarh OpenStreetMap road geometry with synthetic demand, not real data.
2. **Slide 2 (What I built):** Lists the 6-junction grid (4-way crossings and signalised roundabouts), hard safety shield (4 s yellow, 2 s all-red, 8–60 s green, no conflicts), GridSmith OAC (optimisation-based adaptive control, not a learned policy), and experimental GridSmith-RL shared PPO policy.
3. **Slide 3 (Fair test):** Large number 0 safety violations across 9,568,379 checked signal changes. Notes comparable crossings tuning budgets (324 vs 308 evaluations), fresh seeds run once, and backlog-inclusive delay.
4. **Slide 4 (Crossings):** Big figure -23.2% delay on 4-way crossings over 24 h (63.23 s to 48.58 s, Safe mode, 3 simulated days). Notes early Round 4 default recall vs legacy 106.06 s FT was -59.4%; after adding lead-lag parity (91.99 s to 63.23 s), Safe mode is -23.2%.
5. **Slide 5 (Roundabouts):** Big figure -9.9% delay on signalised roundabouts over 24 h (29.45 s to 26.55 s, v8.1, 3 simulated days). Off-peak -12.9% (15/15); evening -2.5% marked unconfirmed after a post-test 80 s fixed-time scan was ~4% better.
6. **Slide 6 (Honest failures):** Lists roundabout morning peak tie (+1.3% round 1, +3.3% round 2), both plans collapsing at 1.1× assumed demand (ring 9.4% full), and crossings 90% sweep shrinking to -9.5%.
7. **Slide 7 (RL study):** Crossings RL findings: shared PPO beat joint PPO (49.44 s vs 65.99 s, 0 vs 6 collapses), residual RL matched OAC on validation (46.46 s vs 46.40 s), unseen 1 h RL beat FT (-16.8%) but lost to OAC (+19.5%), and failed 24 h (123.0 s vs 64.3 s).
8. **Slide 8 (Open dataset):** GridSmith-Bench v1 (tag data-v1.10): 3,506 evaluation runs (excludes tuning and exploration runs), networks, safety audits, replays, and an offline pandas-only notebook under ODbL-1.0 / MIT.
9. **Slide 9 (Links & disclaimer):** Built by Rehaan Khan. Links to cognitoserve.github.io/GridSmith/ and github.com/CognitoServe/GridSmith, noting it is not real Chandigarh data, with no pedestrians or lane-less filtering.
