# Run Your Own Controller

> Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

## Mandatory Hard Safety Rules (Enforced at Every 1-Second Tick)
Any controller benchmarked against GridSmith-Bench **must** enforce these rules outside the policy/optimiser:
1. **Yellow:** `4 s` before red whenever any movement turns off.
2. **All-red / intergreen clearance:** `2 s` after yellow before any conflicting movement turns green.
3. **Minimum green:** `8 s`.
4. **Maximum green:** `60 s` (forced yellow).
5. **Spillback / ring-full gate:** block release or cut past min green when the downstream exit or circulating ring segment ahead exceeds **`80%`** occupancy.
6. **No conflicting greens:**
   - *4-way crossings (left-hand traffic):* dual-ring safe pairs only; main and cross never green together; right turns never green with oncoming straight traffic.
   - *Signalised roundabouts (left-hand traffic):* signals on entries only; only one entry alone or two opposite entries (`{NW, SE}` or `{NE, SW}`) green together; circulating lanes never get a red light.
7. **Skip empty movements** unless a safety recall condition fires (default: Option A vehicle accounting, `timeout = 60 s`).

## Seed Hygiene: Register NEW Seeds
Never tune on or reuse any **burned** test seed below. Generate fresh integers, verify they are absent from `results/seed_registry.csv`, log them before running, and evaluate test seeds **once**.

### Burned Test Seeds (DO NOT REUSE)
- **v1 test** (`burned-test`): 42, 101, 202, 303, 404
- **v4x_r4_test_15** (`burned-test`): 1810113, 1812217, 1814319, 1816429, 1818531, 1820643, 1822757, 1824863, 1826979, 1829091, 1831203, 1833317, 1835429, 1837541, 1839657
- **v4x_r4_out_10** (`burned-test`): 1910113, 1912217, 1914319, 1916429, 1918531, 1920643, 1922757, 1924863, 1926979, 1929091
- **v4x_r4_24h_3** (`burned-test`): 2010113, 2020227, 2030341
- **stage4_final_15** (`burned-test`): 910113, 912217, 914319, 916429, 918531, 920643, 922757, 924863, 926979, 929091, 931203, 933317, 935429, 937541, 939657
- **v5_r2_test_15** (`burned-test`): 1160113, 1162217, 1164319, 1166429, 1168531, 1170643, 1172757, 1174863, 1176979, 1179091, 1181203, 1183317, 1185429, 1187541, 1189657
- **v5_r3_test_15** (`burned-test`): 1510113, 1512217, 1514319, 1516429, 1518531, 1520643, 1522757, 1524863, 1526979, 1529091, 1531203, 1533317, 1535429, 1537541, 1539657
- **v5_r3_out_10** (`burned-test`): 1610113, 1612217, 1614319, 1616429, 1618531, 1620643, 1622757, 1624863, 1626979, 1629091
- **v5_r3_24h_3** (`burned-test`): 1710113, 1720227, 1730341
- **v6_parity_15** (`burned-test`): 2210113, 2212217, 2214319, 2216429, 2218531, 2220643, 2222757, 2224863, 2226979, 2229091, 2231203, 2233317, 2235429, 2237541, 2239657
- **v6_parity_10** (`burned-test`): 2241769, 2243883, 2245997, 2248111, 2250223, 2252337, 2254449, 2256563, 2258677, 2260791
- **v6_parity_24h_3** (`burned-test`): 2270113, 2272217, 2274319
- **v7_heldout_15** (`burned-test`): 3210113, 3212217, 3214319, 3216429, 3218531, 3220643, 3222757, 3224863, 3226979, 3229091, 3231203, 3233317, 3235429, 3237541, 3239657
- **v7_heldout_24h_3** (`burned-test`): 3310113, 3312217, 3314319
- **v8_rb_test_15** (`burned-test`): 4210113, 4212217, 4214319, 4216429, 4218531, 4220643, 4222757, 4224863, 4226979, 4229091, 4231203, 4233317, 4235429, 4237541, 4239657
- **v8_rb_24h_3** (`burned-test`): 4310113, 4312217, 4314319
- **v81_stress_test_10** (`burned-test`): 5110113, 5112217, 5114319, 5116429, 5118531, 5120643, 5122757, 5124863, 5126979, 5129091
- **v9_rb_test_15** (`burned-test`): 6210113, 6212217, 6214319, 6216429, 6218531, 6220643, 6222757, 6224863, 6226979, 6229091, 6231203, 6233317, 6235429, 6237541, 6239657
- **v9_rb_24h_5** (`burned-test`): 6310113, 6312217, 6314319, 6316429, 6318531

## Minimal Integration Flow
1. Clone `https://github.com/CognitoServe/GridSmith` (MIT code) and install Eclipse SUMO `1.29.0`.
2. Point SUMO at `networks/chandigarh_rb6/chandigarh_rb6.net.xml` or `networks/chandigarh_3x2/chandigarh_3x2.net.xml`.
3. Generate routes for your **new** seeds using `demand/generate_rb6.py` or `demand/generate_chandigarh_3x2.py`.
4. Wrap your controller inside `envs/roundabout_env.py` or `envs/grid_3x2_env.py` (noting the documented `v1-capsemantics` caveat for crossings), keeping the independent per-tick auditor enabled.
5. Compare backlog-inclusive delay (`bl_delay_s`), teleports, collisions, collapses, and safety violations against `results/runs.csv`.
