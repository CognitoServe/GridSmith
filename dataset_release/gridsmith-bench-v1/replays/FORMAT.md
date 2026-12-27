# Binary Replay Format (`.rbz`)

> Synthetic SUMO simulation using real OpenStreetMap road geometry; traffic, demand levels and the "current-style" signal plan are assumed and NOT validated against real Chandigarh data. Not real traffic data.

Each `.rbz` file is a **gzip-compressed little-endian binary stream** designed for compact browser replay (`10 Hz` sampling).

## File Header (`16 bytes`)
| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `uint32` | `magic` | `0x52423635` (ASCII `"56BR"`) |
| 4 | `uint16` | `hz` | Sample rate (`10`) |
| 6 | `uint16` | `total_frames` | Number of frames in stream |
| 8 | `uint32` | `reserved_0` | Reserved |
| 12 | `uint32` | `reserved_1` | Reserved |

## Frame Record (`20 bytes` header + `n_veh * 10 bytes`)
| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `uint16` | `t_ds` | Simulation time in deciseconds (`t_ds / 10.0` s) |
| 2 | `uint16` | `n_veh` | Active vehicles in frame |
| 4 | `uint16` | `cw` | Currently waiting vehicles (`speed < 0.1 m/s`) |
| 6 | `uint16` | `thru` | Completed throughput since start of clip |
| 8 | `uint16` | `stuck` | Stuck/long-wait vehicle count |
| 10 | `uint16` | `aw_ds` | Mean wait in deciseconds (`aw_ds / 10.0` s) |
| 12 | `uint32` | `tls_lo` | Packed 2-bit TLS states (entries 0..15; `0=red, 1=yellow, 2=green`) |
| 16 | `uint32` | `tls_hi` | Packed 2-bit TLS states (entries 16..23) |

## Vehicle Record (`10 bytes` each)
| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `uint16` | `veh_idx` | Stable vehicle index within replay |
| 2 | `int16` | `x10` | X position in decimetres (`x10 / 10.0` m) |
| 4 | `int16` | `y10` | Y position in decimetres (`y10 / 10.0` m) |
| 6 | `uint16` | `angle_u16` | Heading angle quantized to `[0, 65535]` |
| 8 | `uint8` | `flags` | Bits `0..2`: vehicle class (`0=car, 1=2w, 2=auto, 3=bus, 4=truck`); bit `6`: slow; bit `7`: braking/long wait |
| 9 | `uint8` | `speed_dm` | Speed quantized in decimetres/s or reserved byte |
