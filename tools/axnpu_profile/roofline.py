# SPDX-License-Identifier: Apache-2.0

from math import isfinite

from .parser import ProfHW, ProfMeta

PEAK_BW_GBPS = 34.1
SUSTAINED_BW_GBPS = 28.0


def _metrics(weights: int, kv: int, duration_us: float, official_tps: float | None) -> dict:
    read = weights + kv
    eff = read / (1000 * duration_us) if duration_us else None
    lower_ms = read / (SUSTAINED_BW_GBPS * 1e6)
    result = dict(
        weight_bytes=weights, kv_read_bytes=kv, read_bytes=read, duration_us=duration_us,
        eff_gbps=eff, utilization_pct=100 * eff / SUSTAINED_BW_GBPS if eff is not None else None,
        lower_bound_ms=lower_ms, max_tps=1000 / lower_ms if read else None,
        peak_lower_bound_ms=read / (PEAK_BW_GBPS * 1e6),
        peak_max_tps=PEAK_BW_GBPS * 1e9 / read if read else None,
    )
    if official_tps is not None:
        required = read * 2 * official_tps / 1e9
        result.update(required_gbps=required, bandwidth_multiplier=required / eff if eff else None,
                      required_vs_sustained=required / SUSTAINED_BW_GBPS)
    return result


def roofline(meta: ProfMeta, total_us: float, per_layer_us: dict[str, float],
             kv_pos: int | None = None, official_tps: float | None = None,
             *, hw: ProfHW | None = None) -> dict:
    pos = meta.kv_pos if kv_pos is None else kv_pos
    if pos < 0 or not isfinite(total_us) or total_us <= 0:
        raise ValueError("invalid history length or duration")
    if official_tps is not None and (not isfinite(official_tps) or official_tps <= 0):
        raise ValueError("invalid official throughput")
    # Each history position reads both K and V in 16 bit format.
    kv = 2 * 2 * meta.kv_dim * pos
    weights = sum(meta.layer_bytes) + meta.post_bytes
    report = _metrics(weights, meta.layers * kv, total_us, official_tps)
    report.update(peak_gbps=PEAK_BW_GBPS, sustained_gbps=SUSTAINED_BW_GBPS, kv_pos=pos)
    # The bus monitor covers the entire step and cannot attribute traffic to layers.
    if hw is not None and hw.ddr_rd_bytes is not None:
        nominal = report["read_bytes"]
        report.update(ddr_rd_bytes=hw.ddr_rd_bytes, ddr_rd_gbps=hw.ddr_rd_bytes / (1000 * total_us),
                      ddr_read_amplification=hw.ddr_rd_bytes / nominal if nominal else None)
    if hw is not None and hw.ddr_wr_bytes is not None:
        report.update(ddr_wr_bytes=hw.ddr_wr_bytes, ddr_wr_gbps=hw.ddr_wr_bytes / (1000 * total_us))
    layers = {}
    for i, size in enumerate((*meta.layer_bytes, meta.post_bytes)):
        name = "post" if i == meta.layers else f"L{i}"
        duration = per_layer_us.get(name, 0)
        if not isfinite(duration) or duration < 0:
            raise ValueError(f"invalid duration for {name}")
        layers[name] = _metrics(size, 0 if name == "post" else kv, duration, official_tps)
    report["per_layer"] = layers
    return report
