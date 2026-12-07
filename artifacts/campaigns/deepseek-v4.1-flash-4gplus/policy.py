import numpy as np

def score(state, ctx):
    MAX_HORIZON = 4
    BEAM_WIDTH = 8
    STAY_TIE_EPS = 5e-6
    TERM_SHORTAGE_W = 0.55
    TERM_LOWBUF_W = 0.25
    MID_TERM_WEIGHT = 0.40

    bitrates = np.asarray(ctx.get("bitrates_kbps", []), dtype=float).reshape(-1)
    k = bitrates.size
    if k == 0:
        return np.zeros(0, dtype=float)

    valid = np.isfinite(bitrates) & (bitrates > 1e-9)
    bitrates = bitrates.copy()
    bitrates[~valid] = 0.0
    if not np.any(valid):
        return np.zeros(k, dtype=float)

    valid_idx = np.flatnonzero(valid).astype(int)
    first_valid = int(valid_idx[0])

    chunk_len = float(ctx.get("chunk_len_s", 4.0))
    if not np.isfinite(chunk_len) or chunk_len <= 0.0:
        chunk_len = 4.0

    buffer_max = float(ctx.get("buffer_max_s", 30.0))
    if not np.isfinite(buffer_max) or buffer_max <= 0.0:
        buffer_max = 30.0

    smooth_penalty = float(ctx.get("smooth_penalty", 1.0))
    if not np.isfinite(smooth_penalty) or smooth_penalty < 0.0:
        smooth_penalty = 1.0

    rebuf_penalty = float(ctx.get("rebuf_penalty", 4.3))
    if not np.isfinite(rebuf_penalty) or rebuf_penalty < 0.0:
        rebuf_penalty = 4.3

    rtt = float(ctx.get("link_rtt_s", 0.08))
    if not np.isfinite(rtt) or rtt < 0.0:
        rtt = 0.0

    buffer_s = float(state.get("buffer_s", 0.0))
    if not np.isfinite(buffer_s) or buffer_s < 0.0:
        buffer_s = 0.0
    buffer_s = min(buffer_s, buffer_max)

    try:
        last_idx = int(state.get("last_bitrate_idx", 0))
    except Exception:
        last_idx = 0
    if last_idx < 0 or last_idx >= k or not valid[last_idx]:
        last_idx = first_valid

    try:
        chunk_remain = int(state.get("chunk_remain", 0))
    except Exception:
        chunk_remain = 0
    if chunk_remain < 0:
        chunk_remain = 0

    rebuffer_sec = float(state.get("rebuffer_sec", 0.0))
    if not np.isfinite(rebuffer_sec) or rebuffer_sec < 0.0:
        rebuffer_sec = 0.0

    hist = np.asarray(state.get("throughput_hist_mbps", []), dtype=float).reshape(-1)
    hist = hist[np.isfinite(hist) & (hist > 1e-6)]

    next_sizes = np.asarray(state.get("next_chunk_sizes_bytes", []), dtype=float).reshape(-1)
    future_sizes = np.asarray(state.get("future_chunk_sizes_bytes", []), dtype=float)

    fallback_sizes = np.maximum(bitrates, 1.0) * 1000.0 * chunk_len / 8.0

    if future_sizes.ndim == 1:
        if future_sizes.size == k:
            future_sizes = future_sizes.reshape(1, k)
        else:
            future_sizes = np.empty((0, k), dtype=float)

    if future_sizes.ndim != 2 or future_sizes.shape[1] != k:
        future_sizes = np.empty((0, k), dtype=float)

    if future_sizes.shape[0] == 0:
        if next_sizes.size == k:
            row = next_sizes.copy()
        else:
            row = fallback_sizes.copy()
        row = np.where(np.isfinite(row) & (row > 0.0), row, fallback_sizes)
        future_sizes = row.reshape(1, k)
    else:
        future_sizes = future_sizes.copy()
        bad = (~np.isfinite(future_sizes)) | (future_sizes <= 0.0)
        if np.any(bad):
            fb = np.broadcast_to(fallback_sizes, future_sizes.shape)
            future_sizes[bad] = fb[bad]

    rows = future_sizes.shape[0]
    if rows <= 0:
        future_sizes = fallback_sizes.reshape(1, k)
        rows = 1

    if chunk_remain > 0:
        horizon = min(MAX_HORIZON, rows, max(1, chunk_remain))
    else:
        horizon = min(MAX_HORIZON, rows)
    horizon = int(max(1, min(horizon, rows)))
    future_sizes = future_sizes[:horizon, :].copy()

    positive = bitrates[valid]
    min_br_mbps = float(np.min(positive)) / 1000.0 if positive.size else 0.1
    buf_ratio = min(max(buffer_s / max(buffer_max, 1e-6), 0.0), 1.0)

    if hist.size > 0:
        recent = hist[-10:]
        mean_tp = float(np.mean(recent))
        med_tp = float(np.median(recent))
        std_tp = float(np.std(recent))

        if recent.size >= 4:
            lower_tp = float(np.percentile(recent, 18))
        elif recent.size >= 2:
            q = float(np.percentile(recent, 20))
            lower_tp = 0.58 * q + 0.42 * float(np.min(recent))
        else:
            lower_tp = float(recent[0])

        harm_tp = float(recent.size / np.sum(1.0 / np.maximum(recent, 1e-6)))

        if recent.size > 1:
            w = np.linspace(0.65, 1.35, recent.size)
            w = w / np.sum(w)
            ewm = float(np.sum(recent * w))
            trend = float((recent[-1] - recent[0]) / max(mean_tp, 1e-6))
        else:
            ewm = float(recent[0])
            trend = 0.0

        trend = float(np.clip(trend, -0.38, 0.38))
        cv = std_tp / max(mean_tp, 1e-6)

        base = 0.50 * lower_tp + 0.25 * harm_tp + 0.16 * med_tp + 0.09 * ewm

        safety = 0.60 + 0.32 * buf_ratio - min(0.20, 0.26 * cv) + 0.05 * trend
        if rebuffer_sec > 1e-3:
            safety *= max(0.52, 1.0 - min(0.48, 0.18 * rebuffer_sec))
        safety = float(np.clip(safety, 0.42, 0.97))

        forecast = base * safety

        last_w = 0.18 + 0.32 * (1.0 - buf_ratio)
        if trend < 0.0:
            last_w += min(0.22, -0.48 * trend)
        last_w = float(np.clip(last_w, 0.09, 0.73))

        forecast = (1.0 - last_w) * forecast + last_w * float(recent[-1])

        if trend < -0.04:
            forecast *= (1.0 + 0.32 * trend)

        if buf_ratio < 0.28:
            forecast = min(forecast, 0.88 * float(recent[-1]) + 1e-6)

        if not np.isfinite(forecast) or forecast <= 1e-6:
            forecast = max(min_br_mbps * 0.58, 0.05)
    else:
        forecast = max(min_br_mbps * 0.58, 0.05)

    forecast = max(float(forecast), 0.01)
    quality = bitrates / 1000.0

    dtime = np.empty((horizon, k), dtype=float)
    for step in range(horizon):
        sizes = future_sizes[step]
        d = sizes * 8.0 / (forecast * 1e6) + rtt
        d = np.where(np.isfinite(d) & (d >= 0.0), d, 1e6)
        dtime[step] = d

    target_buffer = min(buffer_max, max(2.2 * chunk_len, 0.42 * buffer_max, 5.5))
    target_buffer = max(target_buffer, 1e-6)

    term_weight = 1.0
    if chunk_remain > 0 and horizon >= chunk_remain:
        term_weight = 0.0

    def terminal_penalty(buf):
        if term_weight <= 0.0:
            return 0.0
        b = buf
        if b < 0.0:
            b = 0.0
        elif b > buffer_max:
            b = buffer_max
        shortage = max(0.0, target_buffer - b) / max(target_buffer, 1e-6)
        low_buf = max(0.0, chunk_len - b) / max(chunk_len, 1e-6)
        return -rebuf_penalty * (
            TERM_SHORTAGE_W * shortage + TERM_LOWBUF_W * low_buf
        ) * term_weight

    def transition(h, j, buf, last):
        d = dtime[h, j]
        if d > buf:
            rb = d - buf
            nb = chunk_len
        else:
            rb = 0.0
            nb = buf - d + chunk_len

        if nb < 0.0:
            nb = 0.0
        elif nb > buffer_max:
            nb = buffer_max

        sw = smooth_penalty * abs(bitrates[j] - bitrates[last]) / 1000.0
        q = quality[j] - rebuf_penalty * rb - sw
        return q, nb

    scores = np.full(k, -1e12, dtype=float)

    for i in valid_idx:
        q0, nb0 = transition(0, i, buffer_s, last_idx)
        acc0 = q0

        if horizon == 1:
            best_total = acc0 + terminal_penalty(nb0)
        else:
            beams = [(acc0, nb0, i)]
            for h in range(1, horizon):
                candidates = []
                final_step = (h == horizon - 1)
                for acc, buf, last in beams:
                    for j in valid_idx:
                        q, nb = transition(h, j, buf, last)
                        new_acc = acc + q
                        tp = terminal_penalty(nb)
                        if final_step:
                            priority = new_acc + tp
                        else:
                            priority = new_acc + MID_TERM_WEIGHT * tp
                        candidates.append((priority, new_acc, nb, j))

                candidates.sort(key=lambda x: x[0], reverse=True)
                beams = [
                    (new_acc, nb, j)
                    for _, new_acc, nb, j in candidates[:BEAM_WIDTH]
                ]

            best_total = -1e30
            for acc, buf, _ in beams:
                val = acc + terminal_penalty(buf)
                if val > best_total:
                    best_total = val

        scores[i] = best_total

    if valid[last_idx]:
        scores[last_idx] += STAY_TIE_EPS

    scores = np.where(np.isfinite(scores), scores, -1e12)
    scores[~valid] = -1e12

    return scores
