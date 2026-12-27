import { useState } from "react";
import { fmt, type Context } from "./api";

export default function Experience({ run }: Context) {
  const [loss, set] = useState(false),
    e = run.extra,
    b = e.bootstrap;
  if (!b?.return_percentiles) return null;
  const q = loss ? b.max_drawdown_percentiles : b.return_percentiles;
  const width = q.p95 - q.p05;
  const p = width ? (100 * (q.p50 - q.p05)) / width : 50;
  const gap = Number(run.metrics[0].value) - Number(run.metrics[1].value);
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">Block bootstrap · {fmt(b.paths)} paths</div>
          <h2>Range of simulated outcomes</h2>
        </div>
        <div className="seg">
          <button aria-pressed={!loss} onClick={() => set(false)}>
            Return
          </button>
          <button aria-pressed={loss} onClick={() => set(true)}>
            Max drawdown
          </button>
        </div>
      </div>
      <div className="dist">
        <span className="meter">
          <i style={{ width: p + "%" }} />
          <em style={{ left: p + "%" }} />
        </span>
      </div>
      <div className="rail">
        <div>
          <small>5th percentile</small>
          <b>{fmt(q.p05, 2)}%</b>
        </div>
        <div style={{ textAlign: "center" }}>
          <small>Median</small>
          <b className="em">{fmt(q.p50, 2)}%</b>
        </div>
        <div style={{ textAlign: "right" }}>
          <small>95th percentile</small>
          <b>{fmt(q.p95, 2)}%</b>
        </div>
      </div>
      <div className="inspect">
        <div>
          <small>Strategy vs holding</small>
          <b>
            {gap > 0 ? "+" : ""}
            {fmt(gap, 2)} pp
          </b>
        </div>
        <div>
          <small>Strategy drawdown</small>
          <b>{fmt(e.random_forest_max_drawdown_percent, 2)}%</b>
        </div>
        <div>
          <small>Historical mean policy return</small>
          <b>{fmt(e.mean_policy_return_percent, 2)}%</b>
        </div>
      </div>
      <p className="hint">
        The marker shows the median in the central 90% of resampled paths. Each
        path reuses blocks of {b.block_length_sessions} observed sessions.
        Future market conditions can differ.
      </p>
    </section>
  );
}
