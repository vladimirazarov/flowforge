export default function Metrics({ state }) {
  const { metrics, stage } = state;
  if (!metrics.nodes) return null;
  const ratio = metrics.max_shtv ? Math.min(1, metrics.shtv / metrics.max_shtv) : 0;
  return (
    <div className="metrics">
      <div className="metric"><span>Stage</span><strong>{stage}</strong></div>
      <div className="metric"><span>Nodes</span><strong>{metrics.nodes}</strong></div>
      <div className="metric"><span>Cyclomatic</span><strong>{metrics.cc}</strong></div>
      <div className="metric metric-wide">
        <span>SHTV {metrics.shtv} / {metrics.max_shtv}</span>
        <div className="meter"><div className="meter-fill" style={{ transform: `scaleX(${ratio})` }} /></div>
      </div>
    </div>
  );
}
