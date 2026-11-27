const STAGE_INFO = {
  generate: { title: 'Shape the graph', hint: 'Random structured CFG' },
  paths: { title: 'Find test paths', hint: 'Paths for the coverage criterion' },
  conditions: { title: 'Temper conditions', hint: 'Branch and loop conditions' },
  operations: { title: 'Fill with operations', hint: 'Code up to the complexity target' },
};
const CRITERIA = [
  ['NC', 'Node'], ['EC', 'Edge'], ['EPC', 'Edge-pair'], ['PPC', 'Prime path'],
];

export default function Sidebar({ state, settings, onSettings, actions, busy, focusNode }) {
  const done = state.stage ? (state.stage === 'reset' ? 0 : state.stages.indexOf(state.stage) + 1) : -1;
  const set = (key) => (value) => onSettings({ ...settings, [key]: value });

  return (
    <aside className="sidebar">
      <header className="brand">
        <span className="brand-mark" aria-hidden="true" />
        <div>
          <h1>FlowForge</h1>
          <p>CFG → C code → test inputs</p>
        </div>
      </header>

      <section className="section">
        <h2 className="section-title">Blueprint</h2>
        <label className="field">
          <span>Seed</span>
          <div className="seed">
            <input
              type="number"
              value={settings.seed}
              onChange={(e) => {
                const seed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(seed)) set('seed')(seed);
              }}
            />
            <button
              className="icon-btn"
              title="Random seed"
              aria-label="Random seed"
              onClick={() => set('seed')(Math.floor(Math.random() * 100000))}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21 12a9 9 0 1 1-3-6.7" />
                <path d="M21 4v5h-5" />
              </svg>
            </button>
          </div>
        </label>
        <div className="field">
          <span>Complexity</span>
          <div className="segmented">
            {[1, 2, 3, 4].map((c) => (
              <button key={c} className={settings.complexity === c ? 'on' : ''} onClick={() => set('complexity')(c)}>
                {c}
              </button>
            ))}
          </div>
        </div>
        <div className="field">
          <span>Coverage</span>
          <div className="segmented">
            {CRITERIA.map(([value, name]) => (
              <button
                key={value}
                title={`${name} coverage`}
                className={settings.criterion === value ? 'on' : ''}
                onClick={() => set('criterion')(value)}
              >
                {value}
              </button>
            ))}
          </div>
        </div>
        <button className="btn btn-primary btn-block" disabled={!!busy} onClick={actions.forge}>
          {busy === 'forge' ? 'Forging…' : 'Forge program'}
        </button>
      </section>

      <section className="section">
        <div className="section-row">
          <h2 className="section-title">Pipeline</h2>
          <button className="link-btn" disabled={!!busy} onClick={actions.reset}>Start over</button>
        </div>
        <ol className="stages">
          {state.stages.map((stage, i) => {
            const status = i < done ? 'done' : i === done ? 'next' : 'later';
            return (
              <li key={stage} className={`stage is-${status} ${busy === stage ? 'is-busy' : ''}`}>
                <span className="stage-dot" aria-hidden="true" />
                <div className="stage-text">
                  <strong>{STAGE_INFO[stage].title}</strong>
                  <small>{STAGE_INFO[stage].hint}</small>
                </div>
                {status === 'next' && (
                  <button className="btn btn-small" disabled={!!busy} onClick={() => actions.stage(stage)}>
                    Run
                  </button>
                )}
              </li>
            );
          })}
        </ol>
        {done < 0 && <p className="note">Start over to step through the stages one at a time.</p>}
      </section>

      <section className="section inspector">
        <h2 className="section-title">Node</h2>
        {focusNode ? <NodeDetails node={focusNode} /> : <p className="note">Hover or click a node.</p>}
      </section>
    </aside>
  );
}

function NodeDetails({ node }) {
  const ratio = node.maxShtv ? Math.min(1, node.shtv / node.maxShtv) : 0;
  const kind = node.isEntry ? 'Entry' : node.isExit ? 'Exit' : node.isLoopHeader ? 'Loop header' : node.isBranch ? 'Branch' : 'Block';
  return (
    <div className="node-details">
      <div className="node-head">
        <span className="node-badge">{node.id}</span>
        <span>{kind}</span>
        <span className="muted">depth {node.depth}</span>
      </div>
      <div className="meter" title={`SHTV ${node.shtv} of ${node.maxShtv}`}>
        <div className="meter-fill" style={{ transform: `scaleX(${ratio})` }} />
      </div>
      <div className="meter-caption">
        <span>Complexity (SHTV)</span>
        <span>{node.shtv} / {node.maxShtv}</span>
      </div>
      {node.ops.length > 0 ? (
        <pre className="ops">{node.ops.join('\n')}</pre>
      ) : (
        <p className="note">No operations.</p>
      )}
    </div>
  );
}
