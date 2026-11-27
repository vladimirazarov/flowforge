import { memo } from 'react';

function PathsPanel({ paths, parameters, selected, onSelect }) {
  if (!paths.length) return <p className="note pad">Test paths appear after “Find test paths”.</p>;
  const withInputs = paths.filter((p) => Object.keys(p.test_inputs || {}).length).length;

  return (
    <div className="paths">
      <p className="paths-summary">
        <strong>{withInputs}</strong> of {paths.length} paths have inputs. Click a path to trace it.
      </p>
      <ul>
        {paths.map((p) => {
          const inputs = p.test_inputs || {};
          const has = Object.keys(inputs).length > 0;
          return (
            <li key={p.path_id}>
              <button
                className={`path ${selected === p.path_id ? 'is-on' : ''} ${has ? '' : 'is-infeasible'}`}
                onClick={() => onSelect(selected === p.path_id ? null : p.path_id)}
              >
                <div className="path-head">
                  <span className="path-id">#{p.path_id}</span>
                  <span className="path-inputs">
                    {has
                      ? parameters.map((name) => `${name} = ${inputs[name] ?? 0}`).join(', ')
                      : 'no input reaches this path'}
                  </span>
                </div>
                <div className="path-nodes">
                  {p.nodes.map((n, i) => (
                    <span key={i}>{i > 0 && <span className="arrow">→</span>}{n}</span>
                  ))}
                </div>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export default memo(PathsPanel);
