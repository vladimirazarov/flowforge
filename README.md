<p align="center">
  <img src="docs/images/logo.svg" width="96" alt="FlowForge logo: a glowing if-else control flow graph">
</p>

<h1 align="center">FlowForge</h1>

<p align="center">
  <b>Forge random control flow graphs into compilable C programs with test inputs<br>for node, edge, edge-pair and prime path coverage.</b>
</p>

<p align="center">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-ff5a1f?style=flat-square&labelColor=1a1613">
  <img alt="Z3 SMT solver" src="https://img.shields.io/badge/solver-Z3-ff7a3d?style=flat-square&labelColor=1a1613">
  <img alt="Coverage criteria" src="https://img.shields.io/badge/coverage-NC%20%7C%20EC%20%7C%20EPC%20%7C%20PPC-ffb04a?style=flat-square&labelColor=1a1613">
  <img alt="Interfaces" src="https://img.shields.io/badge/interfaces-CLI%20%7C%20TUI%20%7C%20web-ffb04a?style=flat-square&labelColor=1a1613">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-8a817b?style=flat-square&labelColor=1a1613"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#example">Example</a> ·
  <a href="#web-ui">Web UI</a> ·
  <a href="#testing">Testing</a> ·
  <a href="#known-limitations">Limitations</a>
</p>

<p align="center">
  <img src="docs/images/demo.gif" width="100%" alt="FlowForge web UI: forging a program, inspecting nodes and tracing test paths through the control flow graph">
</p>

FlowForge builds synthetic software artifacts for software testing research and teaching: a structured **control flow graph (CFG)**, the matching **C source code**, **test paths** for a chosen coverage criterion and **concrete test inputs** that drive the program along each path. Inputs come from **symbolic execution with the [Z3](https://github.com/Z3Prover/z3) SMT solver**, and the test suite compiles and runs every generated program to check that the code, the graph and the inputs agree.

## Quick start

With Python 3 installed (macOS and Linux; on Windows replace `python3` with `py`):

```bash
git clone https://github.com/vladimirazarov/flowforge.git
cd flowforge
python3 run.py
```

The web UI opens in your browser. The first start sets everything up inside the repository folder (`.flowforge/`), which takes about a minute, or a few if a newer Python has to be downloaded; later starts take about a second. Node.js, a compiler and Graphviz are not needed. Options: `--port 8080`, `--no-browser`.

Prefer Docker? Run this instead and open http://127.0.0.1:5050 (set `FLOWFORGE_PORT` to use another port):

```bash
docker compose up
```

**Use it to**

- generate exercises on control flow graphs, cyclomatic complexity and coverage criteria with known answers;
- produce benchmark programs with ground-truth test paths and inputs for test generation, symbolic execution or program analysis tools;
- explore how nesting, loops and branches affect the number of paths and how hard they are to reach.

**Highlights**

- **Graph, code and inputs agree.** C code is generated from the CFG node for node, and every input is checked by compiling and running the program.
- **Honest about reachability.** Paths that no input can follow are reported as unreachable instead of getting inputs that go somewhere else.
- **Reproducible.** The same seed always produces the same program.
- **Tunable difficulty.** Complexity levels 1-4 control graph size, nesting depth and the number of parameters; the SHTV metric sets how much code goes into the nodes.
- **Three interfaces.** A CLI for batch runs, a terminal UI for stepping through the stages, and a web UI for exploring the result.

FlowForge started as my bachelor's thesis project.

## How it works

```mermaid
flowchart LR
    A[Structure<br/>random structured CFG<br/>from if / if-else / while / for fragments] --> B[Test paths<br/>NC, EC, EPC or PPC<br/>coverage criterion]
    B --> C[Conditions<br/>branch and loop conditions<br/>solved with Z3, loops made terminating]
    C --> D[Operations<br/>statements added until the<br/>complexity target SHTV is met]
    D --> E[Output<br/>C code, test inputs,<br/>diagrams, PDF report]
```

1. **Structure.** Fragments (`if`, `if-else`, `while`, `for`) are nested or chained until the graph reaches the target cyclomatic complexity. The result is always a structured (reducible) CFG.
2. **Test paths.** Paths that satisfy the selected coverage criterion: node (NC), edge (EC), edge-pair (EPC) or prime path coverage (PPC).
3. **Conditions.** Every branch and loop gets a condition over the function parameters. Conditions are adjusted until the test paths are satisfiable, and each loop gets an operation that guarantees termination (nested loops that move the same variable in opposite directions are handled).
4. **Operations.** Assignments and arithmetic are added to the nodes until the program reaches its complexity target, measured by SHTV, a weighted complexity metric over node content, nesting, paths and variables.
5. **Code and inputs.** C code is generated directly from the CFG, so it matches the graph node for node. Test inputs are found by symbolically executing each path (32-bit C integer semantics in Z3). When a path cannot be followed exactly, loops may run extra iterations; paths that no input can reach are reported as such instead of getting wrong inputs.

![Node selected in the web UI with its conditions and the matching lines of generated C code](docs/images/web-node-code.png)

## Example

`python -m src.cli pipeline --seed 6 --test-input-complexity 1 --coverage-criterion EC` produces this function (node id comments removed):

```c
int foo(int A) {
    int result = 0;
    int state_0 = 0;
    int state_1 = 0;
    int state_2 = 0;
    while (A < -19) {
        A = A + 2;
        state_2 = 37;
        state_1 = A - (-76);
        state_2 = -23;
        result = A + A;
    }
    for (int a = 0; A >= 69; a++) {
        A = A - 1;
        state_1 = -77;
        state_0 = A * A;
        state_0 = 78;
    }
    state_2 = -50;
    result = A + A;
    state_0 = 54;
    state_1 = (A - A) * A;
    return result;
}
```

Edge coverage needs three test paths, and each gets an input:

| Test path | What it covers | Input |
|---|---|---|
| skip both loops | `while` and `for` conditions false | `A = 0` |
| one `while` iteration | `-20 + 2 = -18` leaves the first loop after exactly one pass | `A = -20` |
| one `for` iteration | `69 - 1 = 68` leaves the second loop after exactly one pass | `A = 69` |

The loop inputs are only right because the solver executes `A = A + 2` and `A = A - 1` symbolically; solving the conditions alone would pick values that loop many times.

## Getting started

To try the web UI, use the [quick start](#quick-start). For the command line, the terminal UI or development, install FlowForge into a virtual environment.

Requirements:

- Python 3.12 or newer, with `pip` and `venv`;
- [Graphviz](https://graphviz.org/download/) (the `dot` executable) for diagrams. Without it the pipeline still runs, but diagrams are skipped;
- `gcc` (or `cc`) to compile and run generated programs in tests and output validation;
- [Node.js](https://nodejs.org/) 18+ only for changing the web UI.

```bash
git clone https://github.com/vladimirazarov/flowforge.git
cd flowforge
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
```

### Command line

Run the whole pipeline with the settings from `config.yaml`:

```bash
python -m src.cli pipeline
```

Useful options:

| Option | Meaning |
|---|---|
| `--seed 42` | Random seed; the same seed always produces the same program |
| `--test-input-complexity 3` | Complexity level 1-4 (graph size, nesting, number of parameters) |
| `--coverage-criterion EC` | `NC`, `EC`, `EPC` or `PPC` |
| `--output-dir ./my_results` | Where to save the results (default: `output/run<N>`) |
| `--upto generate` | Stop after a stage: `generate`, `paths`, `conditions`, `operations` |
| `--log` | Detailed logging |

```bash
python -m src.cli pipeline --seed 123 --test-input-complexity 2 --coverage-criterion PPC
```

### Web UI

![Test path traced through a generated control flow graph in the web UI](docs/images/web-path-trace.png)

The web UI (`web/`) talks to a small HTTP API (`src/api/`, standard library only).

```bash
python run.py          # or, in an installed environment: python -m src.api
```

Pick a seed, a complexity level and a coverage criterion and press **Forge program**, or press **Start over** to run the pipeline one stage at a time. Hover or click a node to see its conditions and the lines of C code it produced; click a test path to trace it through the graph. Links such as `/#path=3&tab=paths` or `/#node=8&tab=code` open a specific view.

For frontend development, run `python -m src.api` and `npm run dev` (in `web/`) at the same time and open http://localhost:5173. The built UI in `web/dist` is committed so that running FlowForge does not need Node.js; after changing the UI, run `npm ci && npm run build` in `web/` and commit the result.

![Fragment tree of the generated program next to the selected loop in the CFG](docs/images/web-fragments.png)

### Terminal UI

```bash
python -m src.tui
```

Keys: `r` reset, `g` generate structure, `f` find test paths, `c` build conditions, `o` build operations, `d` graph summary, `s` show C code, `p` list test paths, `x` show settings, `a` save outputs, `q` quit. Saving after each stage (`output/run1`, `output/run2`, ...) shows how the graph, the code and the paths grow.

## Configuration

`config.yaml` in the project root controls the generator. Most values have defaults derived from `test_input_complexity`:

- `seed` and `test_input_complexity`;
- `test_paths_finder.coverage_criterion`;
- graph structure: target cyclomatic complexity, nesting probability, maximum nesting depth;
- SHTV weights and decay factors;
- value ranges, parameter names and allowed operators for conditions and operations;
- developer options such as node id comments in the generated code.

## Outputs

Each run writes a directory (`output/run<N>` or `--output-dir`) with:

| File | Content |
|---|---|
| `generated.c` | The C function whose control flow matches the CFG |
| `test_paths.json` / `test_paths.txt` | Test paths, their node sequences, formulas and inputs |
| `cfg.pdf`, `cfg.svg`, `fragment_forest.png` | Diagrams (need Graphviz) |
| `summary.pdf` | Code, CFG diagram and test paths in one report |
| `config.yaml` | The settings used for the run |

`python -m src.utils.generate_tests <run dir>` turns a run into a pytest suite and a C harness that call the generated function with every test input.

## Testing

```bash
python -m pytest -n auto
```

The end-to-end tests generate programs for 10 seeds × 4 complexity levels × 4 coverage criteria, compile the generated C code with an instrumented trace and run every test input. They check that:

- every CFG node appears exactly once in the generated code;
- the code compiles and no test input runs forever;
- every input executes all nodes of its test path.

`python -m tests.report 1 16` prints aggregate numbers over more seeds (configurations run in parallel). For 240 configurations (seeds 1-15):

| | Result |
|---|---|
| Programs with missing CFG nodes | 0 |
| Programs whose inputs do not terminate | 0 |
| Inputs that miss nodes of their path | 0 |
| Test paths with inputs | 1376 of 1921 (1367 follow the path exactly, 9 need extra loop iterations) |
| Test paths that no input can reach | 545 |

## Known limitations

- **Unreachable test paths.** Paths are chosen from the graph structure before operations exist, so some of them (mostly with loops, on large graphs and with PPC) cannot be executed by any input once the operations are in place. They are reported without inputs.
- **Extra loop iterations.** If a path cannot be followed exactly, its inputs may let a loop run more iterations, which can visit other branches inside that loop. The path is still fully covered.
- **Nested loops on the same variable.** When an inner loop moves the outer loop's variable the other way, the outer loop ends by assigning its exit value (for example `B = -3;` for `while (B > -3)`), so it runs one full iteration.
- **Loop headers carry no operations.** Code in a loop header would have to run on every condition check, which a plain `while`/`for` header cannot express.
- **Bounded search.** Inputs are searched within ±100 first and then over the full `int` range, with up to 10 extra loop iterations and a 5 s solver timeout per attempt.

## Project layout

```
run.py             one-command setup and start of the web UI
Dockerfile, compose.yaml
src/
  builders/        structure (flow_builder), conditions (edge_cond_builder), operations (oper_builder)
  core/            CFG, fragments, nodes, expressions and operations, test paths
    cfg/codegen.py             structured C code generation from the CFG
    paths/symbolic_executor.py Z3 symbolic execution of test paths
  api/             HTTP API for the web UI
  cli.py, tui.py   command-line and terminal interfaces
  utils/           pipeline stages, output files, test harness generation
web/               React + React Flow web UI
tests/             end-to-end tests and the aggregate report
```

`src/scripts/organize_summaries.py` runs the pipeline for a set of settings and collects the outputs; check the script for the paths it uses.

## License

MIT
