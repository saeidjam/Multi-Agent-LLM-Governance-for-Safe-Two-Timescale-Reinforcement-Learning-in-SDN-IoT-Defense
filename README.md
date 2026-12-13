# Multi-Agent LLM Governance for Safe Two-Timescale Reinforcement Learning in SDN-IoT Defense

Reference implementation of the two-timescale, governance-driven SDN-IoT defense framework:

- **Fast timescale.** Independent per-switch **PPO** agents choose one mitigation action per telemetry interval: `ALLOW`, `ALERT`, `MIRROR`, `RATE_LIMIT`, `DROP_FLOW`, or `QUARANTINE`. A deterministic **safety filter** maps each proposal to an admissible action under the governance constitution **Π**. The filter applies context-dependent action masks, a nearest-substitute fallback, and global FlowMod/meter actuation caps.
- **Slow timescale.** Every `K_gov` steps, a **multi-agent LLM governance layer** reviews summarized trace evidence and proposes a structured delta **ΔΠ** to Π. The roles are Critic, Compiler, Red-Team, Judge, and Memory. A candidate is deployed only if it passes schema validation, conflict-free merging, **hard-safety** checks, **non-regression** under matched red-team stress campaigns, and Judge approval. Any failure, including an LLM outage, *fails closed* and keeps Π unchanged. The LLM never touches PPO weights.

The repository contains **code only**. No dataset is shipped or required: benign and adversarial traffic is generated inside the closed loop. The `data/` folder is intentionally empty.

---

## Architecture

```mermaid
flowchart LR
  subgraph Fast["Fast timescale (every step)"]
    T[Switch telemetry o_i] --> P[PPO agent π_θi]
    P -->|a_i| F[Safety filter M_Π, fallback, caps]
    F -->|a_i*| S[SDN data plane + controller]
    S --> T
  end
  subgraph Slow["Slow timescale (every K_gov steps)"]
    E[SummarizeTrace → E_k] --> C[Critic]
    C --> K[Compiler → ΔΠ]
    K --> V[Normalize · Dedup · Schema · Merge ⊕]
    V --> R[Red-Team campaigns C_rt]
    R --> M[EvaluatePolicy Π_k vs Π_cand]
    M --> G{HardSafety ∧ NonRegression ∧ Judge}
    G -->|accept| PI[(Constitution Π)]
    G -->|reject / invalid / unavailable| PI
  end
  S -. trace window .-> E
  PI -. masks τ w χ .-> F
```

## Paper-to-code map

| Paper element | Location |
|---|---|
| Latent state, controller backlog `d_{t+1}=max(0,d_t+Σρ−μ)`, controller memory `ξ` and operator `H` (Eqs. 1–5) | `src/ttgov/env/controller.py` |
| Queue dynamics with delay accumulation `δ=κ(a)·log(1+d)` and κ table (Eqs. 22–24, Table I) | `src/ttgov/env/sdn_env.py`, `src/ttgov/types.py` |
| Local telemetry `o_i=(r,q,c,f,e,u,ρ,φ,h)` and normalized traffic entropy (Eqs. 11–13) | `src/ttgov/env/sdn_env.py`, `src/ttgov/env/traffic.py` |
| Five SDN stress patterns, benign synchronized bursts, mimicry | `src/ttgov/env/traffic.py` |
| Performance vector `g=(g_sec,g_lat,g_ctrl,g_cost)`, `R=wᵀg`, CVaR-inspired tail shaping (Eqs. 26–29) | `src/ttgov/env/sdn_env.py`, `src/ttgov/metrics.py` |
| Independent PPO, GAE, clipped surrogate (Eqs. 31–33) | `src/ttgov/rl/ppo.py`, `src/ttgov/rl/networks.py` |
| Constitution `Π=(M_Π,τ,w,χ)`, `ΔΠ`, merge `⊕` with precedence and clipping (Eqs. 8, 39–40) | `src/ttgov/governance/constitution.py` |
| Admissible mask `M_Π(o)` and nearest feasible substitute `argmin D(a,a_i)` (Eqs. 34–36) | `src/ttgov/governance/safety_filter.py` |
| `SummarizeTrace` evidence bundle `E_k` | `src/ttgov/governance/evidence.py` |
| Critic / Compiler / Red-Team / Judge typed mappings (Eqs. 14–19) | `src/ttgov/governance/roles.py`, `src/ttgov/governance/prompts.py` |
| `HardSafety`, `NonRegression`, metric vector `M=(F1,RTT_p95,D_ctrl,FlowMods,DropRate)` (Eqs. 20, 41–45) | `src/ttgov/governance/constitution.py`, `src/ttgov/governance/validation.py` |
| Algorithm 1 (two-timescale control loop) | `src/ttgov/trainer.py` |
| Algorithm 2 (`ReflectAndValidate`) and `LogArtifacts` / Memory | `src/ttgov/governance/reflect.py`, `src/ttgov/governance/audit.py` |
| Baselines: static threshold, PPO-only, constrained PPO with fixed Π | `src/ttgov/policies.py`, `src/ttgov/trainer.py` |
| Tables III–XI and Figures 3–16 | `src/ttgov/analysis/report.py`, `src/ttgov/analysis/plots.py` |
| Mininet/Containernet topology, Ryu controller app, live environment | `sdn/`, `src/ttgov/env/live_env.py` |

## Repository layout

```
.
├── configs/            YAML configs (Table II defaults, smoke test, PPO clip presets, LLM endpoints, live mode)
├── data/               intentionally empty (no dataset is used or shipped)
├── runs/               experiment outputs (git-ignored)
├── docker/             Dockerfiles for Ryu, Mininet/Open vSwitch and the agents
├── sdn/                Ryu controller app, Mininet topology + traffic driver, install/run scripts
├── docker-compose.yml  one-command live stack
├── Makefile            shortcuts for simulation, native SDN stack and Docker
├── src/ttgov/
│   ├── env/            closed-loop SDN-IoT environment (simulated and live backends)
│   ├── rl/             independent PPO actor–critic agents
│   ├── governance/     constitution, safety filter, LLM roles, validation, audit log
│   ├── analysis/       tables and figures
│   ├── policies.py     PPO and static-threshold policies, episode runner
│   ├── trainer.py      Algorithm 1 and the four evaluated configurations
│   └── cli.py          command-line entry point
└── tests/              unit and integration tests (scripted LLM, no network needed)
```

## Installation

```bash
git clone <your-repo-url> ttgov-sdn-iot
cd ttgov-sdn-iot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python ≥ 3.10. PyTorch CPU is sufficient.

## LLM API configuration

The governance roles call an **OpenAI-compatible Chat Completions API** (the reference setup uses `gpt-4o-mini` with fixed decoding parameters). The key is never hard-coded. Put it in an environment variable:

```bash
cp .env.example .env
# edit .env and replace YOUR_API_KEY_HERE with your key
```

`.env` is git-ignored and loaded automatically by the CLI. You can also export the variable directly:

```bash
export TTGOV_LLM_API_KEY=YOUR_API_KEY_HERE
```

The endpoint is set in `configs/default.yaml` under `governance.llm`:

| Field | Meaning |
|---|---|
| `provider` | `openai` (any OpenAI-compatible server), `replay` (re-run from logged responses), or `none` (governance disabled; fail-closed) |
| `model` | model identifier, default `gpt-4o-mini` |
| `base_url` | API base URL, e.g. `https://api.openai.com/v1` or a self-hosted vLLM/Ollama endpoint (see `configs/llm_local.yaml`) |
| `api_key_env` | name of the environment variable that holds the key, default `TTGOV_LLM_API_KEY` |
| `temperature`, `top_p`, `seed`, `max_tokens` | fixed decoding parameters |

If the key is missing or the endpoint fails, every governance round is logged as `unavailable` and Π stays unchanged. Training still runs.

Check the setup:

```bash
ttgov check -c configs/default.yaml
```

## Quick start

Smoke test (a few minutes on CPU):

```bash
ttgov experiment -c configs/default.yaml -c configs/smoke.yaml
ttgov report runs/smoke
ttgov figures runs/smoke
```

## Reproducing the experiments

Full protocol (Table II): 4 switches × 10 IoT devices, `K_gov=512`, `T=1024`, `B_roll=64`, `μ=7` jobs/step, `ε_F1=0.01`, `ε_rtt=1.0 ms`, `ε_ctrl=0.02`, 5 seeds, and four configurations evaluated on matched scenarios.

```bash
ttgov experiment -c configs/default.yaml --workers 4
ttgov report  runs/sdn_iot_two_timescale
ttgov figures runs/sdn_iot_two_timescale
```

Single configuration or seed:

```bash
ttgov train -c configs/default.yaml --mode proposed --seed 0
ttgov experiment -c configs/default.yaml --modes constrained proposed --seeds 0 1 2
```

PPO clipping study (Fast ε=0.30, Best ε=0.20, Stable ε=0.10, Figures 3–5):

```bash
ttgov clip-sweep -c configs/default.yaml --mode constrained
```

Override any parameter from the command line:

```bash
ttgov train -c configs/default.yaml --mode proposed -s governance.k_gov=1024 -s ppo.lr=0.0002 -s governance.llm.model=gpt-4o
```

### Modes

| Mode | Safety filter | Π evolves | Policy |
|---|---|---|---|
| `static` | no | no | rule-based thresholds |
| `ppo_only` | no | no | independent PPO |
| `constrained` | yes | no (fixed Π) | independent PPO |
| `proposed` | yes | yes (LLM governance) | independent PPO |

## Outputs

For each `runs/<name>/<mode>/seed_<k>/`:

| File | Content |
|---|---|
| `train_episodes.csv` | per-episode length, Macro-F1, worst-agent F1, RTT percentiles, disruption, FlowMods, backlog, CVaR loss, active Π digest |
| `eval_episodes.csv`, `eval_summary.json` | matched-scenario evaluation |
| `checkpoints/agents.pt`, `constitution_final.json` | final PPO agents and constitution |
| `governance/governance_rounds.jsonl` | one record per reflection round: evidence `E_k`, Critic insight, raw and normalized `ΔΠ`, merge report, campaigns, `M_k`, `M_cand`, `ΔM`, safety violations, non-regression reasons, Judge verdict, status |
| `governance/llm_calls.jsonl` | every prompt and response with SHA-256 hashes, latency, parse outcome, and token usage |
| `governance/constitutions/<digest>.json` | content-addressed snapshots of every current and candidate Π |

`ttgov report` writes `report.json` and `report.md`. These contain the system-level table, paired seed-level contrasts with 95% CIs, per-switch statistics, robustness gap, detection–cost bins with the FlowMods–RTT correlation, RTT distribution statistics, and governance gating statistics (accepted vs rejected ΔF1/ΔRTT with Welch tests). `ttgov figures` writes PNG and PDF figures.

### Deterministic replay of governance

Every LLM response is logged, so a governance history can be replayed without API calls:

```bash
ttgov train -c configs/default.yaml -c configs/llm_replay.yaml --mode proposed --seed 0
```

## Governance constitution Π

The default Π is in `src/ttgov/governance/constitution.py`. Any part can be overridden through the `constitution:` key of a config.

- **Masks `M_Π`.** Rules of the form *(action family, ≤3 conditions over context keys)*. Conditions can reference thresholds, e.g. `{"key":"backlog","cmp":">=","value":"tau.backlog_hard"}`. The rules `base.overload_heavy` and `base.flowtable_install` are *locked*: they can be tightened but never removed. `ALLOW` and `ALERT` are always admissible.
- **Thresholds `τ`.** `backlog_soft`, `backlog_hard`, `ctrl_util_max`, `flow_pressure_max`, `packetin_max`, `actuation_max`, `tail_backlog`. Each has a range and a maximum step per round.
- **Reward weights `w`.** `sec`, `lat`, `ctrl`, `cost`. Bounded, with context-dependent patches.
- **Auxiliary patches `χ`.** FlowMod and meter budgets per step, tail penalty, heavy-action cooldown, per-action costs, and fallback biases.

Allowed `ΔΠ` operations: `mask_add`, `mask_remove`, `mask_update`, `threshold_set`, `threshold_scale`, `weight_set`, `weight_scale`, `patch_set`, `action_cost_set`, `fallback_bias_set`, `context_weight_add`, `context_weight_remove`. Merge precedence is: hard constraints → masks → thresholds → reward patches.

`HardSafety` probes a grid of controller and flow-table contexts. It checks bounds, threshold order, locked rules, the controller-capacity envelope of the actuation caps, non-empty masks, heavy actions blocked at saturation, rule installs blocked at a full flow table, and that containment stays available under nominal load.

## Live SDN emulation (Mininet + Ryu)

Ryu and Mininet are part of the project. The same PPO agents, safety filter, and governance constitution drive a real OpenFlow 1.3 network:

```
 PPO agents + safety filter (ttgov)  ──REST──▶  Ryu 4.34 controller (sdn/ryu_ttgov.py)  ──OpenFlow 1.3──▶  Mininet / Open vSwitch
          ▲                                          │  telemetry, labels, RTT                                     │
          └──────────────────────────────────────────┴──────────────── traffic driver (sdn/mininet_topo.py) ◀──────┘
```

| Component | File | Role |
|---|---|---|
| Ryu controller app | `sdn/ryu_ttgov.py` | per-flow (IPv4 5-tuple) reactive forwarding; PacketIn/FlowMod/meter accounting; barrier-measured rule-activation delay; port and flow statistics; heavy-hitter-scoped `MIRROR`/`RATE_LIMIT`/`DROP_FLOW`/`QUARANTINE` rules; REST API |
| Mininet topology and traffic driver | `sdn/mininet_topo.py` | 4 edge switches × 10 IoT hosts (2 attacker hosts per switch), a core switch with an application server and an update server; benign periodic, background, and firmware-burst traffic plus the five attack patterns, replayed with `hping3` from the same scenario generator as the simulator; per-switch ground-truth labels and measured RTT sent to the controller |
| Live environment | `src/ttgov/env/live_env.py` | same observation, mask, safety-filter, reward, and trace interface as the simulator |

REST API of the controller: `GET /ttgov/telemetry`, `POST /ttgov/actions`, `POST /ttgov/labels`, `GET|POST /ttgov/scenario`, `POST /ttgov/reset`.

### Option A: Docker (any OS with Docker)

```bash
docker compose up -d --build ryu mininet
docker compose --profile live up --build agent
docker compose --profile live --profile sim down
```

The Mininet container is `privileged`. It uses the kernel Open vSwitch datapath when the host has the `openvswitch` module, and the userspace datapath otherwise (Docker Desktop on macOS/Windows). Topology size is set with `TTGOV_SWITCHES`, `TTGOV_HOSTS`, `TTGOV_ATTACKERS`, `TTGOV_HORIZON`, and the datapath with `TTGOV_DATAPATH=kernel|user|auto`. Simulator training can also run in a container: `docker compose --profile sim up --build train`.

### Option B: native Ubuntu (tested on 24.04)

```bash
sudo bash sdn/install_ubuntu.sh
sudo bash sdn/run_stack.sh
/opt/ttgov/agent/bin/ttgov experiment -c configs/default.yaml -c configs/live.yaml --modes proposed
sudo bash sdn/stop_stack.sh
```

`install_ubuntu.sh` installs Mininet, Open vSwitch, and `hping3` from apt. Ryu 4.34 needs Python ≤ 3.9 and pinned dependencies, so the script builds it in its own environment (`/opt/ttgov/ryu`: Python 3.9 via `uv`, `setuptools<58`, `pbr<6`, `eventlet==0.30.2`, `dnspython<2.3`). The agents go in a separate environment (`/opt/ttgov/agent`). `run_stack.sh` starts Open vSwitch, then Ryu, waits for the REST API, and starts Mininet. It falls back to the userspace datapath if the kernel module is missing. Logs go to `/var/log/ttgov/`. `sudo bash sdn/run_stack.sh --cli` opens the Mininet CLI instead.

The same steps are available as `make sdn-install`, `make sdn-up`, `make live`, `make sdn-down`, `make docker-up`, `make docker-live`, and `make docker-down`.

### Workflow

1. Train in the simulator (fast).
2. Point `experiment.init_checkpoint` and `experiment.init_constitution` in `configs/live.yaml` to the trained run.
3. Evaluate on the live network.

In live mode, candidate constitutions are still stress-tested on the simulated twin before activation. The RTT baseline is calibrated online from the measured minimum per switch.

Run `mn -c` only before starting Ryu: it also kills running controllers and deletes `/tmp/*.log`. The scripts handle this order for you.

## Tests

```bash
pytest -q
```

The tests use a scripted LLM client, so no API key or network is needed. They cover constitution bounds, locked rules, conflicts, schema rejection, hard safety, environment dynamics, the full accept path, Judge-cannot-override, and fail-closed behaviour on invalid output, merge failure, and an unavailable LLM.

## Scope and limitations

- The traffic-only adversary model follows the paper. Controller, switch, telemetry, and LLM-provider compromise are out of scope.
- Governance validation is empirical and campaign-dependent. It does not provide formal safety or convergence guarantees.
- Results depend on the emulation parameters, the seeds, and the LLM backend. Report them with the logged artifacts.

## Citation

```bibtex
@article{jamshidi_ttgov_sdn_iot,
  title   = {Multi-Agent LLM Governance for Safe Two-Timescale Reinforcement Learning in SDN-IoT Defense},
  author  = {Jamshidi, Saeid and Nafi, Kawser Wazed and Khomh, Foutse and Fung, Carol and Hamdaqa, Mohammad},
  note    = {Under review}
}
```
