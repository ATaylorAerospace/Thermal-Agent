![thermalagent](docs/thermals.png)

# 🛸 Deep Space Photonics Thermal Advisor

[![CI](https://github.com/ATaylorAerospace/Thermal-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ATaylorAerospace/Thermal-Agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![AWS Bedrock](https://img.shields.io/badge/AWS-Bedrock%20Agent-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com/bedrock/)
[![HuggingFace Dataset — 40K rows](https://img.shields.io/badge/HuggingFace-40K%20rows-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Taylor658/deep-space-optical-chip-thermal-dataset)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-Web%20App-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-blue)](https://xgboost.readthedocs.io/)
[![Open Weights — QLoRA + GGUF](https://img.shields.io/badge/Open%20Weights-QLoRA%20%2B%20GGUF-6f42c1)](https://github.com/ggerganov/llama.cpp)
[![AgentCore + Amazon Ergo](https://img.shields.io/badge/AgentCore-Amazon%20Ergo-232F3E?logo=amazonaws&logoColor=white)](#%EF%B8%8F-cloud-advisor-amazon-bedrock-agentcore--amazon-ergo)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Contact A Taylor](https://img.shields.io/badge/Contact-A%20Taylor-brightgreen?logo=mail.ru&logoColor=white)](https://ataylor.getform.com/5w8wz)

> **A tool-using agent + physics simulator for recommending thermal mitigation strategies in deep space photonic instruments — runs on managed AWS Bedrock or a self-hosted, fine-tuned open-weight model**

*Physics simulation · Agentic tool use · Scenario retrieval · XGBoost classification · QLoRA + GGUF open-weight fine-tuning · React + Vite web app*

---

## 💡 The Problem

Photonic Integrated Circuits (PICs) are the backbone of next generation space probe instruments that operate in deep space — laser altimeters, hyperspectral and infrared spectrometers, and interferometers. But space is brutal:

- **🌡️ Spectral drift** — temperature swings shift refractive indices, pushing resonant wavelengths off-target and corrupting measurements
- **📐 Waveguide misalignment** — differential thermal expansion between chip layers destroys optical coupling, killing signal throughput
- **💥 Mechanical cracking** — repeated thermal cycling fatigues bonding interfaces and dielectric layers until catastrophic failure
- **☢️ Radiation heating** — deep-space radiation causes localized heating spots and instability

A spectrometer on a Jovian probe faces **180 K temperature swings**. An optical link in the outer solar system endures **240 K**. The wrong mitigation strategy means mission failure.

---

## ✨ The Solution

This project pairs **deterministic physics** with an **agent that reasons over a knowledge data store** — no fine-tuning required. A Bedrock foundation model decides which tools to call for any instrument-material-environment combination, then synthesizes a grounded recommendation:

| Layer | What It Does | Status |
|-------|-------------|--------|
| 🔬 **Physics Simulator** | Computes Δn and strain from first principles | ✅ Live |
| 🤖 **Tool-Using Agent** | Reasons over the scenario and calls tools via a pluggable backend | ✅ Live |
| ☁️ **Bedrock Backend** | Managed foundation model via the Converse API | ✅ Live |
| 🧠 **Open-Weight Backend** | Self-hosted Llama 3.3 / Qwen2.5 fine-tuned with QLoRA, served as GGUF | ✅ Live |
| 📚 **Scenario Data Store** | Retrieves similar prior cases from the 40K-scenario knowledge base, closest operating conditions first | ✅ Live |
| 📊 **XGBoost Classifier** | Passive / Active / Hybrid prediction from the scenario's categories and operating conditions | ✅ Live |
| ☁️ **Cloud Advisor** | Multi-turn chat with per-user memory on Amazon Bedrock AgentCore with Amazon Ergo | ⏸️ Off until deployed |
| 🖥️ **React + Vite Web App** | Interactive two-mode app (physics + agentic advisor) served by a FastAPI API | ✅ Live |
| 🧪 **CI Pipeline** | Automated pytest across Python 3.10–3.13 plus web app tests and build on every push and PR | ✅ Live |

### Knowledge vs. behavior — two different jobs

- **Knowledge stays out of the weights.** The data store holds the facts; updating it means re-indexing, not re-training. Every recommendation cites real simulator output, classifier probabilities, and retrieved scenarios.
- **Behavior can be baked into the weights — for open-weight models.** You don't fine-tune to teach facts; you fine-tune so an open-weight model reliably emits this stack's tool calls without babysitting it with a giant system prompt. See [Open-Weight Fine-Tuning](#-open-weight-fine-tuning-qlora--gguf).
- **Composable** — the simulator, classifier, and data store are independent tools the model orchestrates on demand, regardless of backend.

---

## 🏗️ Architecture

### Runtime — agentic tool-use loop

```
                 ┌──────────────────────────────────────┐
                 │         React + Vite Web App         │
                 │(Physics Simulator · Agentic Advisor) │
                 └──────────────────────────────────────┘
                                   │  /api
                                   ▼
                 ┌──────────────────────────────────────┐
                 │        FastAPI  (src/api.py)         │
                 └──────────────────────────────────────┘
                                   │
                                   ▼
                 ┌──────────────────────────────────────┐
                 │              ThermalAgent             │
                 │       reason → act tool-use loop      │
                 └──────────────────────────────────────┘
                                   │
                   ┌───────────────┴───────────────┐
                   ▼                               ▼
        ┌────────────────────┐         ┌────────────────────────┐
        │   Bedrock backend  │         │      Local backend     │
        │   (managed FM via  │         │  (fine-tuned GGUF via  │
        │    Converse API)   │         │ OpenAI-compatible EP)  │
        └────────────────────┘         └────────────────────────┘
                   └───────────────┬───────────────┘
                                   ▼
                 ┌──────────────────────────────────────┐
                 │             ToolDispatcher            │
                 └──────────────────────────────────────┘
                     │              │               │
                     ▼              ▼               ▼
            ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐
            │  simulate_   │ │  classify_   │ │ search_thermal_  │
            │  thermal_    │ │  strategy    │ │ knowledge        │
            │  drift       │ │  (XGBoost)   │ │ (data store)     │
            └──────────────┘ └──────────────┘ └──────────────────┘
                     │              │               │
                     ▼              ▼               ▼
            ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐
            │ ThermalDrift │ │  Strategy    │ │ ThermalDataStore │
            │  Simulator   │ │  Classifier  │ │ TF-IDF · 40K rows│
            └──────────────┘ └──────────────┘ └──────────────────┘
```

The **React + Vite web app** talks to a small **FastAPI** layer (`src/api.py`): the simulator endpoint calls the physics engine directly, and the advisor endpoint runs the agent. The agent runs a **tool-use loop**: the model requests a tool, the `ToolDispatcher` executes it against the simulator, classifier, or data store, the result is fed back, and the loop repeats until the model returns a final recommendation. The **model backend is pluggable** — the same loop runs against managed Bedrock or a self-hosted fine-tuned open-weight model (the `LocalToolBackend` translates Bedrock Converse ↔ OpenAI tool-calling). The data store is likewise backend-agnostic — the local TF-IDF index can be swapped for **Amazon Bedrock Knowledge Bases** in production without changing the agent or tools.

### Offline — open-weight fine-tuning pipeline (feeds the Local backend)

```
   HuggingFace          training_data.py         finetune.py        quantize.py
   40K dataset    ──▶    SFT trace builder   ──▶  QLoRA 4-bit   ──▶  merge + GGUF   ──▶  GGUF
                        (real Strategy            (LoRA adapter)     (Q4_K_M)            served by
                         Classifier +                                                    Local backend
                         ThermalDataStore →
                         grounded tool traces)
```

The SFT builder runs the **real** `StrategyClassifier` and `ThermalDataStore` to ground each training trace in genuine tool outputs (with synthesized fallbacks for unseen inputs), so the fine-tuned open-weight model learns this stack's exact tool-calling dialect — not synthetic proxies.

---

## 📦 Dataset

**40,000 synthetic thermal scenarios** — [Taylor658/deep-space-optical-chip-thermal-dataset](https://huggingface.co/datasets/Taylor658/deep-space-optical-chip-thermal-dataset)

The dataset is the agent's **knowledge store**: scenarios are indexed for retrieval and used to train the XGBoost classifier.

This project uses **version 2** of the dataset:

- **40,000 distinct rows and 26 columns**: the 12 columns of version 1, then 14 scenario columns (set point, temperature excursion, radiation dose, required wavelength stability, the computed chip response, and a flight reference).
- **Grounded in published reference data**: material coefficients, NASA environment data, and the thermal designs of real flight instruments. The dataset card lists the sources.
- **A rule-derived label**: `strategy_type` follows from each scenario by a stated engineering rule, with 4% label noise.

The rows are still synthetic. The reference values are published measurements; the scenarios are sampled and the label comes from a rule, not from flight decisions.

### Pinned revision

Every build reads the same commit of the dataset, set as `DATASET_REVISION` in [`src/dataset.py`](src/dataset.py) (`dbd0c44`, version 2). To build from another commit, set `HF_DATASET_REVISION` or pass `--revision`. Version 1 is at revision `58c9ade174a0bcfdad860428973e4ee5f15f2fd5` if an old result needs to be reproduced.

### Chip Materials

The simulator uses each material's room-temperature value near 1550 nm. The dataset goes further and takes each coefficient at the chip's operating temperature in that row.

| Material | dn/dT (K⁻¹) | α — Thermal Expansion (K⁻¹) | Source |
|----------|:------------:|:----------------------------:|--------|
| **Silicon** | 1.87 × 10⁻⁴ | 2.556 × 10⁻⁶ | NASA GSFC CHARMS, Frey et al. 2006; Middelmann et al. 2015 |
| **Silicon Nitride** | 2.45 × 10⁻⁵ | 3.27 × 10⁻⁶ | Arbabi and Goddard 2013; Appl. Opt. 51, 7229 (2012) |
| **Polymer** (SU-8) | −1.21 × 10⁻⁴ | 5.2 × 10⁻⁵ | Polymers 16, 2297 (2024) |
| **Indium Phosphide** | 2.02 × 10⁻⁴ | 4.6 × 10⁻⁶ | Della Corte et al. 2000 |

The polymer's index falls as it warms, so its dn/dT is negative; risk is rated on the magnitude. Its expansion is about 16 times that of silicon nitride, which puts Polymer at **Critical** risk in every environment under the simulator's strain threshold.

### Environments

| Environment | Expected ΔT (K) | Severity |
|-------------|:----------------:|:--------:|
| Near Earth Deep Space | 120 | ⚠️ Moderate |
| Mars Transit | 150 | ⚠️ Moderate |
| Jovian System | 180 | 🔴 High |
| Outer Solar System (beyond Saturn) | 240 | 🔴 Critical |

### Coverage

- **4 instruments** — Laser Altimeter (LIDAR), Hyperspectral Spectrometer, Infrared Spectrometer, Interferometer
- **4 thermal effects** — spectral drift from index changes, waveguide misalignment from expansion and contraction, cracking from thermal gradients, and radiation-induced heating spots
- **3 strategy types** — Passive, Active, Hybrid

The web app's form offers these same values, so the classifier and the knowledge store always see inputs they were built from.

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/ATaylorAerospace/Thermal-Agent.git
cd Thermal-Agent

# Install
pip install -r requirements.txt

# Configure
cp .env.example .env
# → Edit .env with your AWS credentials (only needed for the Bedrock provider —
#   the local self-hosted provider requires none)

# Build the agent's knowledge artifacts:
#   - scenario data store (vector index)
#   - XGBoost strategy classifier
bash scripts/build_index.sh

# Start the API (terminal 1)
uvicorn src.api:app --port 8500

# Start the web app (terminal 2), then open http://localhost:5173
cd app
npm install
npm run dev
```

The web app needs **Node.js 22+**. In development, Vite serves the UI with hot reload and proxies `/api` to the Python server. For a single-process deployment, build the UI once and let the API serve it:

```bash
cd app && npm run build && cd ..
uvicorn src.api:app --port 8500     # UI + API at http://localhost:8500
```

---

## 🔮 Usage Examples

### 1. Physics Simulation — Compute Thermal Risk

```python
from src.simulator import ThermalDriftSimulator

sim = ThermalDriftSimulator()

# Evaluate Indium Phosphide on a Jovian mission
result = sim.evaluate("Indium Phosphide", "Jovian System")

print(f"Δn = {result['delta_n']:.6f}")       # Δn = 0.036360
print(f"Strain = {result['strain']:.2e}")     # Strain = 8.28e-04
print(f"Risk: {result['risk']}")              # Risk: Critical
print(f"Strategy: {result['recommended_strategy_hint']}")  # Strategy: Hybrid
```

### 2. Scenario Retrieval — Query the Data Store

```python
from src.datastore import ThermalDataStore

store = ThermalDataStore.from_huggingface()  # or .load("results/thermal_datastore.pkl")

query = "Silicon interferometer Mars Transit spectral drift"

# About 156 stored scenarios share each combination of instrument, material,
# environment, and effect, so they all match this text equally well. State the
# operating conditions (any subset) to get the ones closest to your case first.
hits = store.query(
    query,
    top_k=3,
    scenario={
        "set_point_k": 299,
        "excursion_low_k": 137,
        "excursion_high_k": 299,
        "total_dose_krad": 22,
        "wavelength_stability_required": 1.2e-7,
    },
)
for hit in hits:
    print(f"{hit['scenario_match']:.2f}  {hit['strategy_type']:7s} "
          f"set point {hit['set_point_k']} K, dose {hit['total_dose_krad']} krad(Si), "
          f"stability {hit['wavelength_stability_required']:.2e}")
# 0.97  Active  set point 297.3 K, dose 19.6 krad(Si), stability 1.22e-07
# 0.97  Active  set point 299.6 K, dose 22.8 krad(Si), stability 2.37e-07
# 0.95  Active  set point 300.0 K, dose 17.7 krad(Si), stability 2.26e-07
```

Text similarity always comes first: closer conditions never lift a worse text match above a better one. `scenario_match` runs from 0 to 1 and compares each condition by its percentile within the dataset, so a dose spanning three decades and a temperature spanning 250 K count equally. Without a `scenario`, equally similar results keep the dataset's order — for this query that returns three cold-bench Hybrid cases, which say little about a warm chip.

### 3. XGBoost Strategy Prediction

```python
from src.strategy_classifier import StrategyClassifier

clf = StrategyClassifier()
clf.load("results/strategy_classifier.pkl")

proba = clf.predict_proba(
    material="Silicon",
    instrument="Interferometer",
    environment="Mars Transit",
    thermal_effect="temperature-induced refractive index changes causing spectral drift",
)
print(proba)
# {'Active': 0.75, 'Hybrid': 0.23, 'Passive': 0.02}   from the four categories only

# Add what you know about the operating conditions (any subset)
proba = clf.predict_proba(
    material="Silicon",
    instrument="Interferometer",
    environment="Mars Transit",
    thermal_effect="temperature-induced refractive index changes causing spectral drift",
    scenario={
        "set_point_k": 299,                        # chip operating temperature, K
        "excursion_low_k": 137,                    # coldest uncontrolled temperature, K
        "excursion_high_k": 299,                   # warmest uncontrolled temperature, K
        "total_dose_krad": 22,                     # total ionizing dose, krad(Si)
        "wavelength_stability_required": 1.2e-7,   # fractional stability needed
    },
)
print(proba)
# {'Active': 0.97, 'Hybrid': 0.03, 'Passive': 0.00}   a tight stability need on a warm chip
```

### 4. The Agent — Tool-Grounded Recommendation

```python
from src.agent import ThermalAgent

# Loads the data store and classifier from config/agent_config.yaml if present
agent = ThermalAgent.from_config()

result = agent.run(
    "Instrument: Interferometer\n"
    "Material: Indium Phosphide\n"
    "Environment: Outer Solar System (beyond Saturn)\n"
    "Thermal Effect: thermal expansion and contraction leading to waveguide misalignment\n"
    "What thermal mitigation strategy should be used and why?"
)

print(result["answer"])        # the grounded recommendation
print(result["tool_calls"])    # every tool the agent invoked, with inputs + results
```

### 5. Build the Knowledge Artifacts

```bash
# One command — build the data store index and train the classifier
bash scripts/build_index.sh
```

Both artifacts are built from the pinned dataset revision. The index stores each scenario's operating conditions next to its text, so an index built before this change ranks by text only until it is rebuilt. The classifier prints its report on an 80/20 holdout:

| Inputs given | Holdout accuracy |
|---|:---:|
| Always predict the largest class | 46% |
| The four categories only | about 67% |
| The four categories plus all five operating conditions | about 78% |

The operating conditions are the chip set point, the coldest and warmest uncontrolled temperatures, the total ionizing dose, and the wavelength stability the instrument needs. Within one combination of material, instrument, environment, and effect, the right strategy still depends on them, so the categories alone stop at about 67%. Every one of them is optional: training also shows the model each row with these inputs hidden, so a prediction stays meaningful when only some are given, or none.

Accuracy will not reach 100%. The label also depends on how well the passive design performs, which is sampled per row and is not an input, and 4% of labels are reassigned on purpose. The dataset's computed columns (`delta_n`, `thermal_strain`, `allowed_drift_k`, `passive_residual_k`, `decision_basis`) are deliberately not inputs: they largely determine the label.

---

## 🧠 Open-Weight Fine-Tuning (QLoRA → GGUF)

Run the same agent against a **self-hosted, fine-tuned open-weight model** instead of Bedrock. The point isn't to teach the model facts (the data store does that) — it's to make a raw open-weight model a **reliable, low-overhead tool-caller** for this exact stack:

- **Close the out-of-the-box gap** — off-the-shelf Llama 3.3 / Qwen2.5 are capable but loose at strict tool-call formatting. QLoRA bakes the call format in.
- **Teach your dialect** — the SFT traces encode *these* tool schemas and call patterns, so the model speaks your infrastructure natively.
- **Own your unit economics** — with the behavior in the weights you can strip the giant tool-description system prompt, cutting input-token overhead per inference.

### Pipeline

```bash
# Heavy deps on a GPU host (kept out of core requirements / CI)
pip install -r requirements-finetune.txt

# 1) Build agentic tool-calling SFT data  2) QLoRA fine-tune  3) merge + GGUF quantize
bash scripts/finetune_pipeline.sh
```

Traces built from version 1 of the dataset are out of date: rerun the pipeline after rebuilding the artifacts. Each trace states the row's operating conditions in the question and passes them to `classify_strategy` and `search_thermal_knowledge`, so the fine-tuned model learns to do the same. A trace never retrieves its own row as the prior case. Each trace ends with the row's `strategy_description`, of which the dataset has 17, so a model fine-tuned on these traces alone will learn that answer structure.

| Stage | Module | Output |
|-------|--------|--------|
| Build SFT traces | `src/training_data.py` | `data/finetune/{train,validation}.jsonl` |
| QLoRA fine-tune | `src/finetune.py` | LoRA adapter in `results/thermal-agent-lora/` |
| Merge + quantize | `src/quantize.py` | `results/thermal-agent.Q4_K_M.gguf` |

Base model, LoRA rank, 4-bit quantization, and the GGUF quant type are all set in [`config/finetune_config.yaml`](config/finetune_config.yaml) (defaults: Llama 3.3 70B, nf4 4-bit, `Q4_K_M`).

### Serve and switch the agent to it

Serve the GGUF behind any OpenAI-compatible endpoint (llama.cpp server, Ollama, or vLLM), then flip the provider in [`config/agent_config.yaml`](config/agent_config.yaml):

```yaml
agent:
  provider: local        # bedrock | local
local:
  model: thermal-agent
  base_url: http://localhost:8000/v1
```

`ThermalAgent.from_config()` now routes through `LocalToolBackend` — the rest of the agent loop is unchanged, and the web app runs the local provider **without any AWS credentials**.

Deployments can also retarget the agent without editing YAML — environment variables (see [`.env.example`](.env.example)) override the config values:

| Variable | Overrides |
|----------|-----------|
| `BEDROCK_AGENT_MODEL_ID` | `agent.model_id` (Bedrock provider) |
| `LOCAL_MODEL_NAME` | `local.model` |
| `LOCAL_MODEL_BASE_URL` | `local.base_url` |
| `LOCAL_MODEL_API_KEY` | `local.api_key` |
| `AWS_REGION` / `AWS_DEFAULT_REGION` | `agent.region` (Bedrock provider) |

---

## ☁️ Cloud Advisor (Amazon Bedrock AgentCore + Amazon Ergo)

An optional third mode: **Advisor Chat**, a multi-turn conversation that remembers each user. It runs as a cloud agent on **Amazon Bedrock AgentCore Runtime**, reasons with the **Amazon Ergo** model, and keeps memory in **AgentCore Memory**. It uses the same three tools as the single-shot advisor.

**It is off by default.** The Advisor Chat tab and its API routes stay hidden until you deploy the agent and set three environment variables on the web API:

| Variable | What it is |
|----------|------------|
| `AGENTCORE_RUNTIME_ARN` | ARN of the deployed agent runtime the API invokes |
| `AGENTCORE_MEMORY_ID` | AgentCore Memory that holds conversations and per-user notes |
| `AGENTCORE_REGION` | AWS Region both of them live in |

With any of the three missing, `/api/chat` answers 404 and the tab is not shown.

### How it works

```
  Browser                    Web API (src/api.py)             AgentCore Runtime (agentcore_app.py)
  Advisor Chat tab   ──▶     POST /api/chat           ──▶     CloudAdvisor.handle()
  random user ID             InvokeAgentRuntime                 1. recall notes about this user     ◀── AgentCore Memory
  + conversation ID                                             2. replay this conversation         ◀── (long-term + short-term)
                                                                3. tool-use loop on Amazon Ergo     ──▶ Bedrock Converse API
                                                                4. store the new exchange           ──▶ AgentCore Memory
```

- **Multi-turn**: every exchange is stored as a short-term memory event under the user and conversation, and replayed to the model on the next turn. Reloading the page restores the open conversation.
- **Per-user memory**: AgentCore extracts preferences and mission facts from those events into long-term records under `/users/{user}/`. Each turn searches only that user's namespace, so a new conversation still knows who it is talking to.
- **Amazon Ergo**: called through the Converse API with the inference profile `us.amazon.ergo-1.0` (the base ID `amazon.ergo-1.0` cannot be called directly). Outside the US Regions, deploy with `--model-id global.amazon.ergo-1.0`.

---

## 📁 Repository Structure

```
Thermal-Agent/
├── .github/
│   └── workflows/
│       └── ci.yml                   # GitHub Actions CI — pytest on 3.10–3.13 + web app tests/build
├── app/                             # React + Vite web app (TypeScript)
│   ├── src/
│   │   ├── components/              # Simulator, advisor, chart, and tool-call views
│   │   ├── lib/                     # Formatting helpers + unit tests
│   │   ├── api.ts                   # Typed client for the Python API
│   │   ├── App.tsx                  # App shell and tab navigation
│   │   └── styles.css               # Theme and layout
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts               # Dev server + /api proxy
├── config/
│   ├── agent_config.yaml            # Agent provider, data store, classifier paths
│   └── finetune_config.yaml         # QLoRA + GGUF fine-tuning settings
├── docs/
│   └── thermals.png                 # Hero banner image
├── notebooks/
│   ├── 01_eda.ipynb                 # Exploratory data analysis
│   ├── 02_agent_walkthrough.ipynb   # End-to-end agent walkthrough
│   └── 03_open_weight_finetuning.ipynb  # QLoRA → GGUF walkthrough
├── results/                         # Model, index & adapter artifacts (gitignored)
├── scripts/
│   ├── build_index.sh               # Build data store + train classifier
│   ├── deploy_cloud_agent.py        # Create AgentCore Memory + Runtime for the cloud advisor
│   └── finetune_pipeline.sh         # Build SFT data → QLoRA → GGUF
├── src/
│   ├── __init__.py                  # Public API exports
│   ├── agent.py                     # Tool-use agent (pluggable backend)
│   ├── api.py                       # FastAPI endpoints for the web app
│   ├── cloud_agent.py               # Multi-turn cloud advisor (AgentCore + Amazon Ergo)
│   ├── memory.py                    # Per-user memory on AgentCore Memory
│   ├── backends.py                  # Local open-weight (OpenAI-compatible) backend
│   ├── tools.py                     # Tool specs + dispatcher
│   ├── dataset.py                   # Dataset name + pinned revision
│   ├── datastore.py                 # Scenario retrieval (knowledge store)
│   ├── training_data.py             # Agentic SFT data builder
│   ├── finetune.py                  # QLoRA fine-tuning (Llama 3.3 / Qwen2.5)
│   ├── quantize.py                  # Adapter merge + GGUF quantization
│   ├── simulator.py                 # Physics-based thermal drift engine
│   └── strategy_classifier.py       # XGBoost Passive/Active/Hybrid
├── tests/
│   ├── __init__.py                  # Test package init
│   ├── test_agent.py                # Agent loop tests (mocked backend)
│   ├── test_api.py                  # Web API tests (fake agent)
│   ├── test_cloud_agent.py          # Cloud advisor tests (fake model + memory)
│   ├── test_memory.py               # AgentCore Memory wrapper tests
│   ├── test_deploy_cloud_agent.py   # AWS requests checked against the service models
│   ├── test_backends.py             # Local backend translation tests
│   ├── test_tools.py                # Tool dispatch tests
│   ├── test_dataset.py              # Dataset revision pin tests
│   ├── test_datastore.py            # Data store retrieval tests
│   ├── test_training_data.py        # SFT data builder tests
│   ├── test_classifier.py           # Classifier tests
│   └── test_simulator.py            # Physics simulator tests
├── .env.example                     # Credential / endpoint template
├── .gitignore
├── agentcore_app.py                 # AgentCore Runtime entry point for the cloud advisor
├── conftest.py                      # Pytest path configuration
├── Dockerfile.agentcore             # Cloud advisor container image (ARM64)
├── CONTRIBUTING.md                  # Development setup & PR guidelines
├── README.md
├── requirements.txt                 # Core dependencies (agent + API + tests)
├── requirements-agentcore.txt       # Cloud advisor container dependencies
└── requirements-finetune.txt        # Heavy, optional fine-tuning dependencies
```

---

## 🧩 Components

### 🔬 Physics Simulator (`src/simulator.py`)
Computes **refractive index shift** (Δn = dn/dT × ΔT) and **mechanical strain** (ε = α × ΔT) for any material-environment pair. Uses one sourced room-temperature constant per material, classifies risk as **Low → Moderate → High → Critical** on the magnitudes, and maps to a strategy hint. Exposed to the agent as the `simulate_thermal_drift` tool.

### 📚 Scenario Data Store (`src/datastore.py`)
Indexes the 40K HuggingFace scenarios with TF-IDF and retrieves the most similar prior cases by cosine similarity. Scenarios that match the text equally well are ordered by how close their operating conditions are to the ones stated. Each result carries the mitigation text and the scenario's set point, excursion, dose, and required stability. Backend-agnostic — swappable for Amazon Bedrock Knowledge Bases in production. Exposed as the `search_thermal_knowledge` tool.

### 🛠️ Agent Tools (`src/tools.py`)
Bedrock Converse tool specifications plus a `ToolDispatcher` that routes each tool call to the simulator, classifier, or data store. The classifier and the search take the same five optional operating conditions. Tools backed by a missing artifact degrade gracefully.

### 🤖 Thermal Agent (`src/agent.py`)
A tool-using agent that runs a reason-act loop — requesting tools, feeding results back, and iterating — until it returns a grounded recommendation along with the full trace of tool calls. Its system prompt tells it to pass any operating conditions the user states to the classifier and the search. The model backend is pluggable (`provider: bedrock | local`), the loop's turn budget is set via `agent.max_turns` in the config, and environment variables can override the model/endpoint settings for deployment.

### 🧠 Open-Weight Backend & Fine-Tuning (`src/backends.py`, `src/training_data.py`, `src/finetune.py`, `src/quantize.py`)
`LocalToolBackend` runs a self-hosted, QLoRA-fine-tuned Llama 3.3 / Qwen2.5 model (exported to GGUF) behind an OpenAI-compatible endpoint, translating Bedrock Converse ↔ OpenAI tool-calling so it drops straight into the agent loop. The fine-tuning trio builds agentic SFT traces, runs 4-bit QLoRA, and merges + quantizes the adapter to GGUF.

### 🖥️ Web App (`app/`, `src/api.py`)
A React + Vite single-page app written in TypeScript, with the same two modes as before: a **Physics Simulator** (material, environment, and ΔT override, with a risk scale and a log-scale material comparison chart) and an **AI Thermal Advisor** (a scenario form with optional operating conditions, the agent's recommendation plus an expandable trace of every tool call, including the classifier's probability distribution). It talks to a FastAPI layer with three endpoints: `GET /api/meta` (option lists and reference data), `POST /api/simulate`, and `POST /api/advise`. The API also serves the built app from `app/dist`, so production needs only one process.

### ☁️ Cloud Advisor (`agentcore_app.py`, `src/cloud_agent.py`, `src/memory.py`)
The optional multi-turn advisor. `agentcore_app.py` serves the AgentCore Runtime contract, `CloudAdvisor` recalls the user's notes, replays the conversation, runs the tool-use loop on Amazon Ergo, and stores the exchange; `AgentCoreMemory` wraps the short-term and long-term memory calls. The web API exposes it as `POST /api/chat` and `GET /api/chat/history`, both of which answer 404 until the three `AGENTCORE_*` variables are set.

### 📊 Strategy Classifier (`src/strategy_classifier.py`)
XGBoost classifier predicting **Passive / Active / Hybrid** strategies from the material, instrument, environment, and thermal effect, plus any of five optional operating conditions (set point, uncontrolled temperature limits, dose, required stability). The probabilities are the model's raw softmax output; no calibration step is applied. Exposed as the `classify_strategy` tool and usable standalone.

---

## 🧪 Testing

Tests run automatically via **GitHub Actions CI** on every push and pull request against Python 3.10, 3.11, 3.12, and 3.13.

```bash
# Run all tests locally
pytest tests/ -v

# Run a single suite
pytest tests/test_agent.py -v

# Web app: unit tests, then type-check and production build
cd app && npm test && npm run build
```

The agent tests use a scripted fake Bedrock client, and the API tests swap in a fake agent, so the full tool-use loop and every endpoint are exercised **without any AWS calls**. The cloud advisor's AWS requests are checked against the real service models with botocore's Stubber, which catches a wrong parameter name or type without a network call.

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, testing instructions, and pull request guidelines.

---

## 📜 License

This project is licensed under the [Apache License 2.0](LICENSE) .

The companion [dataset](https://huggingface.co/datasets/Taylor658/deep-space-optical-chip-thermal-dataset) is separately licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Copyright (c) 2026 A Taylor

---

## 📬 Contact

Have questions, ideas, or want to collaborate? Reach out directly:

[![Contact A Taylor](https://img.shields.io/badge/Contact-A%20Taylor-brightgreen?logo=mail.ru&logoColor=white)](https://ataylor.getform.com/5w8wz)
