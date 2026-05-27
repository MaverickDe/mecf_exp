# MECF Experiment — README
**Distributed Memory Mechanisms for Persistent Knowledge in AI Agents**
University of Uyo — Department of Computer Engineering

---

## What This Experiment Does

This experiment validates the three core claims of the MECF paper:

| Experiment | Paper Section | What It Proves |
|---|---|---|
| Mutation Accuracy | Algorithm 1, Section III-E | MECF correctly resolves contradictory facts. RAG cannot. |
| Temporal Recall | Algorithm 2 Line 2, Section III-F | MECF retrieves facts valid at a specific past timestamp. RAG cannot. |
| Context Precision | Equation 6, Section III-F | MECF salience budgeting selects more relevant facts within a token budget than plain top-k RAG. |

---

## Requirements

- Python 3.9 or higher
- No GPU required
- No internet connection required after installation
- No API key required

---

## Installation

### Step 1 — Make sure Python is installed
Open your terminal (Command Prompt on Windows, Terminal on Mac/Linux) and run:
```
python --version
```
You should see Python 3.9 or higher. If not, download it from https://python.org

---

### Step 2 — (Recommended) Create a virtual environment
This keeps the experiment dependencies separate from your system Python.

**On Windows:**
```
python -m venv mecf_env
mecf_env\Scripts\activate
```

**On Mac/Linux:**
```
python -m venv mecf_env
source mecf_env/bin/activate
```

You should see `(mecf_env)` appear at the start of your terminal line.

---

### Step 3 — Install dependencies
```
pip install -r requirements.txt
```

This installs four lightweight packages:
- `numpy` — numerical scoring
- `scikit-learn` — TF-IDF embeddings and cosine similarity
- `networkx` — memory graph structure
- `matplotlib` — results chart

Total download size is approximately 50MB. No large model downloads.

---

## Running the Experiment

Make sure both files are in the same folder:
```
mecf_experiment.py
requirements.txt
```

Then run:
```
python mecf_experiment.py
```

---

## Expected Output

You will see the following printed to your terminal:

```
Initialising TF-IDF embedder (fully local, no downloads)...
Ingesting events via fast path (Section III-D)...
Running consolidation + mutation resolution (Algorithm 1)...
  Active nodes  : 16
  Archived nodes: 4 (superseded — memory lineage preserved, Section III-E)

EXPERIMENT 1: MUTATION ACCURACY
...
EXPERIMENT 2: TEMPORAL RECALL ACCURACY
...
EXPERIMENT 3: CONTEXT DENSITY (SALIENCE BUDGETING)
...

RESULTS SUMMARY
Metric                                  MECF      RAG
-------------------------------------------------------
Mutation Accuracy (%)                 100.0%    0.0%
Temporal Recall Accuracy (%)          100.0%   60.0%
Context Precision (%)                  46.7%   40.0%

Chart saved → mecf_results.png
Experiment complete.
```

A file called **mecf_results.png** will be saved in the same folder.
This is the bar chart figure for the paper.

---

## File Structure

```
your_folder/
│
├── mecf_experiment.py   ← main experiment script
├── requirements.txt     ← dependencies
├── README.md            ← this file
│
└── mecf_results.png     ← generated after running (results chart)
```

---

## How the Code Maps to the Paper

Every class and function in `mecf_experiment.py` includes comments
showing exactly which paper section, equation, or algorithm it implements.

| Code Component | Paper Reference |
|---|---|
| `MemoryNode` dataclass | Section III-B, Equation 2 |
| `MECFMemory.ingest()` | Section III-D (fast path) |
| `MECFMemory.consolidate()` | Section III-D (slow path) |
| `MECFMemory._resolve_mutation()` | Algorithm 1, Section III-E, Equation 4 |
| `MECFMemory._hybrid_score()` | Equation 3, Section III-C |
| `MECFMemory._salience_score()` | Equation 6, Section III-F |
| `MECFMemory.cavl_retrieve()` | Algorithm 2, Section III-F |
| `RAGBaseline` | Baseline described in Section I and II |
| `run_mutation_experiment()` | Validates Algorithm 1, Section III-E |
| `run_temporal_experiment()` | Validates Algorithm 2 line 2, Section III-F |
| `run_density_experiment()` | Validates Equation 6, Section III-F |

---

## Troubleshooting

**`pip` not found:**
Try `pip3 install -r requirements.txt` instead.

**`python` not found:**
Try `python3 mecf_experiment.py` instead.

**Permission error on Windows:**
Run your terminal as Administrator, or use the virtual environment method above.

**Chart does not open automatically:**
The chart is saved as `mecf_results.png` in the same folder as the script.
Open it manually with any image viewer.

---

## Citation

If you use this experiment code, please cite the associated paper:

> Asotibe Princewill, Dr. Bliss Stephen, Abang Emem Okon, Philip Asuquo.
> "Distributed Memory Mechanisms for Persistent Knowledge in AI Agents:
> A Modular External Context Framework for State Preservation."
> Department of Computer Engineering, University of Uyo, Nigeria.



