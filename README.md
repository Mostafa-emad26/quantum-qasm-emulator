# Quantum Computer QASM Assembler & Emulator

A **Quantum Assembly (QASM) Assembler and State-Vector Emulator** built completely from scratch in **Python 3.10+ and NumPy** (with zero external quantum frameworks such as Qiskit or Cirq). Modeled on the two-phase **QRAM architecture** (*Quantum Computing for Computer Scientists*, Ch. 7).

## Architecture

```text
.qasm Program (file or interactive CLI)
        │
        ▼
[Phase 1: QuantumAssembler]  (qasm_emulator/assembler.py)
  Lexes, validates syntax, resolves labels & jump targets, builds executable IR
        │
        ▼
[Phase 2: QuantumEmulator]   (qasm_emulator/emulator.py + gates.py)
  Manages multi-qubit state vectors, unitary gate combinators,
  subregister slicing, projective measurement collapse & classical control flow
```

## Supported Features & Instruction Set

| Category | Instructions / Capabilities |
| :--- | :--- |
| **Registers & Slicing** | `INITIALIZE R [size] [bitstring]` (default 8-qubit or custom size), nested `SELECT S R start len` subregister slicing |
| **Built-In Quantum Gates** | `I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `R(theta)`, `CNOT`, `SWAP`, `TOFFOLI` / `CCNOT` |
| **Unitary Combinators** | `TENSOR` (Kronecker product), `CONCAT` (matrix composition), `INVERSE` (conjugate transpose / uncomputation) |
| **Execution & Measurement** | `APPLY U R`, projective `MEASURE R VAR` with exact partial state collapse on entangled subregisters, Dirac bra-ket state formatting |
| **Classical Control Flow** | `IF (cond) THEN ... ELSE ...`, `WHILE (cond) { ... }` with infinite-loop protection (`max_iterations`) |
| **Determinism & Testing** | Optional `--seed` for reproducible probabilistic measurement; full `unittest` test suite covering Bell states, subregister collapse, Toffoli, uncomputation, and control flow |

## Example Circuit (`examples/03_bell_state.qasm`)

```qasm
INITIALIZE R 2 [00]
U1 TENSOR H I
APPLY U1 R
APPLY CNOT R
MEASURE R BELL
```

## Quick Start

```bash
cd T23

# Run an example QASM program with a deterministic seed
python main.py examples/01_sample_superposition.qasm --seed 7

# Run Bell state entanglement circuit
python main.py examples/03_bell_state.qasm --seed 42

# Run the automated unit test suite
python -m unittest discover -s tests -v
```

## Project Structure

```text
T23/
├── main.py                               # CLI entry point (file & interactive mode)
├── qasm_emulator/
│   ├── assembler.py                      # Phase 1: QASM parser, validator & IR assembler
│   ├── emulator.py                       # Phase 2: State-vector QRAM emulator & control flow
│   └── gates.py                          # Standard quantum gates & unitary combinators
├── examples/
│   ├── 01_sample_superposition.qasm
│   ├── 02_subregister_collapse.qasm
│   └── 03_bell_state.qasm
├── tests/
│   └── test_emulator.py                  # Automated unit tests
└── Quantum_Assembler_Documentation.docx  # Formal specification & architecture docs
```
