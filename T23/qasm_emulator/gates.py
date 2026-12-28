import cmath
import math
import re
import numpy as np


class QuantumError(Exception):

    def __init__(self, message: str, line_number: int | None = None, line_text: str | None = None):
        text = f"[Line {line_number}] {message}" if line_number else message
        if line_text:
            text += f"\n  -> {line_text.strip()}"
        super().__init__(text)


class AssemblerError(QuantumError):
    pass


class EmulatorError(QuantumError):
    pass


MAX_GATE_QUBITS = 10
SQRT2_INV = 1.0 / math.sqrt(2.0)
X_GATE = np.array([[0, 1], [1, 0]], dtype=complex)
TOFFOLI_GATE = np.eye(8, dtype=complex)
TOFFOLI_GATE[[6, 7]] = TOFFOLI_GATE[[7, 6]]

BUILTIN_GATES: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=complex),
    "H": SQRT2_INV * np.array([[1, 1], [1, -1]], dtype=complex),
    "X": X_GATE,
    "NOT": X_GATE,
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    "S": np.array([[1, 0], [0, 1j]], dtype=complex),
    "T": np.array([[1, 0], [0, cmath.exp(1j * math.pi / 4.0)]], dtype=complex),
    "CNOT": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex),
    "TOFFOLI": TOFFOLI_GATE,
    "CCNOT": TOFFOLI_GATE,
}


def parse_angle(expr: str) -> float:
    def _term(t: str) -> float:
        s = t.strip().lower()
        if not s:
            raise ValueError("Empty term")
        if "pi" not in s:
            val = float(s)
        elif s in ("pi", "+pi"):
            val = math.pi
        elif s == "-pi":
            val = -math.pi
        elif s.endswith("*pi"):
            val = float(s[:-3]) * math.pi
        elif s.startswith("pi*"):
            val = math.pi * float(s[3:])
        else:
            raise ValueError(f"Unsupported angle term '{t}'")
        if not math.isfinite(val):
            raise ValueError("Non-finite angle")
        return val

    parts = expr.split("/")
    if len(parts) == 1:
        return _term(parts[0])
    if len(parts) == 2:
        den = _term(parts[1])
        if den == 0:
            raise ValueError("Division by zero")
        return _term(parts[0]) / den
    raise ValueError(f"Invalid angle '{expr}'")


def resolve_builtin_gate(token: str, ln=None, raw=None) -> np.ndarray | None:
    upper = token.strip().upper()
    if upper in BUILTIN_GATES:
        return BUILTIN_GATES[upper].copy()

    m_id = re.fullmatch(r"I_?(\d+)", upper)
    if m_id:
        dim = int(m_id.group(1))
        if dim < 2 or (dim & (dim - 1)) != 0:
            raise AssemblerError(f"Identity dimension must be a power of 2 >= 2, got {dim}.", ln, raw)
        if dim > 2**MAX_GATE_QUBITS:
            raise AssemblerError(f"Identity gate '{token}' exceeds maximum supported size ({MAX_GATE_QUBITS} qubits).", ln, raw)
        return np.eye(dim, dtype=complex)

    m_phase = re.fullmatch(r"R\((.+)\)", token.strip(), flags=re.IGNORECASE)
    if m_phase:
        try:
            theta = parse_angle(m_phase.group(1))
            return np.array([[1.0, 0.0], [0.0, cmath.exp(1j * theta)]], dtype=complex)
        except ValueError as exc:
            raise AssemblerError(f"Invalid phase angle in '{token}': {exc}", ln, raw)
    return None


def tensor_matrices(matrices: list[np.ndarray], ln=None, raw=None) -> np.ndarray:
    total_dim = 1
    for m in matrices:
        total_dim *= m.shape[0]
        if total_dim > 2**MAX_GATE_QUBITS:
            raise EmulatorError(f"TENSOR result exceeds maximum supported size ({MAX_GATE_QUBITS} qubits).", ln, raw)
    res = matrices[0]
    for m in matrices[1:]:
        res = np.kron(res, m)
    return res


def concat_matrices(matrices: list[np.ndarray], names: list[str], ln=None, raw=None) -> np.ndarray:
    for mat, gname in zip(matrices[1:], names[1:]):
        if mat.shape != matrices[0].shape:
            raise EmulatorError(f"Dimension mismatch in CONCAT: '{names[0]}' vs '{gname}'.", ln, raw)
    res = matrices[0]
    for mat in matrices[1:]:
        res = mat @ res
    return res
