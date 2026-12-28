import math
import numpy as np

from .assembler import QuantumAssembler
from .gates import BUILTIN_GATES, EmulatorError, concat_matrices, resolve_builtin_gate, tensor_matrices

DEFAULT_QUBITS = 8
MAX_QUBITS = 20
MAX_WHILE_ITERATIONS = 10000
ZERO_TOL = 1e-10


class QuantumRegister:
    def __init__(self, name, num_qubits, state_vector, version=1):
        self.name = name
        self.num_qubits = num_qubits
        self.state_vector = state_vector
        self.version = version
        self.root = self
        self.root_offset = 0


class SubRegister:
    def __init__(self, name, root, root_offset, num_qubits, parent_version):
        self.name = name
        self.root = root
        self.root_offset = root_offset
        self.num_qubits = num_qubits
        self.parent_version = parent_version


def format_number(val):
    rounded = round(val, 4)
    if abs(rounded - round(rounded)) < ZERO_TOL:
        return str(int(rounded))
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def format_state_vector(vec, num_qubits):
    terms = []
    for idx, amp in enumerate(vec):
        if abs(amp) < ZERO_TOL:
            continue

        re = 0.0 if abs(amp.real) < ZERO_TOL else float(amp.real)
        im = 0.0 if abs(amp.imag) < ZERO_TOL else float(amp.imag)

        if im == 0.0:
            if abs(re - 1.0) < ZERO_TOL:
                coeff = ""
            elif abs(re + 1.0) < ZERO_TOL:
                coeff = "-"
            else:
                coeff = format_number(re)
        elif re == 0.0:
            if abs(im - 1.0) < ZERO_TOL:
                coeff = "i"
            elif abs(im + 1.0) < ZERO_TOL:
                coeff = "-i"
            else:
                coeff = f"{format_number(im)}i"
        else:
            sign = "+" if im >= 0 else ""
            coeff = f"({format_number(re)}{sign}{format_number(im)}i)"

        ket = f"|{idx:0{num_qubits}b}>"
        term = f"{coeff}{ket}"
        if not terms or term.startswith("-"):
            terms.append(term)
        else:
            terms.append(f"+{term}")

    if not terms:
        return f"0|{'0' * num_qubits}>"
    return "".join(terms)


class QuantumEmulator:
    def __init__(self, seed=None, max_iterations=MAX_WHILE_ITERATIONS, printer=print):
        self.rng = np.random.default_rng(seed)
        self.max_iterations = max_iterations
        self.printer = printer
        self.registers = {}
        self.subregisters = {}
        self.custom_gates = {}
        self.classical_vars = {}
        self.output_lines = []

    def emit(self, text):
        self.output_lines.append(text)
        if self.printer is not None:
            self.printer(text)

    def get_target(self, name, ln, raw):
        if name in self.registers:
            return self.registers[name]
        if name in self.subregisters:
            sub = self.subregisters[name]
            if sub.root.version != sub.parent_version:
                raise EmulatorError(f"Subregister '{sub.name}' is stale because '{sub.root.name}' was re-initialized.", ln, raw)
            return sub
        raise EmulatorError(f"Register '{name}' is not initialized.", ln, raw)

    def get_gate(self, token, ln, raw):
        if token in self.custom_gates:
            return self.custom_gates[token]
        upper = token.upper()
        if upper in self.custom_gates and upper not in BUILTIN_GATES:
            return self.custom_gates[upper]
        gate = resolve_builtin_gate(token, ln, raw)
        if gate is not None:
            return gate
        raise EmulatorError(f"Unknown gate '{token}'.", ln, raw)

    def check_condition(self, cond, ln, raw):
        var_name, op, expected = cond
        if var_name in self.classical_vars:
            actual = self.classical_vars[var_name]
        elif var_name.upper() in self.classical_vars:
            actual = self.classical_vars[var_name.upper()]
        else:
            raise EmulatorError(f"Classical variable '{var_name}' has not been assigned by MEASURE yet.", ln, raw)

        if op == "==":
            return actual == expected
        return actual != expected

    def run_source(self, source):
        self.registers.clear()
        self.subregisters.clear()
        self.custom_gates.clear()
        self.classical_vars.clear()
        self.output_lines.clear()

        statements = QuantumAssembler().parse(source)
        for stmt in statements:
            self.execute_stmt(stmt)
        return list(self.output_lines)

    def execute_stmt(self, stmt):
        op = stmt.op
        ln = stmt.ln
        raw = stmt.raw

        if op == "INITIALIZE":
            name, num_qubits, bits = stmt.args
            if name in self.subregisters:
                raise EmulatorError(f"Cannot INITIALIZE '{name}': already a subregister.", ln, raw)

            existing = self.registers.get(name)
            version = (existing.version + 1) if existing else 1
            if existing:
                existing.version = version

            if bits is not None:
                if existing and num_qubits is None and len(bits) != existing.num_qubits:
                    raise EmulatorError(
                        f"Cannot re-initialize {existing.num_qubits}-qubit register '{name}' with {len(bits)} bits.",
                        ln, raw,
                    )
                n = len(bits)
                start_index = int(bits, 2)
            else:
                n = num_qubits if num_qubits is not None else DEFAULT_QUBITS
                start_index = 0

            if n > MAX_QUBITS:
                raise EmulatorError(f"Requested {n} qubits exceeds limit ({MAX_QUBITS}).", ln, raw)

            vec = np.zeros(2**n, dtype=complex)
            vec[start_index] = 1.0
            reg = QuantumRegister(name, n, vec, version=version)
            self.registers[name] = reg
            self.emit(f"|{reg.name}> = {format_state_vector(reg.state_vector, reg.num_qubits)}")

        elif op == "SELECT":
            target_name, src_name, offset, count = stmt.args
            if target_name in self.registers:
                raise EmulatorError(f"Cannot create subregister '{target_name}': register already exists.", ln, raw)
            src = self.get_target(src_name, ln, raw)
            if offset + count > src.num_qubits:
                raise EmulatorError(f"SELECT out of bounds for '{src.name}' ({src.num_qubits} qubits).", ln, raw)

            sub = SubRegister(target_name, src.root, src.root_offset + offset, count, src.root.version)
            self.subregisters[target_name] = sub
            self.emit(f"|{sub.name}> = <subregister of {src.root.name}[{sub.root_offset}:{sub.root_offset + count}]>")

        elif op == "TENSOR":
            dest, operands = stmt.args
            mats = [self.get_gate(g, ln, raw) for g in operands]
            self.custom_gates[dest] = tensor_matrices(mats, ln, raw)

        elif op == "CONCAT":
            dest, operands = stmt.args
            mats = [self.get_gate(g, ln, raw) for g in operands]
            self.custom_gates[dest] = concat_matrices(mats, list(operands), ln, raw)

        elif op == "INVERSE":
            dest, operand = stmt.args
            mat = self.get_gate(operand, ln, raw)
            self.custom_gates[dest] = mat.conj().T

        elif op == "APPLY":
            gate_tok, target_name = stmt.args
            gate = self.get_gate(gate_tok, ln, raw)
            target = self.get_target(target_name, ln, raw)
            req_dim = 2**target.num_qubits
            if gate.shape != (req_dim, req_dim):
                gate_qubits = int(round(math.log2(gate.shape[0])))
                raise EmulatorError(
                    f"Gate '{gate_tok}' ({gate_qubits} qubit(s)) cannot act on target '{target.name}' ({target.num_qubits} qubit(s)).",
                    ln, raw,
                )

            root = target.root
            left = 2**target.root_offset
            right = 2 ** (root.num_qubits - target.root_offset - target.num_qubits)
            blocks = root.state_vector.reshape(left, req_dim, right)
            updated = np.zeros_like(blocks)
            for l in range(left):
                updated[l] = gate @ blocks[l]
            root.state_vector = updated.reshape(-1)

            if isinstance(target, SubRegister):
                self.emit(f"|{target.name}> = <updated in {root.name}>")
            self.emit(f"|{root.name}> = {format_state_vector(root.state_vector, root.num_qubits)}")

        elif op == "MEASURE":
            target_name, var_name = stmt.args
            target = self.get_target(target_name, ln, raw)
            root = target.root
            left = 2**target.root_offset
            mid = 2**target.num_qubits
            right = 2 ** (root.num_qubits - target.root_offset - target.num_qubits)

            blocks = root.state_vector.reshape(left, mid, right)
            probs = np.sum(np.abs(blocks) ** 2, axis=(0, 2))
            probs = probs / float(np.sum(probs))

            outcome = int(self.rng.choice(mid, p=probs))
            collapsed = np.zeros_like(blocks)
            collapsed[:, outcome, :] = blocks[:, outcome, :] / np.sqrt(probs[outcome])
            root.state_vector = collapsed.reshape(-1)

            bits = f"{outcome:0{target.num_qubits}b}"
            self.classical_vars[var_name] = bits
            self.classical_vars[var_name.upper()] = bits
            label = "Res" if var_name.upper() == "RES" else var_name
            self.emit(f"{label} = {bits}")

        elif op == "IF":
            branch = stmt.body if self.check_condition(stmt.args, ln, raw) else stmt.else_body
            for s in branch:
                self.execute_stmt(s)

        elif op == "WHILE":
            count = 0
            while self.check_condition(stmt.args, ln, raw):
                count += 1
                if count > self.max_iterations:
                    raise EmulatorError(f"WHILE loop exceeded maximum iteration limit ({self.max_iterations}).", ln, raw)
                for s in stmt.body:
                    self.execute_stmt(s)
