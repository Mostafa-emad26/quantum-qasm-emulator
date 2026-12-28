import re

from .gates import AssemblerError, resolve_builtin_gate

RESERVED_WORDS = {
    "INITIALIZE", "INITIALIZER", "SELECT", "APPLY", "MEASURE",
    "TENSOR", "CONCAT", "INVERSE", "IF", "THEN", "ELSE", "WHILE",
}


class Stmt:
    def __init__(self, op, ln, raw, args=(), body=None, else_body=None):
        self.op = op
        self.ln = ln
        self.raw = raw
        self.args = args
        self.body = body if body is not None else []
        self.else_body = else_body if else_body is not None else []


def check_name(name, kind, ln, raw):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise AssemblerError(f"Invalid {kind} name '{name}'.", ln, raw)
    if name.upper() in RESERVED_WORDS:
        raise AssemblerError(f"'{name}' is a reserved keyword.", ln, raw)
    return name


def check_gate(token, ln, raw):
    if re.fullmatch(r"R\(.+\)", token, flags=re.IGNORECASE):
        resolve_builtin_gate(token, ln, raw)
        return token
    if "(" in token or ")" in token:
        raise AssemblerError(f"Invalid gate syntax '{token}'.", ln, raw)
    check_name(token, "gate", ln, raw)
    if token.upper().startswith("I"):
        resolve_builtin_gate(token, ln, raw)
    return token


def parse_int(text, label, ln, raw):
    if not re.fullmatch(r"[+-]?\d+", text):
        raise AssemblerError(f"Expected integer for {label}, got '{text}'.", ln, raw)
    return int(text)


def parse_bits(text, ln, raw):
    match = re.fullmatch(r"\[([01]+)\]", text)
    if not match:
        raise AssemblerError(f"Invalid bit pattern '{text}'. Format: [0101]", ln, raw)
    return match.group(1)


def parse_condition(text, ln, raw):
    match = re.fullmatch(r"\(?\s*([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=)\s*(\[[01]+\]|[01]+)\s*\)?", text.strip())
    if not match:
        raise AssemblerError(f"Invalid condition '{text}'. Format: (VAR == [01])", ln, raw)
    bits = match.group(3)
    if bits.startswith("["):
        bits = bits[1:-1]
    return (match.group(1), match.group(2), bits)


class QuantumAssembler:

    def parse(self, source):
        if not isinstance(source, str):
            raise AssemblerError("Source must be a string.")

        lines = []
        for ln, raw in enumerate(source.splitlines(), start=1):
            clean = raw.split("//")[0].split("#")[0].strip()
            if clean:
                lines.append((ln, raw, clean))

        stmts, pos = self.parse_block(lines, 0, stop_on_brace=False)
        if pos < len(lines):
            raise AssemblerError("Trailing code after end of program.", lines[pos][0], lines[pos][1])
        return stmts

    def parse_block(self, lines, pos, stop_on_brace):
        stmts = []
        while pos < len(lines):
            ln, raw, text = lines[pos]
            if text == "}":
                if not stop_on_brace:
                    raise AssemblerError("Unexpected '}'", ln, raw)
                return stmts, pos + 1
            stmt, pos = self.parse_statement(lines, pos)
            stmts.append(stmt)

        if stop_on_brace:
            raise AssemblerError("Unclosed block: expected '}'", lines[-1][0], lines[-1][1])
        return stmts, pos

    def parse_statement(self, lines, pos):
        ln, raw, text = lines[pos]
        tokens = text.split()
        head = tokens[0].upper()

        if head == "IF":
            match = re.match(r"^IF\s*(\([^)]*\))\s+THEN\s+(.+)$", text, flags=re.IGNORECASE)
            if not match:
                raise AssemblerError("Syntax: IF (VAR == [bits]) THEN <instr> [ELSE <instr>]", ln, raw)
            cond = parse_condition(match.group(1), ln, raw)
            parts = re.split(r"\s+ELSE\s+", match.group(2).strip(), maxsplit=1, flags=re.IGNORECASE)
            if not parts[0].strip():
                raise AssemblerError("Missing instruction after THEN.", ln, raw)
            then_stmt = [self.parse_simple(parts[0].split(), ln, raw)]
            else_stmt = []
            if len(parts) == 2:
                else_stmt = [self.parse_simple(parts[1].split(), ln, raw)]
            return Stmt("IF", ln, raw, args=cond, body=then_stmt, else_body=else_stmt), pos + 1

        if head == "WHILE":
            match = re.match(r"^WHILE\s*(\([^)]*\))\s*\{$", text, flags=re.IGNORECASE)
            if not match:
                raise AssemblerError("Syntax: WHILE (VAR != [bits]) {", ln, raw)
            cond = parse_condition(match.group(1), ln, raw)
            body, next_pos = self.parse_block(lines, pos + 1, stop_on_brace=True)
            return Stmt("WHILE", ln, raw, args=cond, body=body), next_pos

        if head in ("ELSE", "THEN"):
            raise AssemblerError(f"Unexpected '{tokens[0]}' without IF.", ln, raw)

        return self.parse_simple(tokens, ln, raw), pos + 1

    def parse_simple(self, tokens, ln, raw):
        if not tokens:
            raise AssemblerError("Empty instruction.", ln, raw)
        head = tokens[0].upper()

        if head in ("INITIALIZE", "INITIALIZER"):
            if len(tokens) < 2 or len(tokens) > 4:
                raise AssemblerError("Syntax: INITIALIZE R [num_qubits] [[bits]]", ln, raw)
            reg = check_name(tokens[1], "register", ln, raw)
            num_qubits = None
            bits = None
            if len(tokens) == 3:
                if tokens[2].startswith("["):
                    bits = parse_bits(tokens[2], ln, raw)
                else:
                    num_qubits = parse_int(tokens[2], "num_qubits", ln, raw)
                    if num_qubits <= 0:
                        raise AssemblerError("Register size must be >= 1.", ln, raw)
            elif len(tokens) == 4:
                num_qubits = parse_int(tokens[2], "num_qubits", ln, raw)
                bits = parse_bits(tokens[3], ln, raw)
                if len(bits) != num_qubits:
                    raise AssemblerError(f"Bitstring length ({len(bits)}) does not match register size ({num_qubits}).", ln, raw)
            return Stmt("INITIALIZE", ln, raw, args=(reg, num_qubits, bits))

        if head == "SELECT":
            if len(tokens) != 5:
                raise AssemblerError("Syntax: SELECT S R OFFSET NUMQUBITS", ln, raw)
            target = check_name(tokens[1], "subregister", ln, raw)
            source = check_name(tokens[2], "register", ln, raw)
            offset = parse_int(tokens[3], "OFFSET", ln, raw)
            count = parse_int(tokens[4], "NUMQUBITS", ln, raw)
            if offset < 0 or count <= 0:
                raise AssemblerError("Invalid offset or num_qubits in SELECT.", ln, raw)
            return Stmt("SELECT", ln, raw, args=(target, source, offset, count))

        if head == "APPLY":
            if len(tokens) != 3:
                raise AssemblerError("Syntax: APPLY GATE REGISTER", ln, raw)
            gate = check_gate(tokens[1], ln, raw)
            target = check_name(tokens[2], "register", ln, raw)
            return Stmt("APPLY", ln, raw, args=(gate, target))

        if head == "MEASURE":
            if len(tokens) != 3:
                raise AssemblerError("Syntax: MEASURE REGISTER RESULT_VAR", ln, raw)
            target = check_name(tokens[1], "register", ln, raw)
            var_name = check_name(tokens[2], "variable", ln, raw)
            return Stmt("MEASURE", ln, raw, args=(target, var_name))

        if len(tokens) >= 2 and tokens[1].upper() in ("TENSOR", "CONCAT", "INVERSE"):
            dest = check_name(tokens[0], "gate", ln, raw)
            op = tokens[1].upper()
            operands = tokens[2:]
            if op in ("TENSOR", "CONCAT"):
                if len(operands) < 2:
                    raise AssemblerError(f"{op} requires at least 2 gate operands.", ln, raw)
                for g in operands:
                    check_gate(g, ln, raw)
                return Stmt(op, ln, raw, args=(dest, tuple(operands)))
            if len(operands) != 1:
                raise AssemblerError("INVERSE requires exactly 1 gate operand.", ln, raw)
            operand = check_gate(operands[0], ln, raw)
            return Stmt(op, ln, raw, args=(dest, operand))

        if head in ("TENSOR", "CONCAT", "INVERSE"):
            raise AssemblerError(f"Combinator '{tokens[0]}' requires destination gate first: U {head} ...", ln, raw)

        raise AssemblerError(f"Unknown instruction '{tokens[0]}'.", ln, raw)
