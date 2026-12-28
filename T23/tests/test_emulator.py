from pathlib import Path
import subprocess
import sys
import unittest

from qasm_emulator import AssemblerError, EmulatorError, QuantumAssembler, QuantumEmulator

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


class TestQuantumAssemblerAndEmulator(unittest.TestCase):
    def setUp(self) -> None:
        self.assembler = QuantumAssembler()

    def run_prog(self, code: str, seed: int = 42, max_iterations: int = 10_000):
        emu = QuantumEmulator(seed=seed, printer=None, max_iterations=max_iterations)
        return emu.run_source(code), emu

    def test_sample_uniform_superposition_matches_course_output(self) -> None:
        code = (EXAMPLES_DIR / "01_sample_superposition.qasm").read_text(encoding="utf-8")
        out, emu = self.run_prog(code, seed=7)
        measured = emu.classical_vars["RES"]
        self.assertEqual(out[0], "|R> = |00>")
        self.assertEqual(out[1], "|R> = 0.5|00>+0.5|01>+0.5|10>+0.5|11>")
        self.assertIn(measured, {"00", "01", "10", "11"})
        self.assertEqual(out[2], f"Res = {measured}")

    def test_default_8_qubit_bitstring_and_reinitialize(self) -> None:
        out, emu = self.run_prog("INITIALIZE R1\nINITIALIZE R1 [00001111]")
        self.assertEqual(out[0], "|R1> = |00000000>")
        self.assertEqual(out[1], "|R1> = |00001111>")
        self.assertEqual(emu.registers["R1"].num_qubits, 8)

    def test_nested_subregister_slicing_and_apply(self) -> None:
        code = """
        INITIALIZE R1 6 [001010]
        SELECT S R1 2 4
        SELECT S2 S 0 2
        U2 TENSOR X X
        APPLY U2 S2
        """
        out, _ = self.run_prog(code)
        self.assertEqual(out[1], "|S> = <subregister of R1[2:6]>")
        self.assertEqual(out[2], "|S2> = <subregister of R1[2:4]>")
        self.assertEqual(out[3], "|S2> = <updated in R1>")
        self.assertEqual(out[4], "|R1> = |000110>")

    def test_subregister_collapse(self) -> None:
        code = (EXAMPLES_DIR / "02_subregister_collapse.qasm").read_text(encoding="utf-8")
        seen = set()
        for seed in range(20):
            _, emu = self.run_prog(code, seed=seed)
            seen.add(emu.classical_vars["RES"])
            self.assertIn(emu.classical_vars["RES"], {"00", "11"})
        self.assertEqual(seen, {"00", "11"})

    def test_bell_state_entanglement(self) -> None:
        code = (EXAMPLES_DIR / "03_bell_state.qasm").read_text(encoding="utf-8")
        outcomes = set()
        for seed in range(25):
            _, emu = self.run_prog(code, seed=seed)
            outcomes.add(emu.classical_vars["BELL"])
            self.assertIn(emu.classical_vars["BELL"], {"00", "11"})
        self.assertEqual(outcomes, {"00", "11"})

    def test_toffoli_gate(self) -> None:
        code = """
        INITIALIZE R 3 [110]
        APPLY TOFFOLI R
        APPLY CCNOT R
        INITIALIZE R2 3 [100]
        APPLY TOFFOLI R2
        """
        out, _ = self.run_prog(code)
        self.assertEqual(out[1], "|R> = |111>")
        self.assertEqual(out[2], "|R> = |110>")
        self.assertEqual(out[4], "|R2> = |100>")

    def test_concat_phase_and_inverse_uncomputation(self) -> None:
        code = """
        INITIALIZE R 1
        U1 CONCAT H R(pi/4)
        APPLY U1 R
        U1_INV INVERSE U1
        APPLY U1_INV R
        MEASURE R RES
        """
        out, emu = self.run_prog(code)
        self.assertEqual(emu.classical_vars["RES"], "0")
        self.assertEqual(out[-2], "|R> = |0>")

    def test_control_flow_if_else_and_while(self) -> None:
        code = """
        INITIALIZE R 2
        U TENSOR H H
        APPLY U R
        MEASURE R RES
        IF (RES == [00]) THEN APPLY CNOT R ELSE APPLY U R
        WHILE (RES != [10]) {
            APPLY U R
            MEASURE R RES
        }
        """
        _, emu = self.run_prog(code, seed=123)
        self.assertEqual(emu.classical_vars["RES"], "10")

    def test_syntax_and_operand_errors(self) -> None:
        bad = [
            "FOOBAR R 2", "INITIALIZE", "INITIALIZE R 2 [00] EXTRA",
            "SELECT S R 0", "APPLY H", "MEASURE R",
            "U TENSOR H", "U CONCAT H", "U INVERSE H X", "TENSOR H H",
            "INITIALIZE R [012]", "INITIALIZE R 2 [000]", "INITIALIZE R 0",
            "WHILE (RES != [10]) {\nAPPLY H R", "}",
            "APPLY I3 R", "APPLY I1048576 R", "APPLY R(not_an_angle) R", "APPLY R(pi/0) R", "APPLY R(1e500) R",
            "APPLY 123 R", "IF (RES == [0]) THEN ELSE APPLY X R",
        ]
        for prog in bad:
            with self.subTest(prog=prog):
                with self.assertRaises(AssemblerError):
                    self.assembler.parse(prog)

    def test_runtime_dimension_and_register_errors(self) -> None:
        with self.assertRaises(EmulatorError) as ctx:
            self.run_prog("INITIALIZE R 2\nAPPLY H R")
        self.assertIn("1 qubit(s)", str(ctx.exception))
        self.assertIn("2 qubit(s)", str(ctx.exception))

        for prog in [
            "U CONCAT H CNOT",
            "INITIALIZE R 25",
            "U TENSOR I1024 I2",
            "INITIALIZE R 2\nSELECT S R 0 1\nINITIALIZE R 3\nAPPLY X S",
            "APPLY H NO_SUCH_REG",
            "INITIALIZE R 1\nAPPLY UNKNOWN_GATE R",
            "INITIALIZE R 2\nSELECT S R 1 2",
            "SELECT S NO_REG 0 1",
            "IF (RES == [0]) THEN INITIALIZE R 1",
        ]:
            with self.subTest(prog=prog):
                with self.assertRaises(EmulatorError):
                    self.run_prog(prog)

        loop_code = "INITIALIZE R 1 [0]\nMEASURE R RES\nWHILE (RES == [0]) {\nAPPLY I2 R\n}"
        with self.assertRaises(EmulatorError):
            self.run_prog(loop_code, max_iterations=10)

    def test_cli_runs_cleanly_and_reports_errors_without_traceback(self) -> None:
        root = Path(__file__).resolve().parent.parent
        ok = subprocess.run(
            [sys.executable, str(root / "main.py"), str(EXAMPLES_DIR / "01_sample_superposition.qasm"), "--seed", "42"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(ok.returncode, 0)
        self.assertIn("|R> = 0.5|00>+0.5|01>+0.5|10>+0.5|11>", ok.stdout)

        quoted = subprocess.run(
            [sys.executable, str(root / "main.py"), "--seed", "42"],
            input=f'"{EXAMPLES_DIR / "01_sample_superposition.qasm"}"\n',
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(quoted.returncode, 0)
        self.assertIn("|R> = 0.5|00>+0.5|01>+0.5|10>+0.5|11>", quoted.stdout)

        bad = subprocess.run(
            [sys.executable, str(root / "main.py"), str(root / "nonexistent.qasm")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(bad.returncode, 1)
        self.assertNotIn("Traceback", bad.stderr)
        self.assertIn("Error:", bad.stderr)


if __name__ == "__main__":
    unittest.main()
