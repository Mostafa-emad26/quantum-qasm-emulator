import argparse
from pathlib import Path
import sys

from qasm_emulator import QuantumEmulator, QuantumError


def read_interactive_source():
    print("Enter quantum assembly instructions (blank line or EOF to run):")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line.strip():
            break
        lines.append(line)
    return "\n".join(lines)


def read_qasm_file(path):
    if not path.is_file():
        print(f"Error: File '{path}' was not found.", file=sys.stderr)
        return None
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        print(f"Error: '{path}' is not valid UTF-8 text.", file=sys.stderr)
        return None
    except OSError as exc:
        print(f"Error: Could not read file '{path}': {exc}", file=sys.stderr)
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quantum Computer Assembler & Emulator.")
    parser.add_argument("file", nargs="?", type=Path, help="Path to a .qasm program file.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for measurements.")
    args = parser.parse_args(argv)

    if args.file is not None:
        source = read_qasm_file(args.file)
        if source is None:
            return 1
    else:
        try:
            path_str = input("Enter .qasm file path (or press Enter to type instructions): ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            print("\nError: No input provided. Run 'python main.py <file.qasm>' or run in Terminal.", file=sys.stderr)
            return 1

        if path_str:
            source = read_qasm_file(Path(path_str))
            if source is None:
                return 1
        else:
            source = read_interactive_source()

    try:
        QuantumEmulator(seed=args.seed).run_source(source)
    except QuantumError as exc:
        print(f"Error:\n{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
