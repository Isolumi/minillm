"""Run each HumanEval answer in a fresh, fuel-limited WASI guest.

Only a verified CPython WebAssembly module executes submitted source. Never
interpret submissions with host Python, including if a guest fails to start.
The guest only needs a read-only mount of its own Python standard library.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import wasmtime as wasm

PYTHON_SHA = "2b7e7e868a882c0ab926ff1c08ac0928c1185764267a56076588e6bdbac7c091"
FUEL = 20_000_000_000
PASS = 117

# Python source passed only to the WASI guest. A few tests also call a
# second helper (e.g. poly) supplied by the prompt and expected in the answer.
HARNESS = """
import random, sys
random.seed(5090)
try:
    source, checker, entry = sys.argv[1:]
    del sys.argv[1:]
    answer = {}
    exec(source, answer)
    tests = dict(answer)
    exec(checker, tests)
    tests["check"](answer[entry])
except BaseException:
    sys.exit(1)
sys.exit(117)
"""


class Judge:
    def __init__(self, root):
        binary = (root / "python.wasm").read_bytes()
        if hashlib.sha256(binary).hexdigest() != PYTHON_SHA:
            raise ValueError("Unexpected CPython WASI build")
        self.lib = root / "lib"
        config = wasm.Config()
        config.consume_fuel = True
        config.parallel_compilation = False
        self.engine = wasm.Engine(config)
        self.module = wasm.Module(self.engine, binary)
        self.linker = wasm.Linker(self.engine)
        self.linker.define_wasi()

    def run(self, source, tests, entry):
        if "\0" in source or len(source.encode()) > 65536:
            return "invalid"
        wasi = wasm.WasiConfig()
        wasi.argv = ["/python.wasm", "-B", "-S", "-P", "-c", HARNESS, source, tests, entry]
        wasi.env = [("PYTHONPATH", "/lib/python3.15"), ("PYTHONHASHSEED", "0")]
        wasi.preopen_dir(str(self.lib), "/lib", fs_mutable=False)
        # No environment, network handles or standard streams inherited from the host.
        with wasm.Store(self.engine) as store:
            store.set_wasi(wasi)
            store.set_limits(memory_size=160 << 20, instances=2, memories=1)
            store.set_fuel(FUEL)
            instance = self.linker.instantiate(store, self.module)
            try:
                instance.exports(store)["_start"](store)
            except wasm.ExitTrap as exc:
                return "pass" if exc.code == PASS else "failed"
            except wasm.Trap:
                return "trap"
        return "failed"


def grade(guest, items):
    judge = Judge(guest)
    for case in items:
        test, name = case["test"], case["entry_point"]
        if judge.run(case["canonical"], test, name) != "pass":
            raise ValueError(f"Failed canonical solution for {case['index']}")
        if judge.run("", test, name) == "pass":
            raise ValueError("Empty submission passed")
        unique = {x: judge.run(x, test, name) for x in dict.fromkeys(case["answers"])}
        print(json.dumps([unique[x] for x in case["answers"]]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guest", type=Path)
    grade(cli.parse_args().guest, (json.loads(line) for line in sys.stdin))
