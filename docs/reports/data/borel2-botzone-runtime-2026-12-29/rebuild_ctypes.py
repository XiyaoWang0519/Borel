from pathlib import Path
import subprocess, shlex

out = Path("../ctypes-novec")
out.mkdir()
mapping = {}
for line in Path("../build.log").read_text().splitlines():
    if not line.startswith("gcc ") or "/Modules/_ctypes/" not in line or "_ctypes_test" in line:
        continue
    args = shlex.split(line)
    idx = args.index("-o") + 1
    name = Path(args[idx]).name
    if "-shared" in args:
        assert name.startswith("_ctypes.cpython") and len(mapping) == 11, (len(mapping), name)
        args = [mapping.get(t, t) for t in args]
        args[idx] = "Lib/" + name
        assert not Path(args[idx]).exists()
    else:
        mapping[args[idx]] = str(out / name)
        args[idx] = str(out / name)
        args += ["-fno-tree-vectorize"]
    subprocess.run(args, check=True)
