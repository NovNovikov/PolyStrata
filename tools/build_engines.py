#!/usr/bin/env python3
"""Interactive Windows builder for the installed PolyStrata engine lines.

Builds in build-auto on the project drive, backs up installed files, then installs
only the selected engine and its built runtime library. Never starts a model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Spec:
    key: str
    label: str
    branch: str
    subdir: str
    target: str
    config: str | None
    destination: str | None = None
    extra: tuple[str, ...] = ()


SPECS = (
    Spec("poly", "PolyStrata: GLM, MiMo, Gemma, DeepSeek V4", "main", "", "strata-poly", "strata-mimo-mopd-q2k.json"),
    Spec("dsv41", "DeepSeek V4.1 (strata-dsv41)", "experiment/kuu-dsv41", "", "strata-dsv41", "strata-deepseek-v4.1-1214-gsq-rco-iq1-m.json", extra=("-DSTRATA_BUILD_DSV41=ON",)),
    Spec("qwen38", "Qwen 3.8, engine 0.1.58", "codex/qwen38-semantic-checkpoints", "", "strata", "strata-unsloth-ud-q6_k_xl-upstream.json"),
    Spec("qwen219", "Qwen 3.8, engine 0.2.19", "poly/session-save-port", "engine", "strata", "strata-unsloth-ud-q6_k_xl-up219.json"),
    Spec("qwen4", "Qwen 4, q4_lite geometry", "codex/strata-qwen4-checkpoints", "engine", "strata", None,
         "engines/strata-qwen4-checkpoints/build-qwen4-en/strata.exe", ("-DSTRATA_GEOMETRY=q4_lite",)),
)


def worktrees(text):
    """Return branch -> worktree path; porcelain keeps paths with spaces intact."""
    result, path = {}, None
    for line in text.splitlines():
        if line.startswith("worktree "):
            path = Path(line[len("worktree "):])
        elif line.startswith("branch refs/heads/") and path is not None:
            result[line[len("branch refs/heads/"):]] = path
    return result


def resolve_spec(spec, trees, root=ROOT):
    if spec.branch not in trees:
        raise RuntimeError(f"Source worktree for branch {spec.branch!r} is missing; nothing was built.")
    source = trees[spec.branch] / spec.subdir
    if not (source / "CMakeLists.txt").is_file():
        raise RuntimeError(f"CMake source not found: {source}")
    if spec.config:
        config = json.loads((root / spec.config).read_text(encoding="utf-8-sig"))
        destination = Path(config["exe"])
    else:
        destination = root / spec.destination
    if destination.name.lower() != spec.target.lower() + ".exe":
        raise RuntimeError(f"Config points to an unexpected engine: {destination}")
    return source.resolve(), destination


def find_cuda(root=ROOT):
    choices = [root / "engines/cuda-12.9-tools/cuda", Path(r"L:\AI_pictures_generate\cuda-12.9-tools\cuda")]
    if os.environ.get("CUDA_PATH"):
        choices.append(Path(os.environ["CUDA_PATH"]))
    for base in choices:
        nvcc = base / "bin/nvcc.exe"
        if not nvcc.is_file():
            continue
        v = subprocess.run([str(nvcc), "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        m = re.search(r"release\s+(\d+)\.(\d+)", v.stdout)
        if v.returncode == 0 and m and (int(m[1]), int(m[2])) >= (12, 9):
            return base, nvcc
    raise RuntimeError("CUDA 12.9 or newer not found. The previous builds used engines/cuda-12.9-tools/cuda.")


def find_vs():
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    choices = [Path(r"D:\Programs\Microsoft Visual Studio\2022\Community")]
    if vswhere.is_file():
        p = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        if p.returncode == 0 and p.stdout.strip():
            choices.append(Path(p.stdout.strip()))
    for base in choices:
        vcvars = base / "VC/Auxiliary/Build/vcvars64.bat"
        if vcvars.is_file():
            return base, vcvars
    raise RuntimeError("Visual Studio C++ tools (vcvars64.bat) not found.")


def find_ninja(vs, root=ROOT):
    choices = [root / ".venv/Scripts/ninja.exe", vs / "Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"]
    found = shutil.which("ninja")
    if found:
        choices.append(Path(found))
    for candidate in choices:
        if candidate.is_file():
            return candidate
    raise RuntimeError("Ninja not found in the project environment, Visual Studio, or PATH.")


def developer_environment(vcvars, cuda, temp):
    # cmd /u makes `set` UTF-16LE even on Russian Windows; no persistent env changes.
    command = f'cmd.exe /d /u /s /c "call "{vcvars}" >nul && set"'
    child_env = os.environ.copy()
    child_env.update({"TEMP": str(temp), "TMP": str(temp), "CUDA_PATH": str(cuda), "VSLANG": "1033"})
    out = subprocess.check_output(command, env=child_env)
    env = {}
    for line in out.decode("utf-16le", errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            env[key] = value
    env.update({"TEMP": str(temp), "TMP": str(temp), "CUDA_PATH": str(cuda), "PYTHONIOENCODING": "utf-8"})
    env["PATH"] = str(cuda / "bin") + os.pathsep + env.get("PATH", "")
    return env


def gpu_architectures(env):
    p = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    caps = []
    for line in p.stdout.splitlines():
        m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", line)
        if not m:
            raise RuntimeError(f"Cannot determine GPU compute capability: {line!r}")
        cap = m[1] + m[2]
        if cap not in caps:
            caps.append(cap)
    if p.returncode or not caps:
        raise RuntimeError("nvidia-smi could not determine the CUDA GPU architecture.")
    return ";".join(caps)


def include_prefix(output, header_path):
    """Find the exact bytes emitted by cl, including indentation before the path."""
    expected = os.fsencode(str(header_path)).lower().replace(b"/", b"\\")
    for line in output.splitlines():
        normalized = line.lower().replace(b"/", b"\\")
        i = normalized.find(expected)
        if i > 0:
            return line[:i]
    raise RuntimeError("Could not detect the compiler's /showIncludes prefix.")


def patch_ninja_prefix(rules, prefix):
    lines = rules.read_bytes().splitlines(keepends=True)
    hits = 0
    for i, line in enumerate(lines):
        if line.startswith(b"msvc_deps_prefix = "):
            lines[i] = b"msvc_deps_prefix = " + prefix + b"\n"
            hits += 1
    if hits != 1:
        raise RuntimeError(f"Expected exactly one Ninja MSVC dependency prefix, got {hits} in {rules}")
    rules.write_bytes(b"".join(lines))


def detect_and_test_prefix(ninja, env, build):
    with tempfile.TemporaryDirectory(prefix="msvc-probe-", dir=build) as directory:
        return _test_prefix(ninja, env, Path(directory))


def _test_prefix(ninja, env, probe):
    header = probe / "strata_autobuild_probe.hpp"
    source = probe / "probe.cpp"
    header.write_text("#pragma once\nconstexpr int value = 7;\n", encoding="utf-8")
    source.write_text('#include "strata_autobuild_probe.hpp"\nint main() { return value; }\n', encoding="utf-8")
    obj = probe / "direct.obj"
    compiler = shutil.which("cl.exe", path=env.get("PATH", ""))
    if not compiler:
        raise RuntimeError("MSVC compiler was not found in the Visual Studio environment.")
    p = subprocess.run([compiler, "/nologo", "/showIncludes", "/c", str(source), "/Fo" + str(obj)],
                       cwd=probe, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError("MSVC dependency probe failed: " + p.stdout.decode("utf-8", errors="replace"))
    prefix = include_prefix(p.stdout, header)
    # Verify Ninja itself, not just the string: its database must contain the header.
    content = (b"msvc_deps_prefix = " + prefix + b"\nrule cc\n"
               b"  command = cl /nologo /showIncludes /c $in /Fo$out\n  deps = msvc\n"
               b"build probe.obj: cc probe.cpp\n")
    (probe / "build.ninja").write_bytes(content)
    subprocess.run([str(ninja), "-C", str(probe)], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    deps = subprocess.check_output([str(ninja), "-C", str(probe), "-t", "deps", "probe.obj"], env=env)
    if b"strata_autobuild_probe.hpp" not in deps.lower():
        raise RuntimeError("Ninja did not record the synthetic header; refusing an unreliable build.")
    return prefix


def process_names():
    p = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError("Could not inspect running processes; no files were replaced.")
    return {row[0].lower() for row in csv.reader(io.StringIO(p.stdout)) if row}


def check_stopped(spec, destination):
    names = {destination.name.lower()}
    # The 0.1.58 port shares strata_kq.dll and CUDA runtime between both executables.
    if destination.parent.name.lower() == "strata-engine-0.1.58-port":
        names.update(("strata.exe", "strata-dsv41.exe"))
    running = names & process_names()
    if running:
        raise RuntimeError("Close the running engine(s) first; no process was stopped: " + ", ".join(sorted(running)))


def run_logged(cmd, env, log):
    print("\n> " + subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    with log.open("a", encoding="utf-8") as out:
        out.write("\n> " + subprocess.list2cmdline([str(x) for x in cmd]) + "\n")
        with subprocess.Popen([str(x) for x in cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1) as p:
            for line in p.stdout:
                print(line, end="", flush=True)
                out.write(line)
            code = p.wait()
        if code:
            raise RuntimeError(f"Command failed with exit code {code}. Build log: {log}")


def configure_command(cmake, ninja, source, build, nvcc, cuda, arches, spec):
    cmd = [cmake, "-S", source, "-B", build, "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja.as_posix()}",
            "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arches}",
            f"-DCMAKE_CUDA_COMPILER={nvcc.as_posix()}", f"-DCUDAToolkit_ROOT={cuda.as_posix()}", *spec.extra]
    cmake_text = (source / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    match = re.search(r"FetchContent_Declare\(strata_llamacpp\s+GIT_REPOSITORY\s+\S+\s+GIT_TAG\s+([0-9a-f]{40})", cmake_text, re.I)
    local = Path(r"L:\Temp\opencode\up-cuda-build\_deps\strata_llamacpp-src")
    if match and (local / "ggml/CMakeLists.txt").is_file():
        head = subprocess.run(["git", "-C", str(local), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(local), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        if head.returncode == dirty.returncode == 0 and head.stdout.strip().lower() == match[1].lower() and not dirty.stdout.strip():
            print(f"Using matching local llama.cpp: {local}", flush=True)
            cmd.append(f"-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP={local.as_posix()}")
    return cmd


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install_files(files, backup_root):
    """Back up everything first, then replace; restore previous files if installation fails."""
    backup_root.mkdir(parents=True, exist_ok=False)
    backups, staged, done = {}, {}, []
    for src, dst in files:
        if not src.is_file():
            raise RuntimeError(f"Build output is missing: {src}")
        if not dst.parent.is_dir():
            raise RuntimeError(f"Installation directory is missing: {dst.parent}")
        if dst.exists():
            backup = backup_root / dst.name
            shutil.copy2(dst, backup)
            backups[dst] = backup
    try:
        for src, dst in files:
            fd, name = tempfile.mkstemp(prefix=dst.name + ".new-", dir=dst.parent)
            os.close(fd)
            staged[dst] = Path(name)
            shutil.copy2(src, staged[dst])
            if sha256(src) != sha256(staged[dst]):
                raise RuntimeError(f"Staged file hash differs: {dst}")
        for _, dst in files:
            os.replace(staged[dst], dst)
            done.append(dst)
        for src, dst in files:
            if sha256(src) != sha256(dst):
                raise RuntimeError(f"Installed file hash differs: {dst}")
    except Exception:
        for dst in reversed(done):
            if dst in backups:
                fd, name = tempfile.mkstemp(prefix=dst.name + ".restore-", dir=dst.parent)
                os.close(fd)
                shutil.copy2(backups[dst], name)
                os.replace(name, dst)
            elif dst.exists():
                dst.unlink()  # only the file created by this installation
        raise
    finally:
        for temp in staged.values():
            if temp.exists():
                temp.unlink()  # only our own unpublished temporary file
    return backups


def main_object(spec):
    paths = {"poly": "src/poly/main.cpp", "dsv41": "src/dsv41/ds4_main.cpp",
             "qwen38": "src/program/generate.cpp", "qwen219": "src/program/generate.cpp",
             "qwen4": "src/program/generate.cpp"}
    return f"CMakeFiles/{spec.target}.dir/{paths[spec.key]}.obj"


def valid_dependencies(ninja, build, spec, env=None):
    p = subprocess.run([str(ninja), "-C", str(build), "-t", "deps", main_object(spec)],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    found = re.search(rb"#deps\s+(\d+)", p.stdout)
    return p.returncode == 0 and bool(found) and int(found[1]) > 0


def build_directory(spec, source, ninja):
    base = ROOT / "build-auto"
    base.mkdir(parents=True, exist_ok=True)
    build = base / spec.key
    cache = build / "CMakeCache.txt"
    if cache.exists():
        match = re.search(r"(?m)^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$", cache.read_text(encoding="utf-8", errors="replace"))
        incompatible = not match or Path(match[1].strip()).resolve() != source.resolve()
        if (build / main_object(spec)).exists() and not incompatible:
            incompatible = not valid_dependencies(ninja, build, spec)
        if incompatible:
            build = Path(tempfile.mkdtemp(prefix=spec.key + "-recovery-", dir=base))
            print(f"Old build directory is incompatible or has missing dependency data; using {build}.", flush=True)
    build.mkdir(parents=True, exist_ok=True)
    return build


def build(spec, trees):
    source, destination = resolve_spec(spec, trees)
    check_stopped(spec, destination)
    cuda, nvcc = find_cuda()
    vs, vcvars = find_vs()
    ninja = find_ninja(vs)
    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("CMake not found in PATH.")
    build_dir = build_directory(spec, source, ninja)
    env = developer_environment(vcvars, cuda, build_dir)
    arches = gpu_architectures(env)
    print(f"\nSource: {source}\nBranch: {spec.branch}\nTarget: {spec.target}\nInstall: {destination}\nCUDA: {nvcc}\nGPU architectures: {arches}\nBuild: {build_dir}", flush=True)
    prefix = detect_and_test_prefix(ninja, env, build_dir)
    print("MSVC/Ninja header tracking verified.", flush=True)
    fd, log_name = tempfile.mkstemp(prefix="build-", suffix=".log", dir=build_dir)
    os.close(fd)
    log = Path(log_name)
    run_logged(configure_command(cmake, ninja, source, build_dir, nvcc, cuda, arches, spec), env, log)
    patch_ninja_prefix(build_dir / "CMakeFiles/rules.ninja", prefix)
    all_targets = subprocess.check_output([str(ninja), "-C", str(build_dir), "-t", "targets", "all"], env=env, text=True, errors="replace")
    targets = [spec.target]
    if re.search(r"(?m)^strata_kq(?:\.dll)?:", all_targets):
        targets.append("strata_kq")
    jobs = max(1, min(6, (os.cpu_count() or 2) // 2))
    run_logged([cmake, "--build", build_dir, "--target", *targets, "-j", str(jobs)], env, log)
    if not valid_dependencies(ninja, build_dir, spec, env):
        raise RuntimeError(f"Ninja did not record compiler dependencies; nothing installed. Build log: {log}")
    exe = build_dir / (spec.target + ".exe")
    if not exe.is_file():
        raise RuntimeError(f"Built executable is missing: {exe}")
    with exe.open("rb") as f:
        signature = f.read(2)
    if signature != b"MZ":
        raise RuntimeError(f"Built executable is missing or not a Windows PE: {exe}")
    files = [(exe, destination)]
    kq = build_dir / "strata_kq.dll"
    if "strata_kq" in targets:
        files.append((kq, destination.parent / kq.name))
        print("The engine runtime strata_kq.dll will also be backed up and updated; it may be shared by other engines in this directory.", flush=True)
    check_stopped(spec, destination)
    backups = Path(tempfile.mkdtemp(prefix=spec.key + "-", dir=(ROOT / "build-auto"))) / "backup"
    install_files(files, backups)
    for src, dst in files:
        print(f"Installed: {dst}  SHA-256 {sha256(dst)}", flush=True)
    print(f"Backups: {backups}\nBuild log: {log}\nNo model was started.", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="list engine choices without building")
    ap.add_argument("--engine", choices=[s.key for s in SPECS], help="select an engine without the interactive menu")
    a = ap.parse_args(argv)
    if a.list:
        for s in SPECS:
            print(f"{s.key}: {s.label} [{s.branch}]")
        return 0
    if os.name != "nt":
        raise RuntimeError("This builder requires Windows, MSVC and NVIDIA CUDA.")
    if a.engine:
        spec = next(s for s in SPECS if s.key == a.engine)
    else:
        print("Choose the engine to build:")
        for i, s in enumerate(SPECS, 1):
            print(f"  {i}. {s.label}")
        print("  0. Exit")
        while True:
            choice = input("> ").strip()
            if choice == "0":
                return 0
            if choice.isdigit() and 1 <= int(choice) <= len(SPECS):
                spec = SPECS[int(choice) - 1]
                break
            print("Enter a number from the menu.")
    out = subprocess.check_output(["git", "worktree", "list", "--porcelain"], cwd=ROOT, text=True, encoding="utf-8")
    build(spec, worktrees(out))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        raise SystemExit(1)
