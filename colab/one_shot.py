# gradientTrace - one-shot Colab cell
# Paste this whole file into a single Colab cell.
# Runtime: GPU (T4/L4/A100) or TPU v5e-1.
# Colab Secrets: HF_TOKEN (write scope) required for Hub checkpoints; WANDB_API_KEY optional.
RUN = "smoke"                        # "smoke" (~10 min sanity) | "full" (real training)
HUB_ID = "Yashhh999/gradientTrace"   # HF model repo to receive checkpoints
PUSH_SMOKE = False                   # also push the smoke model to "<HUB_ID>-smoke"
MAX_STEPS = 600                      # full run: stop after this many optimizer steps per session
                                     # (~2.5-3 h on v5e-1; RESUME keeps counting from the checkpoint)
                                     # 0 = all EPOCHS, bounded only by Colab's session limit
SAVE_EVERY = 300                     # full run: checkpoint + eval every N steps, pushed to the Hub
EPOCHS = None                        # None = config (3); e.g. 1 for a single full-data pass
RESUME = False                       # continue from the newest checkpoint: local first, else the Hub

import os, shutil, subprocess, sys


def run(command, check=True):
    """Stream a child's output through the kernel; Colab sometimes hides raw child fds."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with subprocess.Popen(
        command,
        shell=isinstance(command, str),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    ) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
    if check and proc.returncode:
        raise RuntimeError(f"command failed with exit {proc.returncode}: {command}")
    return proc.returncode


try:  # Colab secrets -> env
    from google.colab import userdata

    for key in ("HF_TOKEN", "WANDB_API_KEY"):
        try:
            value = userdata.get(key)
            if value:
                os.environ[key] = value
        except Exception:
            pass
except ImportError:
    pass

is_tpu = bool(os.environ.get("COLAB_TPU_ADDR") or os.environ.get("PJRT_DEVICE") == "TPU")

REPO_DIR = "/content/gradientTrace"
REPO_URL = "https://github.com/Yashhh999/gradientTrace.git"
# "git pull --ff-only" exits 128 whenever this clone has a local commit, a detached HEAD,
# or a rewritten remote, and with check=True that kills the cell before training starts.
# runs/ is gitignored, so resetting the clone keeps every checkpoint this cell wrote.
if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    if os.path.isdir(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
else:  # keep runs/ so RESUME works
    for command in (
        ["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin", "main", "--quiet"],
        ["git", "-C", REPO_DIR, "reset", "--hard", "FETCH_HEAD", "--quiet"],
        ["git", "-C", REPO_DIR, "clean", "-ffdq"],
    ):
        subprocess.run(command, check=True)
os.chdir(REPO_DIR)
run("pip -q install -r requirements.txt")

if is_tpu:
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    from importlib.metadata import PackageNotFoundError, version

    def installed(name):
        try:
            return version(name).split("+")[0]
        except PackageNotFoundError:
            return None

    # torch_xla is a stale leftover in this image. While it is installed,
    # transformers and accelerate take the XLA code path instead of the native
    # TPU backend, and its _XLAC.so is ABI-locked to a torch build that no
    # longer exists here (undefined symbol on import).
    had_xla = installed("torch_xla") is not None
    run("pip -q uninstall -y torch_xla", check=False)

    # Installing torch_xla also downgraded libtpu (2.8.0 pins 0.0.17), whose
    # PJRT plugin is too old for the image's torch_tpu client: creating the
    # PjRt client dies on "Unexpected option name ... premapped_buffer_size".
    # Restore the libtpu torch_tpu declares, else the newest published one.
    from importlib.metadata import requires
    from packaging.requirements import Requirement

    libtpu_req = None
    try:
        for raw in requires("torch_tpu") or []:
            req = Requirement(raw)
            if req.name.replace("_", "-").lower() == "libtpu":
                libtpu_req = req
                break
    except Exception:
        pass
    libtpu_v = installed("libtpu")
    if libtpu_req is not None and str(libtpu_req.specifier):
        if libtpu_v is None or not libtpu_req.specifier.contains(libtpu_v, prereleases=True):
            print(f"[gradientTrace] libtpu {libtpu_v} -> {libtpu_req.specifier} (required by torch_tpu)")
            run(f"pip -q install 'libtpu{libtpu_req.specifier}'", check=False)
    elif had_xla:
        print(f"[gradientTrace] torch_xla pinned libtpu {libtpu_v}; restoring the newest libtpu")
        run("pip -q install -U libtpu", check=False)

    # The native torch_tpu backend loads the compiled extension matching the
    # running torch; extensions ship for torch 2.11-2.15. 2.14.1 is the build
    # this image originally came with.
    supported = ("2.11", "2.12", "2.13", "2.14", "2.15")

    def torch_build():
        value = installed("torch")
        minor = ".".join(value.split(".")[:2]) if value else None
        return minor, value

    minor, torch_v = torch_build()
    if minor not in supported:
        print(f"[gradientTrace] torch {torch_v} has no torch_tpu extension; restoring 2.14.1")
        run("pip -q uninstall -y torchvision torchaudio", check=False)
        for target in ("2.14.1", "2.14.0"):
            run(
                f"pip -q install 'torch=={target}' --no-deps "
                "--index-url https://download.pytorch.org/whl/cpu",
                check=False,
            )
            minor, torch_v = torch_build()
            if minor == "2.14":
                break
    if minor not in supported:
        raise RuntimeError(
            f"torch {torch_v} cannot drive the native TPU backend (need 2.11-2.15); see pip output above"
        )

    # Do NOT import torch in this kernel: on TPU that claims the chip and the
    # training child can then no longer initialize libtpu. Verify in a
    # short-lived child instead: detection, a manual seed (the first call that
    # creates the PjRt client) and a real device op, so a bad libtpu fails here
    # instead of half-way through Trainer setup.
    try:
        run(
            [
                sys.executable,
                "-c",
            "from gradienttrace.runtime import detect_runtime;"
            "import torch; import importlib.metadata as md;"
            "r = detect_runtime();"
            # A TPU VM whose torch_tpu cannot load is a broken install, not a CPU box, so
            # name the build instead of printing a bare "expected tpu, got cpu".
            "assert r.kind == 'tpu', ("
            "  f'expected the native TPU backend, got {r}; restart the runtime and '"
            "  're-run this cell. If it persists, this image has no torch_tpu '"
            "  f'extension for torch {torch.__version__}.');"
            "torch.manual_seed(0);"
            "total = float(torch.ones(8, device='tpu:0').sum());"
            "print('[gradientTrace]', r.name, '| precision', r.precision,"
            " '| micro_batch', r.micro_bs, 'x accum', r.grad_accum,"
            " '| libtpu', md.version('libtpu'), '| device op ok:', total)",
            ]
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc}\nIf the error mentions a PjRt/libtpu mismatch, restart the runtime "
            "(Runtime > Restart session) and re-run this cell."
        ) from exc
    print(f"[gradientTrace] torch {torch_v} | native torch_tpu | torch_xla removed")
else:
    import torch
    import transformers

    assert torch.cuda.is_available(), "Select a GPU or TPU runtime: Runtime > Change runtime type."
    print(f"[gradientTrace] torch {torch.__version__} | transformers {transformers.__version__} | tpu=False")

# Optional: attach prompt-paired frontier/humanized data stored on Drive
#   shutil.copy("/content/drive/MyDrive/gradientTrace/local.jsonl", "data/local.jsonl")

push = RUN == "full" or PUSH_SMOKE
hub = HUB_ID if RUN == "full" else HUB_ID + "-smoke"
cmd = [sys.executable, "-m", "gradienttrace.train", "--config", "configs/base.yaml",
       "--hub-model-id", hub]
if RUN == "smoke":
    cmd += ["--smoke", "--max-steps", "40"]
else:
    if MAX_STEPS:
        cmd += ["--max-steps", str(MAX_STEPS)]
    if SAVE_EVERY:
        cmd += ["--save-steps", str(SAVE_EVERY)]
    if EPOCHS:
        cmd += ["--epochs", str(EPOCHS)]
if push:
    assert os.environ.get("HF_TOKEN"), "Add HF_TOKEN (write scope) to Colab Secrets to push checkpoints."
    cmd.append("--push-to-hub")
if RESUME:
    cmd.append("--resume")

print("[gradientTrace]", " ".join(cmd))
run(cmd)
print("[gradientTrace] done" + (f" -> https://huggingface.co/{hub}" if push else " (local run, no push)"))
