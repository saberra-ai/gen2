"""Run the packaged editor and player checks on a host with the selected engine installed."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def unity(root, package, editor):
    player = root / ("Gen2.app" if sys.platform == "darwin" else "Gen2.x86_64")
    env = dict(os.environ, GEN2_PLAYER=str(player))
    env["PIO_TEST_MODEL"] = str(Path(env["PIO_TEST_MODEL"]).resolve(strict=True))
    project = root / "Project"
    for key in ("GEN2_LIBRARY", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env.pop(key, None)

    def run(binary, *args, log, marker=None):
        path = root / log
        process = subprocess.run([binary, "-batchmode", "-nographics", "-logFile", path, *args],
                                 env=env, timeout=900)
        output = path.read_text(errors="replace")
        if process.returncode or (marker and marker not in output):
            raise RuntimeError(output[-6000:])

    run(editor, "-quit", "-createProject", project, log="create.log")
    shutil.copytree(package / "ai.saberra.gen2", project / "Packages/ai.saberra.gen2")
    shutil.copytree(Path(__file__).with_name("unity"), project / "Assets", dirs_exist_ok=True)
    run(editor, "-quit", "-projectPath", project, "-executeMethod", "BuildProbe.Run",
        log="editor.log", marker="Gen2 editor passed")
    if sys.platform == "darwin":
        player, = (player / "Contents/MacOS").glob("*")
    run(player, log="player.log", marker="Gen2 player passed")


def unreal(root, package, uat):
    target = "Mac" if sys.platform == "darwin" else "Linux"
    subprocess.run([uat, "BuildPlugin", f"-Plugin={package}/Gen2/Gen2.uplugin",
                    f"-Package={root}/Plugin", f"-TargetPlatforms={target}"],
                   env={k: v for k, v in os.environ.items() if k != "GEN2_BINDINGS_DIR"},
                   check=True, timeout=3600)
    if not list((root / "Plugin/Binaries" / target).glob("*Gen2Runtime*")):
        raise RuntimeError("Missing packaged Unreal module")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    engine = parser.add_mutually_exclusive_group(required=True)
    engine.add_argument("--unity", type=Path, help="Unity Editor executable")
    engine.add_argument("--unreal", type=Path, help="Engine/Build/BatchFiles/RunUAT.sh")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        run = unity if args.unity else unreal
        run(Path(temp), args.packages.resolve(strict=True), (args.unity or args.unreal).resolve(strict=True))
