"""Run C# and C++ consumers using only the files in the staged engine packages."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from parity import ROOT, validate


def run(package, work, model):
    sdk = package / "Gen2/Source/ThirdParty/Gen2"
    cpp = work / "cpp"
    subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-I", sdk, ROOT / "gen2-cpp/parity.cpp",
                    "-L", sdk, "-lgen2_ffi", f"-Wl,-rpath,{sdk}", "-o", cpp], check=True)

    runtime = package / "ai.saberra.gen2/Runtime"
    shutil.copytree(runtime, work / "Runtime")
    shutil.copyfile(ROOT / "gen2-dotnet/Parity~/Program.cs", work / "Program.cs")
    (work / "Client.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
  </PropertyGroup>
</Project>
""")
    subprocess.run(["dotnet", "build"], cwd=work, check=True)
    env = dict(os.environ)
    for key in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    args = [model, "Say hi 🌍"]
    expected = validate(subprocess.check_output([cpp, *args], cwd=work, env=env, timeout=180))
    plugin, = (work / "Runtime/Plugins").glob("*/libgen2_ffi.*")
    shutil.copyfile(plugin, work / "bin/Debug/net8.0" / plugin.name)
    output = subprocess.check_output(["dotnet", "bin/Debug/net8.0/Client.dll", *args],
                                     cwd=work, env=env, timeout=180)
    if validate(output) != expected:
        raise RuntimeError("Packaged C# and C++ clients disagree")
    print(f"Packaged C# and C++ clients passed: {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        run(args.packages.resolve(strict=True), Path(temp), Path(os.environ["PIO_TEST_MODEL"]).resolve(strict=True))
