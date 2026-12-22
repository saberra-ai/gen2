"""Stage local game engine plug-ins or a Flutter Android package with native dependencies."""
import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from bindings import FFI, ROOT, SYS, distribution_notices

BINDINGS = ROOT / "bindings"


def desktop(out, library):
    sys.path.insert(0, str(BINDINGS / "gen2-python/src"))
    from gen2 import Gen2

    Gen2(library)
    system, cpu = sys.platform, platform.machine()
    if (system, cpu) not in (("darwin", "arm64"), ("darwin", "x86_64"), ("linux", "x86_64")):
        raise ValueError("Expected macOS arm64/x86_64 or Linux x86_64")
    name = "libgen2_ffi.dylib" if system == "darwin" else "libgen2_ffi.so"

    unity = out / "ai.saberra.gen2"
    source = BINDINGS / "gen2-dotnet"
    shutil.copytree(source / "Runtime", unity / "Runtime")
    manifest = json.loads((source / "package.json").read_text())
    manifest["description"] = f"Local Gen2 inference for {system} {cpu}."
    (unity / "package.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plugins = unity / "Runtime/Plugins" / ("macOS" if system == "darwin" else "x86_64")
    plugins.mkdir(parents=True)
    shutil.copyfile(library, plugins / name)

    unreal = out / "Gen2"
    source = BINDINGS / "gen2-unreal"
    shutil.copytree(source / "Source", unreal / "Source")
    shutil.copyfile(source / "Gen2.uplugin", unreal / "Gen2.uplugin")
    sdk = unreal / "Source/ThirdParty/Gen2"
    sdk.mkdir(parents=True)
    shutil.copyfile(FFI / "include/gen2.h", sdk / "gen2.h")
    shutil.copyfile(BINDINGS / "gen2-cpp/include/gen2.hpp", sdk / "gen2.hpp")
    shutil.copyfile(library, sdk / name)
    return unity, unreal


def flutter(out, aar):
    root = out / "gen2"
    source = BINDINGS / "gen2-dart"
    shutil.copytree(source / "lib", root / "lib")
    (root / "pubspec.yaml").write_text((source / "pubspec.yaml").read_text() + """
flutter:
  plugin:
    platforms:
      android:
        ffiPlugin: true
""")
    android = root / "android"
    shutil.copytree(source / "android", android, ignore=shutil.ignore_patterns(".gradle", "build"))
    libs = android / "src/main/jniLibs/arm64-v8a"
    libs.mkdir(parents=True)
    with zipfile.ZipFile(aar) as package:
        for name in ("libgen2_ffi.so", "libc++_shared.so"):
            path = libs / name
            path.write_bytes(package.read("jni/arm64-v8a/" + name))
            header = subprocess.check_output(["llvm-readelf", "-h", path], text=True)
            if "AArch64" not in header:
                raise ValueError(f"Expected arm64-v8a {name}")
        symbols = subprocess.check_output(["llvm-nm", "-D", "--defined-only", libs / "libgen2_ffi.so"], text=True)
        if " gen2_v1_schema_version\n" not in symbols:
            raise ValueError("Expected Gen2 ABI v1")
    return (root,)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--library", type=Path, help="Trusted host gen2-ffi shared library")
    source.add_argument("--aar", type=Path, help="Android arm64 AAR built by tools/bindings/android.sh")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    sys.path.insert(0, str(SYS))
    import native_package

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "packages"
        packages = desktop(stage, args.library.resolve()) if args.library else flutter(stage, args.aar)
        for package in packages:
            for path in ["LICENSE", *distribution_notices(native_package)]:
                target = package / "Notices" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, target)
        stage.rename(args.out)


if __name__ == "__main__":
    main()
