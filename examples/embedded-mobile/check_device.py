"""Check device app contents on the build host, without signing or installation."""
import json
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
import zipfile

ABI = {"gen2_abi_version", *("gen2_v1_" + key for key in
       ("open", "open_catalog", "load", "load_report", "start", "poll", "cancel", "close",
        "signals", "report", "explain", "explain_analyze", "error"))}


def run(*args):
    return subprocess.check_output(args, text=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def apple(app):
    info = plistlib.loads((app / "Info.plist").read_bytes())
    binary = app / info["CFBundleExecutable"]
    require(run("lipo", "-archs", binary).strip() == "arm64", "expected arm64")
    build = run("xcrun", "vtool", "-show-build", binary)
    platform, = info["CFBundleSupportedPlatforms"]
    expected = {"iPhoneOS": "IOS", "iPhoneSimulator": "IOSSIMULATOR"}[platform]
    require(re.search(rf"platform {expected}\s", build), f"expected {platform} code")
    require("minos " + info["MinimumOSVersion"] in build, "deployment floor differs")
    libs = run("otool", "-L", binary)
    require("Metal.framework" in libs and "libgen2_ffi" not in libs, "expected static Metal host")
    symbols = set(run("nm", "-gUj", binary).splitlines())
    for name in ABI:
        require("_" + name in symbols, f"missing {name}")
    return {"platform": platform, "minimum": info["MinimumOSVersion"],
            "arm64_bytes": binary.stat().st_size}


def android(apk):
    system = {"libc.so", "libm.so", "liblog.so", "libdl.so", "libandroid.so",
              "libvulkan.so", "libz.so", "libEGL.so", "libGLESv2.so"}
    with zipfile.ZipFile(apk) as package, tempfile.TemporaryDirectory() as folder:
        require({"classes.dex", "AndroidManifest.xml"} <= set(package.namelist()), "incomplete APK")
        prefix = "lib/arm64-v8a/"
        libs = {name.removeprefix(prefix) for name in package.namelist() if name.startswith(prefix)}
        require(libs == {"libgen2_host.so", "libgen2_ffi.so", "libc++_shared.so"},
                f"unexpected native libraries {libs}")
        sizes = {}
        for name in sorted(libs):
            path = Path(folder) / name
            path.write_bytes(package.read(prefix + name))
            sizes[name] = path.stat().st_size
            require("AArch64" in run("llvm-readelf", "-h", path), f"wrong machine in {name}")
            needed = set(re.findall(r"NEEDED.*?\[([^]]+)\]", run("llvm-readelf", "-d", path)))
            require(needed <= libs | system, f"missing {needed - libs - system}")
            if name == "libgen2_host.so":
                require("libgen2_ffi.so" in needed, "JNI bridge lacks Gen2 dependency")
            if name == "libgen2_ffi.so":
                symbols = set(run("llvm-nm", "-D", "--defined-only", "-j", path).splitlines())
                require(ABI <= symbols, f"missing ABI symbols {ABI - symbols}")
    return {"platform": "Android", "apk_bytes": apk.stat().st_size, "arm64_bytes": sizes}


if __name__ == "__main__":
    package = Path(sys.argv[1])
    print(json.dumps(apple(package) if package.suffix == ".app" else android(package)))
