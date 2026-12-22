using System;
using System.IO;
using UnrealBuildTool;

public class Gen2Runtime : ModuleRules {
    public Gen2Runtime(ReadOnlyTargetRules Target) : base(Target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        bEnableExceptions = true;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
        PrivateDependencyModuleNames.Add("Json");
        var sdk = Path.Combine(PluginDirectory, "Source", "ThirdParty", "Gen2");
        var file = Target.Platform == UnrealTargetPlatform.Mac ? "libgen2_ffi.dylib" : "libgen2_ffi.so";
        var library = Path.Combine(sdk, file);
        if (File.Exists(library)) {
            PrivateIncludePaths.Add(sdk);
        } else {
            var root = Environment.GetEnvironmentVariable("GEN2_BINDINGS_DIR")
                ?? Path.GetFullPath(Path.Combine(PluginDirectory, ".."));
            PrivateIncludePaths.Add(Path.Combine(root, "gen2-cpp", "include"));
            PrivateIncludePaths.Add(Path.Combine(root, "gen2-ffi", "include"));
            library = Path.Combine(root, "gen2-ffi", "target", "release", file);
        }
        PublicAdditionalLibraries.Add(library);
        RuntimeDependencies.Add("$(TargetOutputDir)/" + file, library);
    }
}
