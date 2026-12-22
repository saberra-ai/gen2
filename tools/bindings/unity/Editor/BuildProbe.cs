using System;
using Gen2;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class BuildProbe {
    public static void Run() {
        using (var model = new Session(Environment.GetEnvironmentVariable("PIO_TEST_MODEL"), 4096, 2048)) {
            model.Load();
            model.StartGreedy(Probe.Prompt, 32);
            while (!model.Next().Done) {}
            Debug.Log("Gen2 editor passed");
        }
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        new GameObject("Gen2").AddComponent<Probe>();
        const string path = "Assets/Probe.unity";
        if (!EditorSceneManager.SaveScene(scene, path)) throw new Exception("Could not save probe");
        var build = BuildPipeline.BuildPlayer(new[] { path }, Environment.GetEnvironmentVariable("GEN2_PLAYER"),
                                               EditorUserBuildSettings.activeBuildTarget, BuildOptions.None);
        if (build.summary.result != BuildResult.Succeeded) throw new Exception("Player build failed");
    }
}
