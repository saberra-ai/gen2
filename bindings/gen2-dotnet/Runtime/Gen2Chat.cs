#if UNITY_2021_3_OR_NEWER
using UnityEngine;
using UnityEngine.Events;

namespace Gen2 {
    public sealed class Gen2Chat : MonoBehaviour {
        public string ModelPath;
        public UnityEvent<string> EventJson = new UnityEvent<string>();
        public UnityEvent<string> Failed = new UnityEvent<string>();
        private Generation active;

        public void Begin(string prompt) {
            Stop();
            active = new Generation(ModelPath, prompt, 128, 4096, 2048);
        }

        public void Stop() {
            active?.Dispose();
            active = null;
        }

        private void Update() {
            var current = active;
            if (current == null) return;
            try {
                if (current.Drain(json => { if (active == current) EventJson.Invoke(json); })
                    && active == current) Stop();
            } catch (System.Exception e) {
                if (active == current) Stop();
                Failed.Invoke(e.Message);
            }
        }

        private void OnDisable() => Stop();
    }
}
#endif
