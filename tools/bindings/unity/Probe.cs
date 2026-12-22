using System;
using Gen2;
using UnityEngine;

public sealed class Probe : MonoBehaviour {
    [Serializable]
    private sealed class Reply {
        public string text;
        public string finish;
    }

    public const string Prompt = "Return only the order reference from this note. \"Please ship order B-219 tomorrow.\"";
    private string text = "";

    private void Start() {
        var chat = gameObject.AddComponent<Gen2Chat>();
        chat.ModelPath = Environment.GetEnvironmentVariable("PIO_TEST_MODEL");
        chat.Failed.AddListener(message => {
            Debug.LogError(message);
            Application.Quit(1);
        });
        chat.EventJson.AddListener(json => {
            var reply = JsonUtility.FromJson<Reply>(json);
            text += reply.text;
            if (string.IsNullOrEmpty(reply.finish)) return;
            if (text.Trim() != "B-219") {
                Debug.LogError(text);
                Application.Quit(1);
                return;
            }
            Debug.Log("Gen2 player passed");
            Application.Quit(0);
        });
        chat.Begin(Prompt);
    }
}
