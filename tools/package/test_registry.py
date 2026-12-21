import unittest

from registry import verify_dependencies, verify_lock


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.expected = {"llama-cpp-sys-2": ("gen2-llama-cpp-sys-2", "0.1.156-gen2.2")}
        self.edge = {"package": "gen2-llama-cpp-sys-2", "version": "=0.1.156-gen2.2"}
        self.manifest = {"dependencies": {"llama-cpp-sys-2": self.edge}}
        self.lock = {"package": [dict(name=self.edge["package"], version="0.1.156-gen2.2",
                                      source="registry+https://github.com/rust-lang/crates.io-index",
                                      checksum="abc")]}

    def test_normalized(self):
        verify_dependencies(self.manifest, self.expected)
        verify_lock(self.lock, self.expected, {"gen2-llama-cpp-sys-2": "abc"})

    def test_missing_metal(self):
        self.manifest["package"] = {"name": "gen2-llama-cpp-2"}
        with self.assertRaises(ValueError):
            verify_dependencies(self.manifest, self.expected)
        from registry import APPLE
        self.manifest["target"] = {APPLE: {"dependencies": {"llama-cpp-sys-2": self.edge}}}
        with self.assertRaises(ValueError):
            verify_dependencies(self.manifest, self.expected)
        self.edge["features"] = ["metal"]
        verify_dependencies(self.manifest, self.expected)

    def test_stock_target(self):
        self.manifest["target"] = {"cfg(os)": {"dependencies": {
            "llama-cpp-sys-2": {"version": "=0.1.156"}}}}
        with self.assertRaises(ValueError):
            verify_dependencies(self.manifest, self.expected)

    def test_missing_or_unpinned(self):
        for edge in [None, {**self.edge, "version": "0.1.156-gen2.2"},
                     {**self.edge, "path": "./vendor"}]:
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                verify_dependencies({"dependencies": {"llama-cpp-sys-2": edge}}, self.expected)

    def test_unrelated_archive(self):
        with self.assertRaises(ValueError):
            verify_lock(self.lock, self.expected, {"gen2-llama-cpp-sys-2": "def"})

    def test_duplicate_provider(self):
        self.lock["package"].append(dict(name="llama-cpp-sys-2", version="0.1.156"))
        with self.assertRaises(ValueError):
            verify_lock(self.lock, self.expected, {"gen2-llama-cpp-sys-2": "abc"})


class HostTest(unittest.TestCase):
    def test_dead_code_does_not_qualify(self):
        from registry import linked_symbols
        symbols = linked_symbols("0x1000 0x20 [3] _llama_decode\n"
                                 "<<dead>> 0x20 [4] _mtmd_audio_stream_init")
        self.assertEqual(symbols, {"llama_decode"})

    def test_release_artifact_matches_native_and_rust(self):
        from registry import verify_revision
        pin = "a" * 40
        verify_revision(pin, pin.encode(), f"cargo:rustc-env=GEN2_LLAMA_REVISION={pin}")
        with self.assertRaises(ValueError):
            verify_revision(pin, pin.encode(), "cargo:rustc-env=GEN2_LLAMA_REVISION=abcd")
        with self.assertRaises(ValueError):
            verify_revision(pin, b"unrelated", f"cargo:rustc-env=GEN2_LLAMA_REVISION={pin}")
