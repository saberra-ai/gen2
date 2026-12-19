import unittest

from registry import verify_dependencies, verify_lock


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.expected = {"llama-cpp-sys-2": ("gen2-llama-cpp-sys-2", "0.1.156-gen2.1")}
        self.edge = {"package": "gen2-llama-cpp-sys-2", "version": "=0.1.156-gen2.1"}
        self.manifest = {"dependencies": {"llama-cpp-sys-2": self.edge}}
        self.lock = {"package": [dict(name=self.edge["package"], version="0.1.156-gen2.1",
                                      source="registry+https://github.com/rust-lang/crates.io-index",
                                      checksum="abc")]}

    def test_normalized(self):
        verify_dependencies(self.manifest, self.expected)
        verify_lock(self.lock, self.expected, {"gen2-llama-cpp-sys-2": "abc"})

    def test_stock_target(self):
        self.manifest["target"] = {"cfg(os)": {"dependencies": {
            "llama-cpp-sys-2": {"version": "=0.1.156"}}}}
        with self.assertRaises(ValueError):
            verify_dependencies(self.manifest, self.expected)

    def test_missing_or_unpinned(self):
        for edge in [None, {**self.edge, "version": "0.1.156-gen2.1"},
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
