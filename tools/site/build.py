"""Build a self-contained HTML handbook. Run from any directory."""
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
import json
import re
import shutil
import zipfile

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/offline-docs"
SOURCE = ROOT / "docs/site"
PAGES = {
    "Start here": {
        "Overview": "docs/site/index.md",
        "Examples": "examples/README.md",
        "Compatibility": "docs/site/compatibility.md",
        "App migration": "docs/site/migration.md",
    },
    "Build an app": {
        "Offline text": "docs/embedded-runtime.md",
        "Sessions": "docs/session-residency.md",
        "Structured output": "docs/request-schemas.md",
        "Strict context": "docs/strict-context.md",
        "Image generation": "docs/image-generation.md",
        "Diarization": "docs/diarization.md",
    },
    "Integrations": {
        "C and C++": "bindings/gen2-ffi/README.md",
        "Node.js": "bindings/gen2-node/README.md",
        "Python": "bindings/gen2-python/README.md",
        "Mobile": "examples/embedded-mobile/README.md",
        "Offline packages": "examples/offline_bundle/README.md",
        "Mobile decisions": "examples/laya-mobile/README.md",
        "Godot": "examples/gen2-village/README.md",
    },
    "Reference": {
        "API stability": "docs/site/stability.md",
        "1.0 contract": "docs/plans/gen2-1.0-api.md",
        "Runtime README": "README.md",
        "Metal preparation": "docs/metal-startup.md",
        "Startup tracing": "docs/startup-tracing.md",
    },
}
for title, source in [("Operations", "docs/operations.md"),
                      ("Device evidence", "docs/plans/matrix-verification.md"),
                      ("Native decoding", "docs/plans/native-draft-and-scheduling.md"),
                      ("Engineering matrix", "docs/plans/engineering-matrix.md")]:
    if (ROOT / source).is_file():
        PAGES["Reference"][title] = source

pages = {source: title for section in PAGES.values() for title, source in section.items()}
examples = ROOT / "examples"
sources = sorted(examples.glob("*.rs")) + [
    examples / "embedded_soak/reload.rs", examples / "gen2-desktop/build.sh",
    examples / "local_voice.py",
]
for path in sources:
    key = path.relative_to(ROOT).as_posix()
    if f"]({path.relative_to(examples)})" not in (examples / "README.md").read_text():
        raise ValueError(f"Missing example in examples/README.md: {key}")
    pages[key] = path.name

assets = {"style.css", "search.js"}
names = {src: src.replace("/", "-").replace(".", "-") + ".html" for src in pages}
names["docs/site/index.md"] = "index.html"
assert len(set(names.values())) == len(names)
md = MarkdownIt("commonmark", {"html": False}).enable("table").enable("strikethrough")


def slug(title):
    return re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")


def render(src):
    text = (ROOT / src).read_text(encoding="utf-8")
    if not src.endswith(".md"):
        return (f'<p><a href="{names["examples/README.md"]}">All examples</a></p>'
                f'<h1>{escape(src)}</h1><pre><code>{escape(text)}</code></pre>', [])
    tokens = md.parse(text)
    headings = []
    seen = set()
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            label = tokens[i+1].content.replace("`", "")
            anchor = slug(label)
            n = 0
            while anchor in seen:
                n += 1
                anchor = f"{slug(label)}-{n}"
            seen.add(anchor)
            token.attrSet("id", anchor)
            if token.tag in ("h2", "h3"):
                headings.append([label, anchor])
        for child in token.children or []:
            if child.type not in ("link_open", "image"):
                continue
            field = "href" if child.type == "link_open" else "src"
            url = urlsplit(child.attrGet(field))
            if url.scheme or url.netloc:
                if child.type == "image":
                    child.type, child.content = "text", child.content
                continue
            target = (ROOT / src).parent / unquote(url.path) if url.path else ROOT / src
            target = target.resolve()
            if target.is_dir() and (target / "README.md").exists():
                target /= "README.md"
            key = target.relative_to(ROOT).as_posix()
            suffix = "#" + url.fragment if url.fragment else ""
            if child.type == "image":
                if target.is_file() and target.suffix in {".png", ".jpg", ".webp"}:
                    asset = key.replace("/", "-")
                    shutil.copyfile(target, OUT / asset)
                    assets.add(asset)
                    child.attrSet(field, asset)
                else:
                    child.type = "text"
                continue
            if key in names:
                child.attrSet(field, names[key] + suffix)
            elif src.startswith("docs/site/") or src == "examples/README.md":
                raise ValueError(f"Undocumented target in {src}: {key}")
            elif target.exists():
                kind = "tree" if target.is_dir() else "blob"
                child.attrSet(field, f"https://github.com/saberra-ai/gen2/{kind}/main/{quote(key)}{suffix}")
            else:
                raise ValueError(f"Missing source in {src}: {key}")
    return md.renderer.render(tokens, md.options, {}), headings


def page(src, title, body):
    links = []
    for section, items in PAGES.items():
        links.append(f"<h2>{section}</h2>")
        for label, path in items.items():
            here = ' aria-current="page"' if src == path else ""
            links.append(f'<a href="{names[path]}"{here}>{escape(label)}</a>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · Gen2</title><link rel="stylesheet" href="style.css">
<script src="search.js" defer></script></head>
<body><a class="skip" href="#content">Skip to content</a>
<header><a href="index.html"><b>Gen2</b> Documentation</a>
<div><input type="search" aria-label="Search pages and headings" placeholder="Search pages and headings">
<div id="results" aria-live="polite"></div></div></header>
<div class="layout"><nav aria-label="Documentation">{''.join(links)}</nav>
<main id="content">{body}<footer><a href="#content">Back to top</a> · Gen2 offline documentation</footer></main></div></body></html>"""


class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, attrs["id"]
            self.ids.add(attrs["id"])
        for name in ("href", "src"):
            if name in attrs:
                url = urlsplit(attrs[name])
                if url.scheme or url.netloc:
                    assert tag == "a", "Remote resource would break offline reading"
                else:
                    self.links.append(url)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE / "style.css", OUT / "style.css")
    search = []
    checks = {}
    for src, title in pages.items():
        body, headings = render(src)
        name = names[src]
        search.append([title, name])
        search.extend([title + " · " + label, name + "#" + anchor] for label, anchor in headings)
        path = OUT / name
        path.write_text(page(src, title, body), encoding="utf-8")
        checks[name] = Check()
        checks[name].feed(path.read_text(encoding="utf-8"))
    script = (SOURCE / "search.js").read_text()
    (OUT / "search.js").write_text("const pages = " + json.dumps(search) + ";\n" + script)
    for name, check in checks.items():
        for link in check.links:
            target = link.path or name
            assert target in checks or target in assets, (name, target)
            assert (OUT / target).is_file()
            if link.fragment:
                assert unquote(link.fragment) in checks[target].ids, (name, target, link.fragment)
    with zipfile.ZipFile(OUT.with_suffix(".zip"), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(set(checks) | assets):
            archive.write(OUT / name, name)
    print(f"Verified {len(checks)} pages and {sum(len(c.links) for c in checks.values())} local links.")
    print(OUT / "index.html")


if __name__ == "__main__":
    build()
