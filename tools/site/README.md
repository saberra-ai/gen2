# Build the offline handbook

Install Python 3.10 or newer and the pinned Markdown parser. Run these commands from the repository root.

```sh
python3 -m pip install -r tools/site/requirements.txt
python3 tools/site/build.py
```

Open `target/offline-docs/index.html` in a browser. Extract `target/offline-docs.zip` to move the site to another machine. No server, web fonts, or network requests are required for local pages. The search field matches page and section titles.

The build checks page links, fragment targets, local assets, and the Rust example index. Add each new top-level Rust example to [examples/README.md](../../examples/README.md). Register new guides in `PAGES` in [build.py](build.py). A link to a repository file outside this collection points to GitHub and carries an external link marker.
