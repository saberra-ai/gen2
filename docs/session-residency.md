# Keep hundreds of conversations available

Use a private directory and a separate namespace for each user. History files contain plaintext messages and host keys. Run checkout, save, and prewarming on a worker.

## Set independent limits

1. Set `SessionStoreLimits::max_sessions` to the number of saved histories you allow. A full namespace refuses new keys and keeps existing histories.
2. Bound the number of replayed histories in RAM with `max_hot_sessions`. Set it to zero to disable the cache.
3. Set `Runtime::builder().max_active_sessions(n)` separately to limit native contexts per model.

The example keeps four replayed histories for up to 512 saved conversations. The application gives the selected conversation priority 10. Ordinary checkouts use zero.

```rust
use gen2::session::{SessionStore, SessionStoreError, SessionStoreLimits};
use std::path::Path;

fn save_message(root: &Path, key: &str, text: &str) -> Result<(), SessionStoreError> {
	let limits = SessionStoreLimits {
		max_sessions: 512,
		max_hot_sessions: 4,
		..Default::default()
	};
	let store = SessionStore::open(root, "profile-1", limits)?;
	let mut chat = store.session_with_priority(key, 10)?;
	chat.session_mut().push_user(text);
	chat.save()
}
```

Keep the store open across requests to reuse its RAM cache. Drop each checkout after saving. A second checkout of the same persisted session ID returns `Busy` until the first checkout ends.

## Prepare a likely conversation

When a user highlights an existing thread, call `store.prewarm(key, 10)?` on a worker. The store replays its saved history without opening a model context. A later checkout still verifies the file checksum. Use the same priority on checkout to keep that preference. Equal priorities favor recent access.

When memory is tight, call `store.trim_hot(0)`. Saved histories and active checkouts remain available.

For native snapshots, use [disk preparation](embedded-runtime.md#prepare-a-saved-conversation-on-a-worker). Choose `KvCachePolicy::with_disk` for ordinary storage. On Unix with llama.cpp, `unsafe KvCachePolicy::with_mapped_disk` requires a private directory where every writer replaces files atomically. Never modify or truncate published files in place. On-demand restores charge the full mapping against the cache limit. Background reads remain interruptible.

## Branch or shorten the next turn

Use `session.fork()` to create an independent conversation ID. Full forks share message storage until a write. Reading the fork's event slice materializes its history. Follow the [shared prompt guide](embedded-runtime.md#keep-shared-work-scoped) to reuse verified token prefixes across branches.

Before a turn, call `session.compact_recent(12)` to keep at most twelve active messages. A tool round that crosses the boundary drops out as a unit. Keep a copy of `session.active_ids().to_vec()` before compaction if you need to restore that projection with `session.restore_context(ids)?`. Compaction preserves the event log and the saved history still counts toward `max_snapshot_bytes`.
