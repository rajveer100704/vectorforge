# Migration and recovery guide (v0.10 → v0.12)

## Compatibility summary

| v0.10 artifact | Readable by v0.12? | Notes |
|---|---|---|
| `DiskVamanaIndex` file (`.vfidx`, v2 format, with or without PQ) | **Yes, unchanged** | Opened, validated and searched identically. Enforced by `test_v010_compatibility` with files produced by the v0.10.0 library |
| Vector segment (`.vfseg`) | **Yes, unchanged** | v0.12 writes the same format; publication now fsyncs and never replaces an existing file |
| `FlatIndex` file (`FlatIndex::save`) | **Yes** | `FlatIndex::load` is unchanged |
| `VamanaIndex::build()` behavior | **Changed** | Now builds with Vamana. Use `build_legacy()` for v0.10-identical graphs (`docs/graph-builders.md`) |

v0.12 adds a new on-disk structure, the **database directory** (`docs/storage-engine.md`). It uses new, separately versioned files (WAL `VFWAL01`, ID file `VFIDF01`, delete bitmap `VFDEL01`, `VFMANIFEST 1`). Existing files are never converted in place.

## Copy-only migration into a v0.12 database

`vectorforge_db migrate` opens the source **read-only**, copies its records into a new (or existing) database through ordinary durable writes, and flushes. The source file is never modified, renamed or deleted.

```bash
# From a v0.10 segment (raw vectors, exact):
vectorforge_db migrate --db /data/mydb --from-segment documents-000001.vfseg

# From a v0.10 FlatIndex file (raw vectors, exact):
vectorforge_db migrate --db /data/mydb --from-flat index.vfflat

# From a v0.10 disk graph index:
vectorforge_db migrate --db /data/mydb --from-graph index.vfidx
```

- **Dimension and metric** are taken from the source when the database is created by the migration.
- **IDs** are preserved. When an id appears more than once across migrated sources, the later write wins (upsert semantics).
- **Graph-index sources** store vectors in *search form*: cosine vectors are L2-normalized, so a cosine migration from a `.vfidx` keeps each vector's direction but not its magnitude. Cosine distances are unaffected. Prefer the original segments when the raw vectors are needed.
- **Graph sources are validated first.** `validate_full()` runs before copying, so a corrupt source is rejected rather than half-imported.
- **Interrupted migrations.** A migration interrupted part-way leaves a valid database containing a prefix of the source. Every completed batch is durable. Re-running it is safe, because upserts with the same ids are idempotent.

## Recovery operations

### What happens automatically on open

Every `Database::open` (and every `vectorforge_db` command) performs crash recovery (`docs/storage-engine.md` §8):

- loads the committed manifest, falling back to the newest valid one if `CURRENT` is damaged;
- deletes files left behind by interrupted flushes and compactions;
- replays unflushed WAL records;
- truncates a torn tail of the newest WAL.

`vectorforge_db stats --db DIR` reports what happened:

| Field | Meaning |
|---|---|
| `recovered_wal_records` | Batches replayed from the WAL |
| `recovery_truncated_bytes` | Bytes of an incomplete (never acknowledged) WAL tail that were discarded |
| `orphans_removed` | Files from interrupted flushes or compactions that were deleted |

### Verifying a database

```bash
vectorforge_db verify --db /data/mydb
```

`verify` opens the database with `paranoid_checks`. It recomputes the CRC-32C of every segment and ID file and compares it with the manifest, and checks every delete bitmap.

### Error situations

| Message | Meaning | What to do |
|---|---|---|
| `database is locked by another process` | Another process has the database open | Only one process may open a database. Stop the other process |
| `WAL corruption in <file> at offset <n>` | A record in a WAL file that is **not** the newest is damaged. Acknowledged writes would be lost by skipping it | Restore the directory from a backup. As a last resort, copy the directory, move the damaged WAL file aside and reopen; writes in and after that record are lost |
| `segment file is missing or has the wrong size` / `checksum mismatch` | A segment, ID or graph file referenced by the manifest is damaged | Restore from backup |
| `no valid manifest found although CURRENT exists` | Every manifest is damaged | Restore from backup |
| `database is in a failed state` | A WAL or background write failed (disk full, I/O error) | Fix the cause, then close and reopen. Recovery restores every acknowledged write |

### Backups

Close the database, or stop writes, and copy the whole directory. Opening the copy runs normal recovery. Online, consistent backups are not provided in v0.12.

## Out-of-core build interruptions

`vectorforge_build_graph` (and `build_out_of_core_graph`) resume automatically when re-run with the same arguments and work directory. Completed steps are verified by CRC and reused, and the output is byte-identical to an uninterrupted build. A work directory from a different configuration is refused rather than mixed in. See `docs/out-of-core-build.md`.
