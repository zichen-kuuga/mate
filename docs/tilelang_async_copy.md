# TileLang MUSA asynchronous copy groups

Use the explicit group API for global-to-shared LDLMS copies:

```python
T.copy(left, left_shared, force_async_copy=True)
T.async_copy_commit_group(0)
T.copy(right, right_shared, force_async_copy=True)
T.async_copy_commit_group(1)

T.async_copy_wait_group(0)
# Publish or consume left_shared.
T.async_copy_wait_group(1)
# Publish or consume right_shared.
```

Group IDs must be nonnegative compile-time integers. Assign each outstanding
copy region a distinct ID and document what it owns. Finish its wait before
publishing the destination as ready or consuming it. Drain the previous use
before reusing the same ID. Keep the consumer-to-producer buffer release as
well: copy completion alone does not make overwriting a shared buffer safe.

The old `T.ptx_wait_group(N)` uses FIFO semantics: `N` is the number of groups
allowed to remain incomplete. It is not a logical ID. A FIFO `wait_group(0)`
after several commits must become waits for every outstanding explicit group.
A FIFO `wait_group(1)` waits for earlier groups while allowing the latest group
to remain in flight. For example, after committing A, B, C as IDs 0, 1, 2:

| Old FIFO wait | Equivalent explicit waits |
| --- | --- |
| `T.ptx_wait_group(0)` | Wait for IDs 0, 1, and 2 |
| `T.ptx_wait_group(1)` | Wait for IDs 0 and 1; ID 2 may remain in flight |

Audit branches, loop backedges, and empty iterations when translating these calls.

Use `T.async_copy_commit_group(id)` and `T.async_copy_wait_group(id)` instead of
the fixed `ldlms_crossbb_commit_0/1` and `ldlms_crossbb_wait_0/1` aliases. Their
IDs and placement stay the same when only replacing an alias.

TME/TMA completion uses the barrier supplied to the copy. Do not add an LDLMS
commit/wait to a path that contains only TME/TMA operations. SQMMA and other
asynchronous engines retain their own completion and buffer-lifetime rules.
In particular, `T.warpgroup_commit_batch()` / `T.warpgroup_wait(N)` are not
LDLMS group-ID operations and must not be renamed as part of this migration.

Validate generated code and numerical results on the target architecture.
PH1/mp_31 uses the cross-basic-block group builtins; other targets may select
different template paths. Run the exact precompile matrix before correctness
and performance measurements, including conditionals, tails, and repeated tasks.
