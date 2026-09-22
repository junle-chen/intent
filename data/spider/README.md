# Spider databases

The database evaluator expects the Spider SQLite files under:

```text
data/spider/databases/<db_id>/<database-file>.sqlite
```

Use the database download linked in the **Setting Up** section of the
[Spider test-suite evaluation repository](https://github.com/taoyds/test-suite-sql-eval#setting-up).
Extract its database directories into `data/spider/databases/`, preserving all
SQLite variants. Cloning the evaluator source alone is not sufficient.

Keep the complete database directories from that download, including the
additional SQLite variants used by the test-suite evaluator. Do not replace
them with a single database file per task or regenerate their contents.

The database files are local evaluation assets and are intentionally ignored by
Git. The evaluator selects the database directory from each sample's `db_id`.
