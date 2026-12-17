# Auto-Reflected Lessons (environment)

- [n=12] Use deterministic retries and repository-configured PyPI mirror/proxy bypass for transient download errors rather than mutating pinned dependencies.
- [n=6] Runtime dependencies still fail after three environment repairs | Environment install completed but the real framework/method import smoke test failed: Traceback (most recent call last): File "<string>", line 1, in <m...
- [n=5] Runtime dependencies still fail after three environment repairs | ValueError: official probe failed: Traceback (most recent call last): File "<string>", line 21, in <module> File "<path>
- [n=4] Keep method virtual environments inside the configured repository-local `runtime/method-envs/` path; avoid external `.venv` symlinks.
- [n=2] Include `pyyaml` explicitly in isolated method `pyproject.toml` dependencies whenever EasyTSAD config/adapter imports require `yaml`.
- [n=2] Verify real framework + method imports inside the isolated `.venv` before finishing `RESEARCH`/`IMPLEMENT` to catch missing transitive packages early.
