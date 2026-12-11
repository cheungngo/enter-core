# `enter-core` v0.3.0

Audited, fail-closed statistical, evidence-type, and governance kernel shared by `cgr-enter` and `enter-twas`.

## Installation

Until `enter-core` is published to PyPI with Trusted Publishing, install directly from GitHub:

```bash
pip install "git+https://github.com/cheungngo/enter-core@v0.3.0"
# Optional extras:
pip install "enter-core[all] @ git+https://github.com/cheungngo/enter-core@v0.3.0"
```

## Ecosystem Compatibility

| `enter-core` | `cgr-enter` | `enter-twas` | Shared Guarantees |
|---|---|---|---|
| `0.3.0` | `>=5.1.0` | `>=1.4.0` | `BAR_INCREMENT = 0`, ADR-002 log-space ACAT, ADR-003 L1000, ADR-005 quarantine |

## CLI

```bash
enter lint src/
enter claims validate
enter claims table --format latex
enter verify --config caches.yaml --data-root /path/to/data --lock lock.json
```
