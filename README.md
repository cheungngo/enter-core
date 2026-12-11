# `enter-core`

`enter-core` (`enter_core`) is the shared, audited, fail-closed statistical, evidence-type, and governance library unifying **cgr_enter** and **Enter-TWAS**.

## Installation

```bash
pip install enter-core              # Core stats only (numpy, scipy)
pip install "enter-core[spatial]"   # + Shapely >= 2.1 Voronoi
pip install "enter-core[governance]"# + PyYAML & jsonschema
pip install "enter-core[all]"       # Full suite
```

## CLI

```bash
enter verify --config caches.yaml --data-root ./data --lock cache.lock.json
enter pin --config caches.yaml --data-root ./data --lock cache.lock.json
enter lint src/
enter claims validate
enter claims table --format latex
```
