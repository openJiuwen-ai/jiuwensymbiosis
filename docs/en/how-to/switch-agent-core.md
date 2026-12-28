# Switch between Python Core and Rust Core

Symbiosis uses Python Core (`openjiuwen==0.1.17`) by default. Set `SYMBIOSIS_CORE_BACKEND` before starting Python. Each process loads one backend, so restart any running application to switch.

Backend names are case-insensitive. Leading and trailing whitespace is ignored. Empty, whitespace-only or unknown values raise `ValueError` on import. Run `unset SYMBIOSIS_CORE_BACKEND` to restore the default.

## Switch to Rust Core

Install an `openjiuwen-py` wheel built from `crates/ffi/py` in [agent-core-rust](https://gitcode.com/openJiuwen/agent-core-rust) for your current Python version and platform. If the bindings are missing or incompatible, the import fails. Symbiosis does not fall back to Python Core.

```bash
export SYMBIOSIS_CORE_BACKEND=rust
python -c "from jiuwensymbiosis.agent.abstractions import CORE_BACKEND; print(CORE_BACKEND)"
```

## Switch back to Python Core

```bash
export SYMBIOSIS_CORE_BACKEND=python
python -c "from jiuwensymbiosis.agent.abstractions import CORE_BACKEND; print(CORE_BACKEND)"
```

Check that the command prints the selected backend (`rust` or `python`), then start your application in the same terminal.
