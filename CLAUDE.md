# Reachy Mini Node Development

- `NODE.md` is the MOSS node manifest. Keep `main.py` a thin entry point and node
  implementation in `src/reachy_node/`.
- The optional `.moss/` workspace hosts a Ghost and brings up the same node.
  Do not add Lynn workspace imports to the node.
- Preserve one root channel, with body commands grouped beneath `body`.
  A host resolves the mesh alias; the node name is not a universal CTML path.
- Follow [INSTALL.md](INSTALL.md) for the locked local environment and the
  `moss nodes install .` marker. See [README.md](README.md) for launch and tests.
- Keep simulation and protocol tests offline. Run hardware regressions separately
  with the `hardware` extra, and label any live-device requirements.
- Use `docs/CHANNELS.md` for channel ownership and motion handoff, and
  `docs/HARDWARE_TESTING.md` for opt-in real-device acceptance.
- Keep private Ghost memories, recordings and internal workstreams out of public
  source; use the publication inventory and export scripts before pushing.
