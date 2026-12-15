# Give each share bundle its own run folder

- Used `CYBEROGRE_RUN` to select the bundle at `build/<run>/`, with `build/unnamed/` as the default. The builder and chat launcher share the same destination. Existing bundles stay in place, including the previous flat bundle format.
- Serialized packaging with the run's export and training operations using its existing lock, and retained staging before publishing a completed bundle.
- Compilation, all 42 unit tests, and Git whitespace checks passed. Synthetic CLI tests built two named bundles and an unnamed one alongside a flat bundle. A launcher test verified that another run's bundle does not suppress packaging. No live model was copied.
