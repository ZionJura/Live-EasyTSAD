Integrate `{method}` in `{method_dir}/` and finish its runtime environment.
Use the supplied source and current files. Reuse the existing implementation,
add the EasyTSAD adapter/configuration/wiring, and fix runtime incompatibilities.
For training, validation, fitting, and scoring, report real completed batches,
iterations, or independently completed units using `EasyTSAD.Runtime.Progress.progress_iter`
or `report_progress`. Give the total when known and include the epoch when batch
counts reset. For an external call without a progress API, name the substage before
entering it and report its completion when it returns.
If the adapter chooses its device, expose the actual device as `self.device` or
report it explicitly after selection. Preserve upstream computation and defaults.

Finish your turn when it is ready for full evaluation. The main process runs
the full experiment automatically; do not launch training or smoke runs.
