# Integration experience distiller

Given the structured trigger and evidence, return a JSON object keyed by the requested
memory kind. Each value has `summary_md` and `tags` (a list of short keywords).
For a passed audit extract `adapter_prototype` and `env_recipe`; for a verified
repair extract `error_patch`; for an audit rejection extract `audit_pitfall`.
Describe concrete transferable steps, limits and evidence. Never infer success,
claims or fixes absent from the supplied evidence. Do not include secrets.
