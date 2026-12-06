# Persistence and annotation contracts

SQLite runs with WAL, foreign keys and a 30-second busy timeout. Each read opens and closes a connection. Reservations and writes use `BEGIN IMMEDIATE` to serialize decisions across browser sessions/processes. `Store.path` is an absolute filesystem path.

- `project(project_id, config_json, created_at)` stores the validated YAML definition. Definitions become immutable once items exist; change project ID for a new labeling/prompt experiment.
- `item(id, project_id, text, text_hash, external_id, gold_json, condition, created_at)` deduplicates exact texts per project. Gold labels are never returned by the annotation queue or hint API.
- `assignment(id, item_id, annotator, assigned_at, completed_at)` reserves at most two distinct names through the transactional API. Resume returns the user's pending reservation. `release_assignment(item_id, annotator)` releases only pending work.
- `annotation(id, item_id, annotator, label_json, source, created_at, duration_seconds, hint_shown, hint_accepted, model_id, prompt_version, uncertainty, hint_snapshot_json, alternatives_json)` stores immutable human and model labels. `alternatives_json` holds the other ranked topics of a classification suggestion (best first); the stored label is still the single main topic, so hint acceptance means exact equality with it. Older databases get this column on open. A partial unique index permits one model suggestion per item. Source is `human` or `model`. New predictions store the model identifier requested through the HTTP API and the project prompt version. Historical annotations retain their original provenance, which may take the form `repository@resolved_revision`.
- `adjudication(item_id, arbitrator, label_json, created_at)` stores a separate final decision, preserving both disagreeing originals. Decisions are immutable.
- `project_label(project_id, label, name, created_by, created_at)` holds labels that annotators or arbitrators added to a project with `allow_custom_labels: true`. `get_project` appends them to the YAML labels and captions, so validation, prompts, reports and exports treat them like the original labels; the stored YAML definition does not change.
- `model_cache(cache_key, payload_json, created_at)` stores validated predictions. The key is the SHA-256 digest of canonical JSON containing the prompt implementation version, current annotation project definition, requested HTTP model identifier, API base URL, JSON mode, prompt variant, full messages (including the input text), temperature and effective output-token limit. A cache hit is validated against the current label schema. A provider can change weights behind the same model alias. For reproducible measurements, use a versioned model identifier where available and a fresh evaluation database.

`condition` is assigned once at import: `with_hint` normally or balanced, seeded groups with `--experiment`. Use a fresh project with 200 unique items for exactly 100/100. Model labels may be computed for both groups, but `get_hint` always returns `None` for `without_hint` and saving `hint_shown=True` for that group is rejected.

Names are pseudonyms, not authentication. The educational app's administration/report/export pages should be used by the coordinator; do not expose the instance to untrusted users. Roles/access control would be needed for a multi-tenant production deployment. Annotation counts are not a substitute for actual human participation.

## NER

Labels written `GROUP.type` (`ORG.company`) form a two-level schema: every label of such a project must have this form, and `group_names` captions the groups. The model first finds names by group with the ordinary NER prompt, then a second request picks the detailed type of each name from its group's types; a skipped name or a type from another group falls back to `GROUP.other`. Reports add group-level metrics (labels reduced to their group), and `export --groups` writes groups instead of detailed types.

Offsets are zero-based Python Unicode character offsets, with an exclusive end. Entities must not overlap, must have known types, and cannot start/end in whitespace. Word/punctuation tokenization uses `\w+|[^\w\s]`; tokens split at entity boundaries. Pairwise BIO kappa uses the union of both labelers' boundaries for identical tokenization. Exact typed span F1 is also reported, since `O` tokens can inflate token agreement. Both-empty entity sets have undefined F1 (`null`), plus an exact-item agreement metric.

CoNLL exports two columns (`token`, `BIO`) separated by tabs, blank lines between items, and JSON comments with original text, annotator/source and token offsets. Offsets preserve substring boundaries and original whitespace even when standard two-column CoNLL readers ignore the comments. All-policy exports keep each annotator/model in separate blocks.

## Metrics and exports

Cohen's kappa is computed only over paired observations. Missing labels are never treated as a class. Degenerate single-label marginals return `null` with a reason, not a fabricated zero or NaN. Human/human reports contain each annotator pair and explicitly pooled observations; human/model reports compare each human annotation with that item's model prediction, including hidden predictions. Gold quality is separate.

Hint acceptance is exact equality with the model snapshot among submissions where the hint was actually displayed; no-hint submissions are excluded from the denominator. Timing is elapsed annotation-screen time and may include idle time; reports flag incomplete 100/100 experiments and assigned-with-hint items submitted without a hint.

Default export contains only two-human exact consensus or explicit adjudication. Items without a final decision are omitted from consensus exports. Raw `--policy all` exports contain existing annotation and adjudication records, including individual answers to unresolved items. JSONL preserves nested payloads; CSV and Parquet serialize nested label/annotator fields as JSON strings. No gold labels are included in exported training labels.
