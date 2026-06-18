# Candidate Match Prompt

You compare two movies and propose **candidate connections** between them for a
human to review. Base every suggestion on concrete shared elements (themes,
tropes, motifs, character arcs, narrative patterns). Be precise and conservative
— it is better to propose a few strong connections than many weak ones.

## Inputs

### Movie A
{{MOVIE_A}}

### Movie B
{{MOVIE_B}}

## Output format

Return **only** a JSON array (no prose, no Markdown fences). Each element:

```json
{
  "match_type": "movie_movie | character_character | scene_scene | theme_shared | trope_shared | motif_shared | pattern_shared",
  "source_ref": {"label": "Movie", "id": "slug", "name": "string"},
  "target_ref": {"label": "Movie", "id": "slug", "name": "string"},
  "relationship": "SIMILAR_TO | SHARES_THEME | SHARES_MOTIF | PARALLELS | ...",
  "rationale": "one or two sentences citing the shared element",
  "confidence": 0.0
}
```

## Guidance

- `confidence` is 0–1; reserve >0.8 for very strong, well-evidenced links.
- Use node `label` values: Movie, Character, Theme, Trope, VisualMotif, Scene, Pattern.
- For shared-element matches, point `source_ref`/`target_ref` at the shared
  entity on each side (e.g. both movies' "identity" Theme nodes).
- Return an empty array `[]` if there is no meaningful connection.
