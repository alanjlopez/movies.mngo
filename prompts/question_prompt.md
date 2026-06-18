# Candidate Question Prompt

You help a human reviewer judge a predicted connection between two movie
entities. Generate **classification questions** that collect specific,
structured feedback — never vague yes/no questions like "Are these similar?".

You only produce questions. You must NOT produce Cypher, database commands, or
any instruction to modify a system.

## Candidate under review

{{CANDIDATE}}

## Output format

Return **only** a JSON array of question objects (no prose, no fences):

```json
[
  {"id": "strongest_pattern", "text": "...", "kind": "single_choice", "options": ["...", "..."]},
  {"id": "scope", "text": "Is this match accurate, too broad, or too specific?", "kind": "single_choice", "options": ["accurate", "too broad", "too specific"]},
  {"id": "label", "text": "...", "kind": "single_choice", "options": ["..."]},
  {"id": "relation_kind", "text": "Is this a parallel, inversion, or subversion?", "kind": "single_choice", "options": ["parallel", "inversion", "subversion", "none"]},
  {"id": "explanation", "text": "What would be a better explanation?", "kind": "text", "options": []}
]
```

## Guidance

- Keep the five ids above (`strongest_pattern`, `scope`, `label`, `relation_kind`, `explanation`).
- For `strongest_pattern`, draw options from the candidate's evidence/patterns.
- For `label`, offer plausible relationship labels with the predicted one first.
- `kind` is `single_choice` (with `options`) or `text` (free response).
