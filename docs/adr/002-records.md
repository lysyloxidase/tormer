# ADR-002: records, dataclasses where the shape is fixed and dicts where the data travel

- **Status:** accepted, 16 December 2026
- **Roadmap item:** 0.4c

## Context

Every record in TORmer was an `Obj`: a dict whose entries can be read with a dot, where a missing entry reads as
None. mypy cannot check its fields, so a misspelt field name passes every check and reads as None.

## Decision

1. **Records with a fixed set of fields become slotted dataclasses.** These are the knowledge base's entities,
   passages and references (`Entity`, `Chunk`, `Ref`) and the graph's edges (`Edge`), followed by the graph's search
   states and routes, the entity mentions in a question and the search records and hits. A misspelt field is then an
   error, both for mypy and at run time.
2. **Logical forms, answer plans and answers stay dicts.** Three things depend on them being dicts:
   - they are written to JSON (`test.json`, the web page). The data generator picks the held-out questions by hashing
     a logical form's JSON, so the keys and their order must stay exactly as they are;
   - they are copied with changes (`Obj(lf, filter=0)`);
   - their optional fields read as None when absent.

   They will get typed subclasses of `Obj` (`LogicalForm`, `Plan`, `Answer`) that declare their fields for mypy and
   change nothing at run time.

## Consequences

- The outputs stay identical. `tools/make_reference.py` checks this, together with the files that the data generator
  writes.
- The fixed records no longer have dict methods. `base.check` now reads fields with `getattr`, and one check script
  that read `entity.get('pl')` now reads `entity.pl`.
- Part 2 also made the data generator's sentences a dataclass; they were read both with a dot and as a dict
  (`S['items']`). The fields that the engine adds later, to a search record (`ents`) and to a search hit (`overlap`,
  `graph`, `final`), are declared with defaults.
- Part 3 made the parser's reading (`Reading`), the check of a sentence (`Check`) and the parts of a plan
  (`NetEffect`, `Outcome`) dataclasses, since their shape is fixed too. `LogicalForm`, `Plan` and `Answer` declare
  their fields. `Plan` is a subclass of `LogicalForm`, because a plan carries the fields of its logical form and the
  realizer writes both the same way.
- A declared field has the type of its value when it is set; a field that is not set still reads as None, as with
  the optional keys of a TypedDict. So mypy checks the names and the types of the fields, but not whether a field is
  set for a given intent.
- `Obj` defines its attribute access only when mypy is not running (`if not TYPE_CHECKING`). At run time nothing
  changes; for mypy, a field that a class does not declare is an error. Before, every name was accepted.

## Alternatives considered

- **Dataclasses everywhere:** rejected. This would need a JSON conversion that reproduces the key order and leaves out
  absent fields. Unless that conversion were exact, it would change which questions are held out.
- **TypedDict:** rejected. It types the keys of a dict but does not allow reading them with a dot, which the whole code
  base does.
