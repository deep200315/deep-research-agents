# Publishing this repository

Run this once, right before the repository is published, and only then. It rewrites history, so
every commit hash from `55ac0b3` on changes; nothing has been pushed, so nobody else holds the old
hashes.

## Why

RBI's Disclaimer forbids copies of its pages. Until commit `92b0538`, the question file
`data/study/questions/part1.jsonl` quoted RBI passages word for word (first added in `55ac0b3`), and
until `52df689` four test fixtures followed RBI's wording. The current files do not, but history
does. The owner's decision (2026-11-03): remove that text from history at publish time and keep a
backup bundle of the history as it was.

What changes: every past version of `part1.jsonl` that quotes an RBI passage becomes the current
version (passages located by paraphrase, section, URL, offsets and sha256), and every past version of
the four fixtures gets the rewording of `52df689`. Nothing else changes. Old commit hashes are kept
in `publishing/commit-map.txt`, so the `git.commit` recorded in each `results/*/*/manifest.json`
(written before the rewrite) can still be looked up.

## Steps

Run from the repository root (`06-deep-research-agents/`), with `data/corpus/` fetched (step 5
reads the RBI texts locally) and `../00-runlog/` next to it (for `make check`).

1. Start clean and checked:

   ```bash
   git status --porcelain
   ```

   ```bash
   make check
   ```

   The first prints nothing; the second passes.

2. Back up the whole history, outside the repository, and check the bundle:

   ```bash
   git bundle create ../06-deep-research-agents-before-rbi-rewrite.bundle --all
   ```

   ```bash
   git bundle verify ../06-deep-research-agents-before-rbi-rewrite.bundle
   ```

   Keep this file private: it still holds the RBI text. To restore,
   `git clone ../06-deep-research-agents-before-rbi-rewrite.bundle restored`.

3. Write the rewrite spec, outside the repository (it holds the old text being removed):

   ```bash
   uv run python publishing/rewrite_rbi_history.py prepare --spec ../dra-rbi-rewrite-spec.json
   ```

4. Rewrite history with git-filter-repo 2.47.0 (run through `uvx`; nothing is installed globally).
   `--force` is needed because this is not a fresh clone; step 2 is the safety net.

   ```bash
   DRA_REWRITE_SPEC=../dra-rbi-rewrite-spec.json uvx --from git-filter-repo==2.47.0 git-filter-repo --force --file-info-callback publishing/file_info_callback.body
   ```

5. Verify: every blob in the new history is scanned for runs of 12 words that also occur in the local
   RBI texts. It fails on any run outside the allowed places (document titles in
   `data/corpus/manifest.jsonl` and `data/sources.yaml`; our own questions and gold answers in
   `part1.jsonl` and the study reports, which repeat some titles and phrasing until the next
   question-set version rephrases them) and on any version of `part1.jsonl` that quotes an RBI
   passage.

   ```bash
   uv run python publishing/rewrite_rbi_history.py verify
   ```

6. Record the old-to-new hash map and commit it:

   ```bash
   cp .git/filter-repo/commit-map publishing/commit-map.txt
   ```

   ```bash
   git add publishing/commit-map.txt && git commit -m "Map pre-publication commit hashes to the rewritten ones"
   ```

7. Check the result, then delete the spec:

   ```bash
   make check
   ```

   ```bash
   uv run dra study check
   ```

   ```bash
   rm ../dra-rbi-rewrite-spec.json
   ```

Only after all of this passes, add the remote and push. The bundle from step 2 stays private.

## Tested

The procedure ran end to end on a throwaway clone on 2026-11-03 (see the README's publishing
note); the real repository's history is untouched until the owner runs it.
