# Finalize and publish APMK v0.1.0-alpha

The overlay adds the agreed MIT license, updates citation/release metadata, and provides a pre-publication gate. It also includes a helper that modifies the existing README in place without replacing its full project content. Apply it only to the fresh public copy (`~/APMK-public-v0.1.0-alpha`), never to the original working repository unless you explicitly intend to change it too.

## 1. Apply the finalization overlay

```bash
PUBLIC="$HOME/APMK-public-v0.1.0-alpha"
STAGE="$(mktemp -d)"
unzip "$ZIP_PATH" -d "$STAGE"
rsync -av "$STAGE/APMK_MIT_FINALIZATION/" "$PUBLIC/"
rm -f "$PUBLIC/LICENSE_PENDING.md"
cd "$PUBLIC"
uv run python scripts/apply_mit_metadata.py .
```

Set `ZIP_PATH` to the downloaded archive before running these commands.

## 2. Run the publication gate

```bash
uv run python scripts/pre_publish_check.py .
```

It verifies the public copy has a fresh, empty Git history; branch `main`; author name `Isomorfismo`; a GitHub `users.noreply.github.com` author email; MIT license metadata; required source files; correct ignore rules; a passing privacy audit; and passing tests. It does **not** commit, tag, create a remote, or push.

## 3. Rebuild checksums and inspect the staged release

```bash
find . -type f -not -path './.git/*' -not -name 'SHA256SUMS.txt' -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS.txt

git add -A
git diff --cached --check
git status --short
git diff --cached --stat

# This must print nothing.
git diff --cached --name-only | grep -E '(^results/|^results\.zip$|^data_cache/|(^|/)(environment|machine_info|system_info|hardware_inventory)' && {
  echo 'STOP: private/local artifact staged'; exit 1;
} || true
```

Review `git status` and `git diff --cached --stat`. Do not stage raw `results/`, `results.zip`, local environment snapshots, credentials or machine-specific files.

## 4. Create the one-commit public history

```bash
git commit -m "APMK v0.1.0-alpha: initial public release"

# Confirm the author metadata is public-safe (the email must be GitHub noreply).
git show -s --format='commit: %h%nsubject: %s%nauthor: %an <%ae>' HEAD

test "$(git rev-list --count HEAD)" = "1"
git tag -a v0.1.0-alpha -m "APMK v0.1.0-alpha"
git status --short
```

The commit count must be exactly one. The working tree should be clean.

## 5. Create the empty GitHub repository

On GitHub, create a **public** repository named `APMK` under `Isomorfismo`. Do not initialize it with a README, `.gitignore`, or license: those files are already in this local release. Avoid adding any private email to the repository description, commits, release notes or profile metadata.

Then, in the public copy:

```bash
git remote add origin https://github.com/Isomorfismo/APMK.git

git remote -v
git ls-remote --heads origin
```

Confirm the URL is exactly the intended repository and that `git ls-remote --heads origin` returns no branch refs (an empty new repository). If the remote already has commits or is not empty, stop; do not force-push or overwrite it.

Push the branch and tag:

```bash
git push -u origin main
git push origin v0.1.0-alpha
```

Verify:

```bash
git ls-remote --heads origin
git ls-remote --tags origin
```

## 6. Create the GitHub Release

On the repository's **Releases** page, draft a release using the existing tag `v0.1.0-alpha`, title it `APMK v0.1.0-alpha`, mark it as a **pre-release**, and paste `GITHUB_RELEASE_NOTES.md` as the release description. The repository should display the MIT license after GitHub processes the root `LICENSE` file.

## Safety boundaries

- Keep the original working repository and its old local Git history untouched.
- Do not push the original repository's branches, tags, or history.
- Do not upload raw benchmark manifests, execution logs, `results.zip`, data caches, hardware inventories, or environment snapshots.
- A passing privacy check does not replace a manual review of the staged diff and GitHub author metadata.
