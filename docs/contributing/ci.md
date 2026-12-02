# Continuous integration

CI is defined in `.github/workflows/tests.yml` and has two jobs.

| Job | When | Where | What |
|---|---|---|---|
| `unit` | every push and pull request | GitHub-hosted `ubuntu-latest` | `pytest -m "not e2e"`: unit and integration tests, about 1 minute |
| `e2e-smoke` | nightly (07:00 UTC) and on demand | self-hosted GPU runner | real backend + worker + containers run `config_noop_celeba` end to end |

`unit` needs no setup: GitHub runs it for free on its own machines. Tests that
need a GPU, Docker GPU access or torch skip themselves there.

`e2e-smoke` needs a machine of ours registered as a self-hosted runner. It is
not run on every push because one run takes about an hour and a GPU.

## Known bugs as strict xfails

Some integration tests describe bugs that are not fixed yet and are marked
`@pytest.mark.xfail(strict=True, reason=...)`. They pass CI while the bug
exists. When someone fixes the bug, the test passes, `strict=True` turns that
into a failure, and the fix should delete the marker in the same change.
`pytest -rx` lists them.

## Registering the self-hosted runner (simurgh)

You need admin rights on `landseer-project/Landseer` for steps 1 and 4.

1. On GitHub: **Settings → Actions → Runners → New self-hosted runner**, choose
   Linux / x64. Keep the page open: it shows the download commands and a
   one-time registration token.

2. On simurgh, as the account that should run CI jobs (it needs to be in the
   `docker` group and have `uv` on its `PATH`):

   ```bash
   mkdir -p ~/actions-runner && cd ~/actions-runner
   # download and unpack the runner tarball with the exact commands from the GitHub page, then:
   ./config.sh --url https://github.com/landseer-project/Landseer \
       --token <TOKEN-FROM-THE-PAGE> --name simurgh-ci --labels landseer-gpu --work _work
   ```

   The `landseer-gpu` label is what `runs-on: [self-hosted, linux, landseer-gpu]`
   matches.

3. Keep it running. With sudo, install it as a service so it survives reboots:

   ```bash
   sudo ./svc.sh install && sudo ./svc.sh start
   ```

   Without sudo, run it in tmux instead: `tmux new -d -s gh-runner ./run.sh`.

4. Add repository settings under **Settings → Secrets and variables → Actions**:

   | Kind | Name | Value |
   |---|---|---|
   | variable | `MINIO_ENDPOINT` | MinIO address reachable from the runner, for example `localhost:9000` on simurgh |
   | variable | `MINIO_CI_BUCKET` | `landseer-ci` (any bucket except `landseer-artifacts`; the test refuses the production bucket) |
   | variable | `LANDSEER_E2E_GPU` | GPU index the smoke run may use |
   | variable | `LANDSEER_E2E_DATA_DIR` | optional backend `--data-dir` |
   | variable | `LANDSEER_E2E_WORKER_DATA_PATH` | optional worker `--data-path`, for example the local CelebA copy |
   | secret | `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | credentials of a MinIO user limited to the CI bucket |

5. Trigger a first run: **Actions → Tests → Run workflow**, keep "Run the e2e
   smoke pipeline" ticked.

## Before you register: things to decide

- **The repository is public.** A self-hosted runner executes whatever a
  workflow tells it to. `e2e-smoke` only runs on the nightly schedule and on
  manual dispatch, never for pull requests, so fork PRs cannot reach the
  runner through this workflow. Keep it that way, and under **Settings →
  Actions → General** require approval to run workflows for outside
  contributors. Use a dedicated low-privilege account for the runner if you
  can.
- **GPU sharing.** The smoke run uses one GPU for about an hour. On simurgh
  that competes with the regular workers on GPUs 0 and 1; pick a time when they
  are idle or agree on a GPU first.
- **MinIO costs.** The production bucket transitions everything under
  `artifacts/` to GCS. Give the CI bucket no tiering rule and an expiry rule
  (for example `mc ilm rule add --expire-days 7 <alias>/landseer-ci`) so CI
  artifacts stay on local disk and disappear on their own.

## Running the suites yourself

```bash
uv sync --group dev
uv run pytest -q -m "not e2e"             # what the unit job runs
LANDSEER_E2E=1 MINIO_BUCKET=landseer-ci uv run pytest -q tests/e2e   # what e2e-smoke runs
```

To make every push wait for CI before merging, add a branch protection rule on
`dev/restructure` that requires the `unit` check.
