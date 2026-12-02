# Airflow and MLflow on a cloud VM

The same `docker-compose.yaml` stack that runs on laptops (Airflow, its Postgres, MLflow) runs on one Compute Engine VM in the team project, so the daily pipeline and the shared experiment tracker don't depend on anyone's laptop being awake. Cloud Composer was ruled out on cost (CLAUDE.md, "Infrastructure"). Everything is in `ops/vm/`.

| | |
|---|---|
| VM | `stoa-ops`, project `stoa-511822`, zone `us-east1-b` (the bucket's region), `e2-standard-4` (4 vCPU, 16 GB), 50 GB disk, Debian 12 |
| Network | No public IP. SSH only from Identity-Aware Proxy (`stoa-allow-iap-ssh`, 35.235.240.0/20); outbound through Cloud NAT (`stoa-router`/`stoa-nat`); the bucket through Private Google Access |
| UIs | Bound to the VM's loopback (`ops/vm/compose.vm.yaml`); reached with an SSH tunnel |
| Repo | `/srv/stoa`, owned by the `stoa` user (uid 50000, the containers' user) |
| Credentials | The `stoa-airflow-dvc` key, as on laptops; the VM itself has no service account |
| MLflow artifacts | `gs://stoa-dvc-data/mlflow-artifacts` (outside DVC's paths); runs and the registry in the VM's Postgres |
| Backups | Postgres (MLflow runs and registry, Airflow history) dumped daily to `gs://stoa-dvc-data/backups/postgres/`, kept 30 days ([Backups](#backups)) |
| Uptime | On demand: starts at 23:40 UTC each day, and whenever someone runs `vm.sh`; stops itself when idle |

## Using it

You need gcloud logged in with your team account (all five of us are project Editors). From the repo root:

```bash
ops/vm/vm.sh tunnel     # starts the VM if needed; Airflow at http://localhost:8080, MLflow at http://localhost:5001
ops/vm/vm.sh status     # VM state, containers, last idle checks
ops/vm/vm.sh ssh        # a shell on the VM (repo at /srv/stoa; `sudo docker compose ...`)
ops/vm/vm.sh deploy     # pull main on the VM and restart the stack
ops/vm/vm.sh train      # deploy main and start stoa_train (add --tune for the Optuna search)
ops/vm/vm.sh stop       # stop now instead of waiting for the idle stop
ops/vm/vm.sh backups    # list the database backups (works while the VM is off)
```

Stop your local stack first or use other ports: the tunnel needs local ports 8080 and 5001.

To log training runs from a laptop to the shared MLflow, keep a tunnel open and leave `MLFLOW_TRACKING_URI` at its default (`http://localhost:5001`, `configs/models.yaml`). Large training jobs are better run on the VM itself (`stoa_train` DAG, or `vm.sh ssh`), so the 7.4-million-row frame doesn't have to come down to a laptop. If a job needs more memory, `ops/vm/vm.sh resize e2-highmem-4` (32 GB) and back to `e2-standard-4` afterwards.

The `e2-standard-4` is slow for training: its vCPUs are shared cores. On the first VM run (13 November), `bias_errors` took about 15 minutes per mitigation (5 folds of 600,000 rows at about 168 s each), about 3 times a laptop, though memory peaked at only 9 of 16 GB. That is fine for the weekly retrain. Before a heavy `stoa_train` or tuning run, resize to a compute-optimised machine, for example `ops/vm/vm.sh resize c3-standard-8` (8 dedicated vCPUs, 32 GB, about $0.40 per hour), and back to `e2-standard-4` afterwards; the machine type persists across stops.

## When it runs and what it costs

- An instance schedule (`stoa-ops-daily-start`) starts the VM at 23:40 UTC (6:40 PM EST, 7:40 PM EDT), 20 minutes before `stoa_pipeline`'s 00:00 UTC run. `stoa_osm_watch` runs at 00:00 UTC on Sundays, so it is covered too.
- `ops/vm/idle-stop.sh` checks every 5 minutes and shuts the VM down after 3 idle checks in a row. Busy means: up under 30 minutes, a DAG run queued or running, or any SSH connection (which includes a tunnel). If Airflow's database doesn't answer, it waits up to 2 hours of uptime before stopping anyway. When a check resets the idle count, it logs why: `sudo journalctl -t stoa-idle` on the VM.
- Stopping can race with a command arriving. On 23 November the last idle check decided to stop at 00:36:04, CI's SSH connected seconds later to start a retrain, and the VM powered off under it at 00:36:40. Now `deploy.sh`, `train.sh` and `backup.sh` hold a busy lock (`/run/stoa-busy.lock`, shared) while they run, and the VM stays up while anyone holds it. The final idle check takes the lock exclusively, counts SSH sessions once more, and writes `/run/stoa-shutting-down` before powering off. A job that arrives after that exits with code 75 instead of starting. (If a job can't get the lock within 60 seconds, which shouldn't happen because the idle check holds it only for a moment, it exits 1 instead, so `vm.sh` doesn't wait for a stop that isn't coming.) When a job exits 75, or its connection drops while the VM goes down, `vm.sh deploy|train|backup` waits for the VM to stop, starts it again and retries once. `vm.sh` also waits for a VM that is still stopping before it starts it. Tests: `tests/ops/test_vm_idle_stop.py`; the lock tests need Linux and skip on macOS.
- Through IAP, the VM's end of an SSH connection stays open after the laptop disconnects, so sshd sends keepalives (`/etc/ssh/sshd_config.d/stoa-keepalive.conf`, from `setup.sh`) and drops a dead client within about 4 minutes. Without them, one closed tunnel kept the VM up indefinitely. Every `vm.sh` command uses SSH (even `status`), so each one delays the stop by that much.
- A normal day is about 45 minutes up (a weekly run about an hour). At about $0.13 per hour for `e2-standard-4` plus about $5 per month for the disk, that is roughly $10 per month, billed to the project's billing account.
- `stoa_minute_feed` stays paused on the VM: the Explorer cluster polls the feed (`ops/hpc/`), and a VM that slept between polls couldn't cover the 02:00 Melbourne reset.

## Backups

The model files are in the bucket already, but MLflow's runs and model registry (which version is `champion`, every logged metric) and Airflow's run history live only in the Postgres volume on the VM's disk. Losing the disk would lose them, so `ops/vm/backup.sh` dumps both databases (`airflow`, `mlflow`) with `pg_dump` and uploads them to `gs://stoa-dvc-data/backups/postgres/<UTC stamp>/`:

- **When:** daily at 23:50 UTC (`stoa-backup.timer`, 10 minutes after the scheduled start, before the 00:00 UTC run), and on demand with `ops/vm/vm.sh backup`. `vm.sh status` shows the last result; `sudo journalctl -t stoa-backup` on the VM shows the history.
- **What:** one custom-format dump per database (compressed), checked with `pg_restore --list` before upload. A `COMPLETE` marker is written last; a folder without it is an interrupted backup and is ignored.
- **How long:** backups older than 30 days are deleted after each new one (`STOA_BACKUP_KEEP_DAYS`); the newest is always kept.
- **How:** the VM has no gcloud and no service account, so the upload runs in the `mlflow` image (`ops/vm/backup_gcs.py`), which has `google-cloud-storage` and the bucket key. `pg_dump` reads a consistent snapshot, so a backup during a DAG run is safe.

To restore (for example onto a rebuilt VM after `vm.sh setup`):

```bash
ops/vm/vm.sh backups                    # pick a stamp, e.g. 20261122T235002Z
ops/vm/vm.sh restore 20261122T235002Z   # or: restore latest
```

`restore` asks for confirmation, refuses during a DAG run, and first takes a fresh backup of the current state, so it can be undone by restoring that one. It stops Airflow and MLflow, recreates both databases from the dumps and starts the stack again; Airflow migrates the restored database if the backup predates the current version. DAGs come back paused or unpaused as they were in the backup.

We chose `pg_dump` over disk snapshots: a dump is consistent without stopping Postgres, restores into any Postgres 16 (a new VM, a laptop stack), and costs a few cents a month, where a snapshot copies the whole 50 GB disk, mostly data DVC already has in the bucket.

## The VM as the team's pipeline runner

Once `stoa_pipeline` is unpaused on the VM, it is the one machine that runs it. Pause `stoa_pipeline` on laptop stacks, or every unpaused machine sends its own alert emails and pushes its own data version.

`dvc_push` on the VM leaves `data/*.dvc` and `dvc.lock` changed but uncommitted, as on laptops. To publish a version, copy those four files into a PR (`gcloud compute scp` through IAP, or `vm.sh ssh` and `sudo -u stoa git diff`). `vm.sh deploy` refuses during a DAG run and stops the scheduler while it pulls. It sets the four pointer files aside for the pull and puts them back, since they describe the data on the VM's disk. If main changed them too, main's copies win and the VM's stay in `git stash`; nothing is lost, because `dvc_push` already uploaded that data and records the disk's data again on the next run. If the pull fails anyway, the scheduler is restarted on the old code.

## Training from CI

`.github/workflows/train.yml` (Actions, "Train flow model") retrains the flow model on the VM:

| Trigger | When |
|---|---|
| Push to `main` | The commit changes `src/models/**`, `configs/models.yaml`, `dags/stoa_train.py`, or the training frame's code (`src/features/training_frame.py`, `schema.py`) |
| Monthly | The 2nd of each month at 12:00 UTC (the retrain cadence in CLAUDE.md), clear of the daily 00:00 UTC run |
| By hand | Actions > Train flow model > Run workflow, with an optional `tune` box for the Optuna search |

Each run emails the team "[Stoa] Retraining triggered (code change / monthly / by hand)" once `stoa_train` is queued, or "couldn't be started" if it failed (`src/pipeline/ci_notify.py`; needs the repo secrets in [docs/api/deployment.md](../api/deployment.md#notifications)). Cancelling the workflow on GitHub doesn't stop `train.sh` on the VM if it is still waiting for an active run; it gives up after `STOA_TRAIN_WAIT` minutes (90) without deploying or training.

It runs `ops/vm/vm.sh train`, which starts the VM and runs `ops/vm/train.sh` on it, taken from `main`:
1. wait (up to 90 minutes) for any active DAG run to finish;
2. deploy `main`, so the run trains the code that triggered it;
3. unpause `stoa_train`, trigger a run, and pause it again once the run is over (`ops/vm/repause-train.sh`, as a systemd unit). `stoa_train` stays paused between runs, because its own `@monthly` slot is 00:00 UTC, when the VM is off or busy with `stoa_pipeline`.

The job returns once the run is queued; the run takes hours on the `e2-standard-4` and keeps the VM up until it ends. `stoa_train` then gates the models, registers them, promotes a model only if it beats the champion, and emails the team the result ([flow_model.md](../models/flow_model.md#notifications)). A teammate can do the same from a laptop with `ops/vm/vm.sh train`.

**Credentials.** The job authenticates as `stoa-ci-trigger@stoa-511822.iam.gserviceaccount.com`, whose JSON key is the repo secret `GCP_CI_KEY`. Without the secret, the job logs a warning and does nothing. The account needs:
- `roles/compute.instanceAdmin.v1` (start the VM), `roles/iap.tunnelResourceAccessor` (connect through IAP) and `roles/compute.osAdminLogin` (SSH with sudo; the VM uses OS Login), on the project;
- `roles/iam.serviceAccountUser` on the VM's own service account, only if the VM runs as one. `stoa-ops` has no service account attached, so the CI account doesn't need it.

Avoid pushing model code shortly before 00:00 UTC: training on the VM can still be running when `stoa_pipeline` starts, and the two together may run short of the VM's 16 GB.

## Setting it up (done once)

1. Create the network pieces and the VM: `ops/vm/vm.sh create`.
2. Copy `.env` and the bucket key from your laptop, install Docker, clone the repo, pull the committed data and start the stack: `ops/vm/vm.sh setup` (takes about 15 minutes; safe to re-run, for example after changing `.env`). DAGs stay paused.
3. A project owner grants two roles, since Editors can't change IAM. The Editor role doesn't include IAP tunnelling, so each teammate needs `roles/iap.tunnelResourceAccessor` (without it, SSH fails with `4033: 'not authorized'`). And Compute Engine's service agent needs `roles/compute.instanceAdmin.v1` to start the VM on its schedule. Then anyone runs `ops/vm/vm.sh schedule`.

   ```bash
   for m in user:puneet.puri999@gmail.com user:arshmeharkaur05@gmail.com \
            user:shubham.hadawle@gmail.com user:bpaduru@gmail.com user:basak.r@northeastern.edu; do
     gcloud projects add-iam-policy-binding stoa-511822 --member "$m" \
       --role roles/iap.tunnelResourceAccessor --condition None
   done
   gcloud projects add-iam-policy-binding stoa-511822 \
     --member serviceAccount:service-993920967496@compute-system.iam.gserviceaccount.com \
     --role roles/compute.instanceAdmin.v1 --condition None
   ```

4. A project owner sets a budget alert on the project's billing account (Billing, Budgets & alerts), for example at $40 per month.
5. In the Airflow UI through the tunnel, unpause `stoa_pipeline` and `stoa_osm_watch`. Unpausing starts a run right away, which emails `STOA_ALERT_EMAILS` and pushes a data version.

To remove everything: `gcloud compute instances delete stoa-ops --zone us-east1-b`, then the resource policy, NAT, router and firewall rule.
