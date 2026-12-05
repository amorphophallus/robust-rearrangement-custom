# Repository working conventions

## Dataset-generation annotation provenance gate

- The user fixed the source for all subsequent rollout, validation, and dataset
  generation on 2026-08-31: use scripted/geometry ground truth. Do not ask again
  before each launch. Always pass `--annotation-source scripted` explicitly and
  retain the top-level pickle `annotation_source=scripted`.
- Never relabel VLM predictions as ground truth. Policy-facing skill and guidance
  targets must come from the task's scripted/geometry annotator and must be
  checked against the same-frame 3-D geometry and camera calibration.
- For FurnitureBench collection through `src/eval/evaluate_model.py`, include
  `--annotate-skill --enable-annotation-verify --annotation-source scripted`.
  ManiSkill and AutoMate must obey the same provenance contract before their new
  outputs can enter this campaign.
- Before launch, record the exact command and resolved annotation source in
  tmux/run metadata. Fail closed if the requested source is not `scripted` or if
  generated pickle provenance and geometry validation do not agree.
- FurnitureBench collection must preserve raw wrist/front RGB-D pixels. During
  collection record `skill`, guidance geometry, `guidance_point_2d`, and camera
  calibration, but never pass `--guidance-point-on-image`,
  `--grasp-annotation-on-image`, `--grasp-part-annotate`, or `--skill-on-image`
  for saved pickles. Render markers only in pickle-to-LMDB conversion through
  an explicitly confirmed `--image-annotation-mode`; keep that mode in LMDB
  metadata and never modify the source pickle.
- Prefer the maintained two-stage entry points under
  `scripts/data_collection/` for FurnitureBench campaigns. Use a new raw
  `--output-suffix` for every campaign; do not mix newly collected and existing
  pickle files unless the user explicitly approves it.
- After collection, audit every output. `annotation_source` must equal
  `scripted`, VLM metadata must be absent, and `guidance_point_2d` must be the
  calibrated projection of the same-frame GT 3-D guidance point. Audit bounds,
  nulls, skill/FSM state, and recorded-vs-reprojected agreement in addition to
  pickle schema.
- Historical pilots remain diagnostic evidence only. Do not reuse their pickle
  files in the new production campaign.

## Working-tree hygiene

- Do not add one-off, exploratory, debugging, inspection, or data-migration scripts to `scripts/`.
- Put temporary scripts and their generated artifacts under a task-specific directory in `logs/`, for example `logs/<task-name>/tools/`. The `logs/` tree is ignored by Git and temporary files there should be removed when they are no longer useful.
- Reserve `scripts/` for reusable project entry points that are expected to remain maintained. A new reusable script should have a stable CLI, documentation or a clear caller, and focused tests where practical.
- Do not add generated manifests, raw diagnostic dumps, copied runtime state, temporary samples, or command transcripts to tracked source/report directories. Keep them in `logs/`; only concise, intentionally maintained reports and small durable reference data belong under `reports/`.
- Before creating a helper script, prefer an existing project command or a short one-time command when that is sufficient.
- Preserve unrelated dirty-worktree changes. Do not reset, clean, stash, overwrite, or reformat files outside the active task.

## Configured experiment environments

- Reuse environments that the user has already confirmed are configured. Do
  not create a new Conda environment for each rollout, diagnostic, camera
  adjustment, or data-collection run.
- On `r218` (`lht-3060-12G`), run ManiSkill tools with
  `/home/hy/anaconda3/envs/rr-maniskill/bin/python` and the editable source at
  `/data/hy/ManiSkill`. Do not create task-specific replacements such as a
  separate camera environment unless the user explicitly requests one.
- Keep host environments independent. A local r218 path must not be assumed to
  exist on a 4090 server; use the already configured environment for that host,
  and keep server Conda environments under the NAS Conda installation.
- Create or rebuild an environment only if it is missing or demonstrably
  broken, or if the user explicitly asks for a clean rebuild. Before doing so,
  state why the configured environment cannot satisfy the task.

## Training and evaluation resource scheduling (user-fixed)

- Effective 2026-09-21, the earlier temporary no-new-GPU and 230 pair-release
  policy is cancelled. Keep every currently owned pair continuously assigned:
  when a run terminates, its exact post-run guard must retain the pair until a
  validated successor takes over, and an already owned 230 pair must not be
  intentionally released. Maintain at most eight owned dual-GPU groups. When
  the authoritative inventory shows fewer than eight actual training or
  campaign-reserved pairs, resume global polling and safely claim an eligible
  new pair for the highest-priority compatible queued run; stop expanding as
  soon as eight groups are held. A registered lane that is only waiting while
  external processes occupy its GPUs does not count as an owned/running pair.

- Capacity accounting exception fixed by the user on 2026-09-21: when this
  user's training demonstrably started first on a dual-GPU lane and another
  user's workload was launched onto the same GPUs later, keep that lane and
  continue handing it to queued successors after the current run completes.
  Do not kill, pause, or modify the later workload. Such a compute-contended
  lane is excluded from the eight clean/owned dual-GPU-group ceiling, so the
  scheduler may claim a new eligible clean pair until eight non-contended
  groups are held. The exception ends only after the lane is no longer held by
  this campaign or the user changes the policy; never apply it when the other
  workload started first or start a new overlap on an already occupied pair.

- At every scheduler poll, inventory all configured 4090 servers and record
  each GPU's memory, utilization, compute PIDs, disk capacity, and the known
  task owner. Make scheduling decisions from that current inventory rather
  than from a historical reservation.
- Keep a durable task ledger with the exact host/GPU allocation, local-data
  path, run/session ID, state (staging, validating, running, terminal, or
  queued), and next gated action. Report both running and queued work when
  asked.
- Do not use `tmux display-message` for scheduler, training, reservation, or
  handoff health checks on the 4090 servers. On 2026-09-22 that query caused
  the complete tmux servers on 230 and 236 to exit, terminating six campaign
  trainers. Check exact session presence with `tmux has-session` or
  `list-sessions`, verify the owned process/compute PID, and use the run's
  authoritative start/terminal/completion marker. Do not infer a live task
  merely from the tmux server process argv, which retains the command that
  originally created the server even after that particular session is gone.
- Never start, stop, reserve over, or otherwise interfere with a process that
  is not positively identified as this user's task. A GPU is eligible only
  after the current scan shows no conflicting compute process under the
  user-defined idle threshold. Do not treat a low-memory `nvidia-smi` snapshot
  as sufficient evidence of idleness: also scan live command lines for jobs
  explicitly bound to that GPU (for example `--gpu N`), because rollout jobs
  may spend long CPU or remote-inference phases before creating a CUDA context.
- A reservation is permitted only for a concrete, immediately following
  staging, validation, or launch action. It must retain its original timestamp
  and has a hard maximum lifetime of 24 hours: it may not be silently renewed.
  If its data/configuration gate cannot be passed, release it promptly. A
  terminal task releases its GPUs unless an already validated immediate
  handoff is recorded.
- When a poll finds an eligible idle GPU or GPU pair, claim it first with this
  user's short-lived guard, then immediately dispatch the highest-priority
  compatible queued task. Within the same priority tier, prefer the task whose
  verified local data and launch gate are already ready, so a usable allocation
  becomes training rather than an idle reservation.
- If the selected task needs local data, inspect the target's non-rotating
  local disk before transfer. With sufficient headroom, begin direct
  source-to-target transfer at once. Without it, inventory this user's inactive
  data in age order, verify that no process reads each candidate, delete only
  the oldest minimum safe set, record the deletion, and then transfer, hash
  check, validate, and launch. Never use an absent dataset, NAS-mounted input,
  or a slow disk as a reason to leave an allocation indefinitely idle.
- If no queued task can pass that capacity, provenance, and non-duplication
  gate on the discovered host, do not retain the claim (or release it
  immediately after the check) and record why it was unsuitable.
- For a queued priority task, first seek a currently free GPU pair with enough
  local SSD/NVMe. If storage is insufficient, audit only this user's inactive,
  verified-unread old artifacts; remove the minimum safe set, record what was
  removed, then transfer data directly from source to target local storage,
  verify hashes/metadata, smoke-test, and immediately convert the reservation
  to training. Do not reserve a host that cannot yet hold and validate its
  required data.
- Do not train from remote NAS mounts or mechanical disks when a local SSD/NVMe
  option exists. Preserve r218 GPU0 for serial FurnitureBench evaluation and
  never overlap a second local evaluator with it. Data and checkpoints may live
  on NAS, but active training inputs must be local and integrity-checked.
- Running jobs continue unless the user explicitly reprioritizes them. When a
  higher-priority job needs a resource, pause only a precisely identified
  lower-priority user job, capture its resume point, and resume it on a later
  eligible allocation. After any failure, update the ledger and seek the next
  safe launch opportunity rather than leaving an indefinite idle guard.

## External source forks

- Use the user's forks as `origin` for all continuing work:
  `git@github.com:amorphophallus/ManiSkill.git` and
  `git@github.com:amorphophallus/IsaacLab.git`. Their production changes are on
  `main`; do not return to task-only branches for dataset collection.
- Keep `git@github.com:hmnkapa/ManiSkill.git` and
  `git@github.com:hmnkapa/IsaacLab.git` as read-only `upstream` remotes. Fetch
  upstream changes when needed, but push project changes only to the user's
  fork unless the user explicitly requests another destination.
- FurnitureBench is the `furniture-bench` submodule backed by
  `git@github.com:amorphophallus/FurnitureBench-custom.git`. Treat the root
  repository gitlink as authoritative and use `git submodule update --init --
  furniture-bench` to restore the recorded clean revision; do not silently move
  the gitlink to whichever commit happens to be checked out locally.
