---
name: mserversim-development
description: Build, configure, run, and analyze MServerSim workloads with existing simulator backends. Use the selected checkout's project, case, execution, and validation rules; backend implementation changes use mserversim-adapter-development.
---

# MServerSim Repository Router

Use the user's selected MServerSim checkout as the source of truth. Locate it
from the current workspace or an explicit user path; identify the launcher and
its repository instructions. Read that checkout's `AGENTS.md`, then read its
`skills/mserversim-development/SKILL.md` completely and follow the references
required for the task.

Resolve all further skill paths relative to that repository skill directory.
Do not reuse instructions, hardcoded repository paths, or directory conventions
from another checkout or from an older installed bundle. Preserve the user's
explicit project directory and existing task context.

If the selected checkout has no repository skill, report that missing file and
inspect its local documentation/launcher before choosing a workflow. Do not
silently switch to a different repository because it contains a skill.
