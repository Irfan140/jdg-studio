# Working on JDG

Read the README in the component you are changing. The root launcher starts the
application. Training and evaluation have separate workflows.

## Where to edit

- `application/frontend/src/` contains the React studio. Use Bun for dependencies and scripts. Preserve the prompt and seed when navigating from the gallery through sign-in.
- `application/mobile/src/` contains the Expo SDK 55 client. Keep routes in `app/`, use React Native StyleSheet and send authenticated requests to Express. Test gallery-to-studio navigation through sign-in.
- `application/shared/` holds platform-independent design types, prompt options and gallery metadata. Check both clients after changes.
- `application/backend/src/` contains the Express API. Keep HTTP handling in controllers, Zod validation in schemas, business logic in services and Prisma queries in repositories. Preserve session checks and per-user design ownership. Change the Prisma schema and migrations together. Regenerate the client instead of editing `src/generated/`.
- `application/inference/app/` contains FastAPI and the mock and live generators. When changing the request or response, check the backend client, both generators and their tests together.
- `training/` is the active research code.

## Local development

Use `bun run dev` from the root for a mock walkthrough. It applies pending
migrations to the local database. Mock and live modes share design history, so
use a test account. For automated checks, prefer the component tests below.
Live generation consumes Modal credits. Use it only for an intended live test.

Keep secrets in ignored environment files. Only the backend calls the inference
API on behalf of the browser. Never expose its key in Vite, logs or screenshots.
Preserve local data, weights, database volumes and generated outputs during cleanup.

## Verify the affected components

The user handles app builds. To conserve local memory, do not run app builds,
native prebuilds or Expo exports for testing unless the user explicitly requests
them. Use lightweight checks locally and rely on existing PR checks for builds.

Run commands from the directory in the first column.

| Directory | Checks |
| --- | --- |
| Repository root | `node --check scripts/dev.mjs` for launcher edits and `git diff --check` for tracked changes |
| `application/frontend` | `bun run lint` |
| `application/mobile` | `bun run check` |
| `application/backend` | `bun run db:generate && bun run check` |
| `application/inference` | `.venv/bin/python -m unittest discover -s tests -v` |
| `training` | `python -m unittest discover -s tests` and, with the dataset available, `python train.py --check` |

For visible changes, exercise the affected flow on desktop and mobile. Report
which checks ran and flag any missing dependencies, data or live verification.

## Commit messages

Follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/)
for commits, PR titles and squash merges. Inspect the diff and choose the type
and scope automatically. Use `type(scope): short imperative summary` with a
specific outcome, such as `fix(training): reject overlapping dataset splits`.
Use a body for important rationale or migration steps and flag breaking changes
with `!` or a `BREAKING CHANGE:` footer. Keep unrelated changes separate.
