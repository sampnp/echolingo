# Learning journal

A step-by-step story of how EchoLingo was built, written so you can learn it from scratch. Each entry covers **what** we did, **why**, the **concepts** behind it, the **commands** used, and any **problems** we hit.

---

## Step 0 — Setting up the repository

### What we did
Created a Git repository, added a README, the project plan, a progress log, this journal and a `.gitignore`, then pushed everything to GitHub.

### Concepts

**Git** keeps a history of every change to your files. Each saved snapshot is a *commit*. A commit records who made it (the *author*), when, and a message saying why.

**Author identity.** Git takes the author from your settings:
```powershell
git config --global user.name    # sampnp
git config --global user.email
```
Every commit in this project uses that identity, so you are the sole author.

**Remote.** A *remote* is a copy of the repository on another machine, here GitHub. `git push` sends your local commits there.

**.gitignore** lists files Git must never track. We ignore three kinds:
1. **Private data:** voice recordings and *speaker embeddings* (numeric fingerprints of a voice). These are personal data and must never go into a public repository.
2. **Model weights:** neural network files that can be gigabytes in size. Some licences also forbid redistributing them.
3. **Generated junk:** virtual environments, caches and `__pycache__`.

### Two logs, two purposes
- `PROGRESS_LOG.md` is the engineering record: commands, measurements, blockers. Its facts must be true.
- `LEARNING_JOURNAL.md` (this file) is the teaching record: why things are the way they are.

### Commands
```powershell
git init
git branch -M main
git remote add origin https://github.com/sampnp/echolingo.git
git add .
git commit -m "Initial project setup: plan, logs and gitignore"
git push -u origin main
```
`-u` links your local `main` branch to `origin/main`, so later a plain `git push` is enough.
