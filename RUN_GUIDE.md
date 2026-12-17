# How to run AlphaGo 4.1: step by step

AlphaGo 4.1 is the 4.0 app upgraded with the rules from the BRAIN training material (see [UPGRADE_4_1.md](UPGRADE_4_1.md)). It starts the same way as 4.0, with one double-click.

---

## What you need

| Requirement | Notes |
|---|---|
| Windows 10 or 11 | The app is Windows-only. |
| Microsoft Edge WebView2 runtime | Already installed on current Windows. It is only needed for the native window. |
| Python 3.11 or newer | If it is missing, the launcher offers to install Python 3.13 for you through `winget`. |
| Internet access | For BRAIN, your AI provider, and package installs on a new PC. |
| A WorldQuant BRAIN account | Your consultant email and password. |
| An AI provider (optional but recommended) | A Gemini, Claude, OpenAI or OpenRouter API key, or a local Ollama model. |

---

## Step 1: Where the app is

- **On this PC**, AlphaGo 4.1 is in **`C:\Users\achim\Desktop\OVJ-Q`**. Its Python environment (`.venv`) is **already set up**, so you can go straight to Step 3.
- The original 4.0 app in `C:\Users\achim\Desktop\New-Q\app` is untouched. Keep it as a fallback, or delete it once you are happy with 4.1.
- **On another PC**, copy the `OVJ-Q` folder **without** its `.venv` folder to a folder you keep, for example `C:\AlphaGo`. Avoid `Downloads` and OneDrive-synced folders. The first start creates `.venv` and installs the packages; that needs a working internet connection and takes a few minutes.

> **About this PC's `.venv`:** when it was set up, the package download kept being cut off. The packages were therefore copied from the 4.0 app's environment (the same versions) and the 4.1 code was linked in. It is complete and tested. When your internet is stable you can rebuild it the normal way with `AlphaGo.bat --update`, but you don't have to.

---

## Step 2: Your data (shared with 4.0)

AlphaGo keeps its data in **`%APPDATA%\AlphaGo`**: the database `alphago.db`, `settings.json` and the logs. **4.1 uses the same folder as 4.0**, so all your alphas, syncs and settings carry over automatically.

- **No database upgrade.** 4.1 adds no tables or columns. Its new information (pre-test results, follow-up simulations, the account type, the new Power Pool theme) goes into `settings.json` and the existing key-value table.
- **You can switch back to 4.0** at any time. 4.0 reads the same data. If 4.0 saves its settings, it drops the 4.1-only settings: the account type goes back to **Research Consultant** and a theme's eligibility rule is removed. Set them again in 4.1 if that happens.
- **Run only one at a time.** Only one AlphaGo engine can run per PC. Close 4.0, including its background task, before you start 4.1.
- **Coming from 3.1 or another PC:** copy `alphago.db` and `settings.json` from the old `%APPDATA%\AlphaGo` into this PC's `%APPDATA%\AlphaGo`, with AlphaGo closed. To open that folder, paste `%APPDATA%\AlphaGo` into the File Explorer address bar. A 3.1 database is backed up to `%APPDATA%\AlphaGo\backups\` and upgraded on first start.

Your BRAIN password and API keys are **not** in these files. They live in Windows Credential Manager, so you enter them again on a new PC.

---

## Step 3: Start the app

1. Open `C:\Users\achim\Desktop\OVJ-Q` and **double-click `AlphaGo.bat`**.
2. The **AlphaGo window** opens, showing the Dashboard.
3. **Desktop shortcut:** there is none yet. To create one, open a Command Prompt in the folder and run `AlphaGo.bat --shortcut`. It creates (or replaces) `AlphaGo` on your desktop, pointing to 4.1.

> **The window does not open?** Run `AlphaGo.bat --web` instead. It opens the same app in your browser at **http://127.0.0.1:8090**. To do this, open a Command Prompt in the folder, type `AlphaGo.bat --web` and press Enter.

> **First start on a new PC:** the console looks for Python 3.11+ and offers to install it with winget (press **Y**, then start `AlphaGo.bat` again). It then creates `.venv`, installs AlphaGo and offers the desktop shortcut.

---

## Step 4: Connect to BRAIN (page: **Sync with BRAIN**)

1. Click **Sync with BRAIN** in the left menu.
2. Enter your BRAIN **email** and **password** and sign in.
   - If BRAIN asks for **biometric verification (Persona)**, click **Open verification page**, finish it in the browser, then click **Continue**.
3. Choose your main market, for example **USA / Delay 1 / TOP3000**, and click **Sync everything for scope**. This loads operators, datasets and data fields.
   - It can take a while. Watch progress on the **Tasks** page. If it is interrupted, run it again: it resumes where it stopped.
4. Click **Sync my alphas**, then **Pyramids & Genius**.

The header now shows **"BRAIN signed in"** and your simulations left today.

---

## Step 5 (new in 4.1): Set your account type (page: **BRAIN Platform**)

The submission thresholds differ by account type, so tell the app which one you have:

1. Click **BRAIN Platform**.
2. In the **Account type (4.1 rulebook)** card, choose **Research Consultant** (the default) or **BRAIN user**.

The app saves the choice and re-checks every alpha you have not yet submitted against the new thresholds. For example, Sharpe ≥ 1.58 for consultants and ≥ 1.25 for users, on Delay 1.

---

## Step 6: Connect an AI provider (page: **LLM Integration**)

1. Click **LLM Integration**.
2. Pick the **Active provider** and paste its key:
   - **Gemini:** key from https://aistudio.google.com/apikey
   - **Claude:** key from https://console.anthropic.com
   - **OpenAI** (or a compatible server): an OpenAI key, or another server URL
   - **OpenRouter** (free models): key from https://openrouter.ai/keys
   - **Ollama** (local, no key): install from https://ollama.com, run `ollama pull <model>`, and keep the URL `http://localhost:11434`
3. Click **Save & test**. A green result means it works.

You can skip this step. The template, mutation, crossover and grammar generators work without AI, and so do the 24 new training-material templates. Hypothesis generation, the AI critic, descriptions and Python translation need a provider.

---

## Step 7: Prove the whole chain works with one simulation (page: **Simulation Matrix**)

1. Click **Simulation Matrix**.
2. Replace the expressions with `rank(-ts_delta(close, 5))`.
3. Keep one neutralization and set **Decays** to `0`, so the preview says **1 simulation**.
4. Click **Validate**, then **Run matrix**.
5. The result appears in the grid and on the **Alphas** page.

If this works, AlphaGo can reach BRAIN, simulate and store results for your account.

---

## Step 8: Your research session

Work down the pages in the left menu.

1. **Command Center**: your starting point. The main tile shows **unique submission-ready alphas per 1,000 simulations**. It reads **unknown** until you have run simulations; that is expected.
2. **Hypothesis Studio**: develop an economic idea.
   - Choose a **Mode** (start with EXPLORE), optionally a dataset id, then click **Generate with AI**. You can also type your own idea and click **Save my hypothesis**.
   - **Double-click** a hypothesis, then **Create candidates (wait for approval)**.
3. **Generator Dashboard → Pending approval**: tick the candidates you want simulated and click **Approve & queue selected**. Click **Reject selected** for the rest; rejected ideas are kept in Research Memory, not deleted. Click **Refresh** if you just created candidates on another page.
4. **Field Intelligence** (optional): click **Score fields** to see which fields are worth trying.
5. **Generator Dashboard** (alternative to step 2): choose a move and generators, set a count, and click **Generate (wait for approval)**. The generators now also draw on the training-material templates.
6. After the simulations finish, **open an alpha** (click it on the **Alphas** page). The detail view now has a **Pre-submission test** (new in 4.1):
   - It checks the alpha against every rule in the training material. These cover your thresholds, the in-sample ladder, sub-universe, ATOM, turnover class, correlation, the D0 monthly quota and region-agnostic children. Each check shows pass, fail or advice.
   - **Load PnL & re-test** fetches the PnL from BRAIN and repeats the checks that need it.
   - **Run follow-up simulations** runs the variants the material recommends: the high-turnover variants, the same alpha in other regions, a Delay 0 twin, or a Fast D1 twin. The results feed back into the test.
7. **Repair & Decorrelation** and **Certification** work as before.
8. **Submitting is always your own action.** Use the **Alphas** page; every submission asks you to confirm. AlphaGo never submits by itself.

New or changed in 4.1:
- **BRAIN Themes → Paste announcement…**: paste the text of a BRAIN theme announcement and click **Read**. The app fills in the dates, regions, universe, delay and eligibility rule; check them and click **Add theme**. The December 2026 ASI/D1 Power Pool theme is already included.
- **Python Alphas**: the editor starts with a working example of BRAIN's `@alpha(data=…, store=…)` format, and **Validate** checks the BRAIN Python rules. Those rules include: only `from brain.alphas import alpha`, read-only data, float32 results, no GLB region and no VECTOR fields. **Translate** accepts an alpha id or an expression.
- **SuperAlphas**: choose **Component activation (IS or OS)**, and use **OS reality check** to compare the two.
- **Osmosis review** and **Genius** show the training-material rules for those programs.
- **Alpha Autopilot → AI idea batches** has a **Goal** selector (for example Power Pool or a theme) that limits what it builds to ideas that fit that competition.

Optional tools:
- **Evolution Lab**: breed new candidates from your best alphas.
- **Parameter Search Lab**: tune the windows and settings of one template.
- **Research Memory**: search everything you have tried and export an archive.
- **Prompt Lab**: test and compare versions of the AI's instructions.
- **BRAIN Platform**: the account type, and where every piece of BRAIN information came from and how fresh it is.

---

## Step 9: Let the Autopilot run safely (page: **Alpha Autopilot**)

1. Start in **Assisted** mode: every batch waits for your approval.
2. Open **Autopilot 2.0 limits** and set:
   - **Time limit** in minutes, for example 120 (0 means no limit);
   - **Approval gate**, the batch size above which even Full mode waits for you (for example 50);
   - **Allowed research moves** and **Allowed generators**.
3. Click **Save limits**, then **Start**.
4. While it runs, you have three controls:
   - **Pause** finishes the current step, then waits. Press **Resume** to continue.
   - **Stop** ends the run.
   - **Emergency stop** ends the run **and removes every queued simulation**. Simulations already running on BRAIN finish.
5. Batches that wait for approval appear under **AI idea batches**. Expand it to approve or reject them.
6. Every decision is logged in the **Command Center → Research activity log**.

Switch to **Full Autopilot** only when you are comfortable. It still respects the daily cap and the approval gate, and it never submits.

---

## Step 10: Close the app

- Close the window, or press **Ctrl+C** in the console when you used `--web`.
- Queued simulations stop with the app and wait for the next start.
- To keep research running unattended, go to **Sync with BRAIN → Run in the background → Start with Windows**. 4.0 and 4.1 use the same Windows task, so turning it on in 4.1 replaces a 4.0 one.

---

## Useful launcher options

Run these from a Command Prompt opened in the app folder:

| Command | What it does |
|---|---|
| `AlphaGo.bat` | Start normally (native window). |
| `AlphaGo.bat --web` | Same app in your browser at http://127.0.0.1:8090. |
| `AlphaGo.bat --headless` | Engine only, no window; open the UI in the browser. |
| `AlphaGo.bat --update` | Reinstall the packages from the internet, then exit. |
| `AlphaGo.bat --shortcut` | Create or replace the desktop shortcut. |
| `AlphaGo.bat --test` | Install the test tools (internet needed), then run the tests. |
| `AlphaGo.bat --build` | Build a standalone `dist\AlphaGo\AlphaGo.exe` (internet needed). |
| `AlphaGo.bat --help` | List these options. |

To run the tests without internet: `.venv\Scripts\python.exe -m pytest -q`.

To try the app without touching your real data, set a separate data folder first:

```bat
set ALPHAGO_HOME=C:\AlphaGo-test
AlphaGo.bat --web
```

---

## If something goes wrong

| Problem | Fix |
|---|---|
| "Python was not found" and no winget | Install Python 3.11+ from https://www.python.org/downloads/. Tick **"Add python.exe to PATH"**, then run `AlphaGo.bat` again. |
| Window does not open | Use `AlphaGo.bat --web`, or install the WebView2 runtime. |
| "AlphaGo stopped with an error" box | Read `%APPDATA%\AlphaGo\logs\alphago.log`. |
| "Another AlphaGo engine is running" | Only one engine runs per PC. Close the other window (4.0 or 4.1), or its background task under Sync with BRAIN. |
| "Setup failed" or a pip error during `--update` | Usually a dropped internet connection. Run it again when the connection is stable. The existing `.venv` keeps working in the meantime. |
| "Field not found" when validating | Run **Sync everything for scope** for that region, delay and universe. |
| A page shows *unknown* or empty tables | There is no data for it yet: sync the scope or run simulations first. |
| AI buttons fail | Check **LLM Integration → Save & test**; the message names the cause. |
| Thresholds look wrong | Check **BRAIN Platform → Account type**. |

More detail:
- [UPGRADE_4_1.md](UPGRADE_4_1.md): everything 4.1 changed, with the training-material sources.
- [README.md](README.md): reference for every page and setting.
- [docs/AlphaGo_4.0_User_Guide.pdf](docs/AlphaGo_4.0_User_Guide.pdf): illustrated guide to the 4.0 pages (the 4.1 additions are listed above).
- [USER_GUIDE.md](USER_GUIDE.md): the 3.1 pages with screenshots.
