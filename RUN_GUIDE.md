# How to run AlphaGo 4.0: step by step

You need about **15 minutes** the first time and one double-click after that.

---

## What you need

| Requirement | Notes |
|---|---|
| Windows 10 or 11 | The app is Windows-only. |
| Microsoft Edge WebView2 runtime | Already installed on current Windows. It is only needed for the native window. |
| Python 3.11 or newer | If it is missing, the launcher offers to install Python 3.13 for you through `winget`. |
| Internet access | For the one-time package install, BRAIN and your AI provider. |
| A WorldQuant BRAIN account | Your consultant email and password. |
| An AI provider (optional but recommended) | A Gemini, Claude, OpenAI or OpenRouter API key, or a local Ollama model. |

---

## Step 1: Unzip the app

1. Right-click **`AlphaGo_4.0.zip`** and choose **Extract All…**.
2. Extract it to a folder you keep, for example `C:\AlphaGo`. Avoid `Downloads` and OneDrive-synced folders.
3. You now have `C:\AlphaGo\AlphaGo_4.0\`, which contains `AlphaGo.bat`, `README.md`, `alphago\`, `docs\` and more.

> The ZIP deliberately contains **no** Python environment, database, settings or passwords. They are created on your PC in the next steps.

---

## Step 2 (only if you used AlphaGo 3.1 before): Keep your data

AlphaGo keeps its data in **`%APPDATA%\AlphaGo`**: the database `alphago.db`, `settings.json` and the logs. Version 4.0 reads the same folder.

- **3.1 on this same PC:** nothing to do. On first start, 4.0 backs up your database to `%APPDATA%\AlphaGo\backups\` and then upgrades it. The upgrade only adds tables, columns and indexes; it deletes nothing.
- **3.1 on another PC:**
  1. Close AlphaGo on both PCs.
  2. Copy `alphago.db` and `settings.json` from the old PC's `%APPDATA%\AlphaGo` into this PC's `%APPDATA%\AlphaGo`. Paste `%APPDATA%\AlphaGo` into the File Explorer address bar to open it.
  3. If an empty `alphago.db` is already there, overwrite it.
- **Never used AlphaGo:** nothing to do.

> **On this PC specifically:** a test start during the build created an **empty** `%APPDATA%\AlphaGo` profile. If you want to bring in 3.1 data, overwrite it as described above. Otherwise just leave it.

Your BRAIN password and API keys are **not** in these files. They live in Windows Credential Manager, so you enter them again on a new PC.

---

## Step 3: Start the app

1. Open the extracted folder and **double-click `AlphaGo.bat`**.
2. **The first time**, a console window does the setup:
   - It looks for Python 3.11+. If none is found, it asks **"Install Python 3.13 now with winget [Y,N]?"**. Press **Y**, wait, then double-click `AlphaGo.bat` again.
   - It creates a private Python environment (`.venv`) in the app folder and installs AlphaGo. This takes a few minutes.
   - It offers a **desktop shortcut**. Say yes so you can start from the desktop next time.
3. The **AlphaGo window** opens, showing the Dashboard.

**After the first time**, double-click the shortcut (or `AlphaGo.bat`) and the app opens in seconds.

> **The window does not open?** Run `AlphaGo.bat --web` instead. It opens the same app in your browser at **http://127.0.0.1:8090**. To do this, open a Command Prompt in the folder, type `AlphaGo.bat --web` and press Enter.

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

## Step 5: Connect an AI provider (page: **LLM Integration**)

1. Click **LLM Integration**.
2. Pick the **Active provider** and paste its key:
   - **Gemini:** key from https://aistudio.google.com/apikey
   - **Claude:** key from https://console.anthropic.com
   - **OpenAI** (or a compatible server): an OpenAI key, or another server URL
   - **OpenRouter** (free models): key from https://openrouter.ai/keys
   - **Ollama** (local, no key): install from https://ollama.com, run `ollama pull <model>`, and keep the URL `http://localhost:11434`
3. Click **Save & test**. A green result means it works.

You can skip this step. The template, mutation, crossover and grammar generators work without AI. Hypothesis generation, the AI critic and descriptions need a provider.

---

## Step 6: Prove the whole chain works with one simulation (page: **Simulation Matrix**)

1. Click **Simulation Matrix**.
2. Replace the expressions with `rank(-ts_delta(close, 5))`.
3. Keep one neutralization and set **Decays** to `0`, so the preview says **1 simulation**.
4. Click **Validate**, then **Run matrix**.
5. The result appears in the grid and on the **Alphas** page.

If this works, AlphaGo can reach BRAIN, simulate and store results for your account.

---

## Step 7: Your first 4.0 research session

Work down the new pages in the left menu.

1. **Command Center**: your starting point. The main tile shows **unique submission-ready alphas per 1,000 simulations**. It reads **unknown** until you have run simulations; that is expected.
2. **Hypothesis Studio**: develop an economic idea.
   - Choose a **Mode** (start with EXPLORE), optionally a dataset id, then click **Generate with AI**. You can also type your own idea and click **Save my hypothesis**.
   - **Double-click** a hypothesis, then **Create candidates (wait for approval)**.
3. **Generator Dashboard → Pending approval**: tick the candidates you want simulated and click **Approve & queue selected**. Click **Reject selected** for the rest; rejected ideas are kept in Research Memory, not deleted. Click **Refresh** if you just created candidates on another page.
4. **Field Intelligence** (optional): click **Score fields** to see which fields are worth trying. Scores use BRAIN's field metadata plus your own results.
5. **Generator Dashboard** (alternative to step 2): choose a move and generators, set a count, and click **Generate (wait for approval)**. The candidates appear under **Pending approval** on the same page.
6. After the simulations finish:
   - **Repair & Decorrelation**: enter a near-miss alpha id and click **Diagnose**, then **Start repair task** or **Decorrelate**.
   - **Certification**: double-click a strong alpha, run **Free evidence (PnL splits)**, then **Store snapshot**.
7. **Submitting is always your own action.** Use the **Alphas** page; every submission asks you to confirm. AlphaGo never submits by itself.

Optional tools:
- **Evolution Lab**: breed new candidates from your best alphas.
- **Parameter Search Lab**: tune the windows and settings of one template.
- **Research Memory**: search everything you have tried and export an archive.
- **Prompt Lab**: test and compare versions of the AI's instructions.
- **BRAIN Platform**: shows where every piece of BRAIN information came from and how fresh it is.

---

## Step 8: Let the Autopilot run safely (page: **Alpha Autopilot**)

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
5. Every decision is logged in the **Command Center → Research activity log**.

Switch to **Full Autopilot** only when you are comfortable. It still respects the daily cap and the approval gate, and it never submits.

---

## Step 9: Close the app

- Close the window, or press **Ctrl+C** in the console when you used `--web`.
- Queued simulations stop with the app and wait for the next start.
- To keep research running unattended, go to **Sync with BRAIN → Run in the background → Start with Windows**.

---

## Useful launcher options

Run these from a Command Prompt opened in the app folder:

| Command | What it does |
|---|---|
| `AlphaGo.bat` | Start normally (native window). |
| `AlphaGo.bat --web` | Same app in your browser at http://127.0.0.1:8090. |
| `AlphaGo.bat --headless` | Engine only, no window; open the UI in the browser. |
| `AlphaGo.bat --update` | Reinstall the packages (after replacing the app files), then exit. |
| `AlphaGo.bat --shortcut` | Recreate the desktop shortcut. |
| `AlphaGo.bat --test` | Run the test suite. |
| `AlphaGo.bat --build` | Build a standalone `dist\AlphaGo\AlphaGo.exe`. |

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
| "Another AlphaGo engine is running" | Only one engine runs per PC. Close the other window, or the background task under Sync with BRAIN. |
| "Field not found" when validating | Run **Sync everything for scope** for that region, delay and universe. |
| A page shows *unknown* or empty tables | There is no data for it yet: sync the scope or run simulations first. |
| AI buttons fail | Check **LLM Integration → Save & test**; the message names the cause. |
| Something looks wrong after the 4.0 upgrade | Close the app, then copy the newest file from `%APPDATA%\AlphaGo\backups\` over `%APPDATA%\AlphaGo\alphago.db`. |

More detail:
- [README.md](README.md): reference for every page and setting.
- [docs/AlphaGo_4.0_User_Guide.pdf](docs/AlphaGo_4.0_User_Guide.pdf): illustrated guide to the 4.0 pages.
- [USER_GUIDE.md](USER_GUIDE.md): the 3.1 pages with screenshots.
